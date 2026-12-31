
#include "simulation/backends/cuda/cuda_search_executor.h"
#include <forevervalidator/experimental/trigger_groups.h>
#include <forevervalidator/experimental/around_walls_fill.h>
#include <forevervalidator/experimental/around_walls_table.h>
#include <forevervalidator/experimental/car_trigger_distance.h>
#include <forevervalidator/experimental/ellipsoid_distance.h>
#include <forevervalidator/experimental/gate_entry.h>
#include <forevervalidator/experimental/body_angular_velocity.h>
#include <forevervalidator/experimental/pose_secondary.h>
#include <forevervalidator/experimental/search_angle.h>
#include <forevervalidator/experimental/velocity_hold.h>
#include <forevervalidator/experimental/temporal_history.h>
#include <forevervalidator/experimental/trigger_zone.h>
#include "simulation/backends/gpu_memory_budget.h"
#include "simulation/backends/launch_start.h"
#include "simulation/backends/run_on_threads.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "simulation/backends/cuda/cuda_candidate_events.cuh"
#include "simulation/backends/cuda/cuda_custom_volume.cuh"
#include "simulation/backends/cuda/cuda_sparse_candidate_events.cuh"
#include "simulation/backends/cuda/cuda_exact_math.cuh"
#include "simulation/backends/cuda/cuda_finish_time_refinement.cuh"
#include "simulation/backends/cuda/cuda_modifier_event_ops.cuh"
#include "simulation/backends/cuda/cuda_physics_step.cuh"
#include "simulation/backends/cuda/cuda_race_clips.cuh"
#include "simulation/backends/cuda/cuda_race_scripts.cuh"
#include "simulation/backends/cuda/cuda_script_kernels.h"
#include "simulation/backends/cuda/cuda_static_configuration.h"
#include "simulation/backends/cuda/cuda_scene_layout.h"
#include "simulation/backends/cuda/cuda_search_branch_state.cuh"
#include "simulation/backends/cuda/cuda_search_segments.cuh"
#include "simulation/backends/cuda/cuda_search_winner_selection.cuh"
#include "simulation/backends/ordered_search_admission.h"
#include "simulation/backends/scripted_lines.h"
#include "simulation/backends/cuda/cuda_slice_timer.cuh"
#include "simulation/backends/cuda/cuda_stunts.cuh"
#include "simulation/backends/cuda/cuda_vehicle_transitions.cuh"
#if defined(__HIP_PLATFORM_AMD__)
#include "simulation/backends/hip/hip_scratch_guard.h"
#endif

// 0: every search runs on the kernels of this file alone.
#if !defined(FOREVERVALIDATOR_SEARCH_CORE)
#define FOREVERVALIDATOR_SEARCH_CORE 1
#endif
#if FOREVERVALIDATOR_SEARCH_CORE
// The most cars that are under way at once (about 5 KB each).
#if !defined(FOREVERVALIDATOR_CORE_CARS)
#define FOREVERVALIDATOR_CORE_CARS (1u << 17u)
#endif
#include "simulation/backends/cuda/core/core_way.h"
#include "simulation/backends/cuda/core/cuda_core_kernel.h"
#include "simulation/backends/cuda/core/cuda_core_tick.cuh"
#if !defined(FOREVERVALIDATOR_CUDA_SCRIPT_KERNELS) && !defined(FOREVERVALIDATOR_CUDA_CORE_KERNEL)
#include "simulation/backends/cuda/core/cuda_car_order.cuh"
#include "simulation/backends/cuda/core/map_fill.cuh"
#endif
#endif

namespace forevervalidator::simulation {


namespace {

// (another shape for a trial: both macros, for host and device; and each of
// the search's larger savings can be left out to see what it brings)
#if !defined(FOREVERVALIDATOR_SEARCH_POOL)
#define FOREVERVALIDATOR_SEARCH_POOL 1
#endif
#if !defined(FOREVERVALIDATOR_SEARCH_SNAPSHOTS)
#define FOREVERVALIDATOR_SEARCH_SNAPSHOTS 1
#endif
#if !defined(FOREVERVALIDATOR_SEARCH_STOPS_EARLY)
#define FOREVERVALIDATOR_SEARCH_STOPS_EARLY 1
#endif
// (see StartKeys)
#if !defined(FOREVERVALIDATOR_SEARCH_ORDERS_BY_STEERING)
#define FOREVERVALIDATOR_SEARCH_ORDERS_BY_STEERING 1
#endif
// (see DistanceBounds)
#if !defined(FOREVERVALIDATOR_SEARCH_DISTANCE_BOUNDS)
#define FOREVERVALIDATOR_SEARCH_DISTANCE_BOUNDS 1
#endif
// (0: each candidate drives for itself)
#if !defined(FOREVERVALIDATOR_SEARCH_JOINS_ALIKE)
#define FOREVERVALIDATOR_SEARCH_JOINS_ALIKE 1
#endif
// (0: each candidate drives its beginning itself)
#if !defined(FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS)
#define FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS 0   // (why: cuda_core_arguments.cuh)
#endif
#if !defined(FOREVERVALIDATOR_SEARCH_BLOCK_SIZE)
#define FOREVERVALIDATOR_SEARCH_BLOCK_SIZE 32u
#endif
#if !defined(FOREVERVALIDATOR_SEARCH_MINIMUM_BLOCKS)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
// (Turing runs at most 16: past that ptxas knows no bound at all)
#define FOREVERVALIDATOR_SEARCH_MINIMUM_BLOCKS 16u
#else
#define FOREVERVALIDATOR_SEARCH_MINIMUM_BLOCKS 17u
#endif
#endif
constexpr std::uint32_t SimulationBlockSize =
        FOREVERVALIDATOR_SEARCH_BLOCK_SIZE;
constexpr std::uint32_t GenerationBlockSize = 128u;
// One kernel for every batch size: within 1% of a 16-block (more registers)
// build on full GPUs, and a third faster on small batches (warp-coherent
// acceleration). Measured on Stadium, 4k-32k candidates. (On sm_86, too,
// ptxas ignores a bound of 17, so there the measured one had none.)
constexpr std::uint32_t SimulationKernelMinimumBlocksPerSm =
        FOREVERVALIDATOR_SEARCH_MINIMUM_BLOCKS;
// The state before one of the last unfinished ticks is kept, so that exact
// finish refinement replays a few ticks instead of a long timeline suffix:
// copying it takes longer than those ticks do for the few that finish.
#if !defined(FOREVERVALIDATOR_SEARCH_FINISH_STATE_TICKS)
#define FOREVERVALIDATOR_SEARCH_FINISH_STATE_TICKS 8u
#endif
constexpr std::uint32_t FinishCheckpointInterval =
        FOREVERVALIDATOR_SEARCH_FINISH_STATE_TICKS;
constexpr std::uint32_t FinishCheckpointInvalidTick = UINT32_MAX;

template<typename... Arguments, std::size_t... Indices>
cudaError_t LaunchRuntimeKernelImpl(
        const void *function,
        std::uint32_t blocks,
        std::uint32_t blockSize,
        std::tuple<Arguments...> &arguments,
        std::index_sequence<Indices...>,
        std::size_t sharedBytes = 0u) {
    std::array<void *, sizeof...(Arguments)> pointers{
            static_cast<void *>(&std::get<Indices>(arguments))...};
    return cudaLaunchKernel(
            function,
            dim3(blocks, 1u, 1u),
            dim3(blockSize, 1u, 1u),
            pointers.data(),
            sharedBytes,
            nullptr);
}

template<typename... Arguments>
cudaError_t LaunchRuntimeKernel(
        const void *function,
        std::uint32_t blocks,
        Arguments... arguments) {
    std::tuple<Arguments...> storage(arguments...);
    return LaunchRuntimeKernelImpl(
            function,
            blocks,
            SimulationBlockSize,
            storage,
            std::index_sequence_for<Arguments...>{});
}

enum class DeviceCandidateStatus : std::uint32_t {
    Success,
    Cancelled,
    CapacityExceeded,
    UnsupportedPhysicsTransition,
    ScriptMemoryExceeded,
};

using cuda_search_detail::ControlsFromState;
using cuda_search_detail::DeviceControlState;
using cuda_search_detail::DeviceSample;
using cuda_search_detail::InvalidCandidateSlot;
using cuda_search_detail::MoreScriptedRows;
using cuda_search_detail::ApplyControlEvent;
using cuda_search_detail::StuntsFromState;
using cuda_search_detail::StrictlyBetter;
namespace modifier_ops = cuda_search_modifier_detail;
namespace sparse_events = cuda::sparse_candidate_events;

struct DeviceBatchSummary {
    CudaSearchStatus status = CudaSearchStatus::Success;
    std::uint32_t admittedCandidateCount = 0u;
    std::uint32_t evaluatedCandidateCount = 0u;
    std::uint64_t evaluatorCalls = 0u;
    std::uint64_t totalMutationCount = 0u;
    std::uint64_t mutationImprovementCount = 0u;
    std::uint32_t globalEventCount = 0u;
    bool bestChanged = false;
    bool bestValid = false;
    bool bestMutation = false;
    std::uint64_t bestCandidateId = 0u;
    std::uint32_t bestMutationCount = 0u;
};

// What the candidates of a batch add up to, each adding its own (zeroed
// before; slots are kept from 1 and the first from the end, for that).
struct DeviceBatchTally {
    unsigned long long totalMutationCount;
    std::uint32_t evaluatedCandidateCount;
    std::uint32_t lastFailedSlot;
    std::uint32_t scriptMemoryExceeded;
    std::uint32_t improvingCount;
    std::uint32_t firstImprovingFromEnd;
    std::uint32_t lastImprovingSlot;
    // How often the best changes when they are gone through in order.
    std::uint32_t improvements;
};

// The best of ChunkSize neighbouring candidates among those that improve on
// the batch's incumbent (InvalidCandidateSlot: none does).
constexpr std::uint32_t ChunkSize = 32u;
struct ChunkBest {
    double score;
    std::uint32_t eventCount;
    std::uint32_t slot;
};

// Why the last allocation of this thread was refused (for the diagnostic).
thread_local std::string lastAllocationRefusal;

void RefuseAllocation(const char *what, std::size_t bytes, std::size_t available,
                      std::size_t total, cudaError_t error) {
    char text[200];
    std::snprintf(text, sizeof(text), "%s of %.1f MiB with %.1f of %.1f MiB free%s%s", what,
                  bytes / 1048576.0, available / 1048576.0, total / 1048576.0,
                  error != cudaSuccess ? ": " : "", error != cudaSuccess ? cudaGetErrorString(error) : "");
    lastAllocationRefusal = text;
}

// Gives up device memory that is only kept for a later session (the map
// tables: CoreMapUse), before an allocation is refused: whether there was any.
bool GiveUpIdleMemory();

// cudaMemGetInfo's free memory, or the card's own count when lower (HIP's
// leaves out what graphics hold: gpu_memory_budget.h).
std::size_t CardFreeMemory(std::size_t available) {
    int device = 0;
    char busId[32] = {};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetPCIBusId(busId, static_cast<int>(sizeof(busId)), device) != cudaSuccess) {
        return available;
    }
    const std::optional<std::uint64_t> card = CardFreeMemoryBytes(busId);
    return card && *card < available ? static_cast<std::size_t>(*card) : available;
}

// Whether a session made in place of another (a promoted best) takes over its
// device memory (0: it is freed and allocated again).
#if !defined(FOREVERVALIDATOR_SEARCH_REUSES_MEMORY)
#define FOREVERVALIDATOR_SEARCH_REUSES_MEMORY 1
#endif
// A session that starts from a known best records its baseline's snapshots
// before its first batch of at least so many candidates (0: never, and they
// all begin at the branch).
#if !defined(FOREVERVALIDATOR_SEARCH_LATE_SNAPSHOTS)
#define FOREVERVALIDATOR_SEARCH_LATE_SNAPSHOTS 256
#endif

// The device memory of a closed session, for the allocations of the one made
// in its place. While one of these exists, this thread's DeviceAllocations
// come from it where a block of about the size is there; what is left is
// freed at its end. An allocation passes the same check of the card's memory
// as if the old session had been freed.
class ReusedDeviceMemory {
public:
    ReusedDeviceMemory() : previous_(Current()) { Current() = this; }
    ~ReusedDeviceMemory() {
        Current() = previous_;
        Release();
    }
    ReusedDeviceMemory(const ReusedDeviceMemory &) = delete;
    ReusedDeviceMemory &operator=(const ReusedDeviceMemory &) = delete;

    static ReusedDeviceMemory *&Current() {
        static thread_local ReusedDeviceMemory *current = nullptr;
        return current;
    }

    // Until it is over, memory that is given up comes here.
    void Collect(bool collecting) { collecting_ = collecting; }

    bool Keep(void *data, std::size_t bytes) {
        if (!collecting_ || count_ == blocks_.size()) return false;
        blocks_[count_++] = {data, bytes};
        bytes_ += bytes;
        return true;
    }

    // The smallest block that holds so many bytes and wastes little.
    void *Take(std::size_t bytes, std::size_t *held) {
        std::size_t best = count_;
        for (std::size_t index = 0u; index < count_; ++index) {
            if (blocks_[index].bytes >= bytes &&
                blocks_[index].bytes - bytes <= bytes / 8u + 4096u &&
                (best == count_ ||
                 blocks_[index].bytes < blocks_[best].bytes)) {
                best = index;
            }
        }
        if (best == count_) return nullptr;
        const Block taken = blocks_[best];
        blocks_[best] = blocks_[--count_];
        bytes_ -= taken.bytes;
        *held = taken.bytes;
        return taken.data;
    }

    std::size_t Bytes() const { return bytes_; }

    void Release() {
        while (count_ != 0u) {
            cudaFree(blocks_[--count_].data);
            GpuSearchMemoryHeld() -= blocks_[count_].bytes;
        }
        bytes_ = 0u;
    }

private:
    struct Block {
        void *data = nullptr;
        std::size_t bytes = 0u;
    };
    std::array<Block, 128u> blocks_{};
    std::size_t count_ = 0u;
    std::size_t bytes_ = 0u;
    bool collecting_ = false;
    ReusedDeviceMemory *previous_ = nullptr;
};

template<typename T>
class DeviceAllocation {
public:
    DeviceAllocation() = default;
    ~DeviceAllocation() { Reset(); }
    DeviceAllocation(const DeviceAllocation &) = delete;
    DeviceAllocation &operator=(const DeviceAllocation &) = delete;
    DeviceAllocation(DeviceAllocation &&other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          count_(std::exchange(other.count_, 0u)),
          held_(std::exchange(other.held_, 0u)) {}
    DeviceAllocation &operator=(DeviceAllocation &&other) noexcept {
        if (this != &other) {
            Reset();
            data_ = std::exchange(other.data_, nullptr);
            count_ = std::exchange(other.count_, 0u);
            held_ = std::exchange(other.held_, 0u);
        }
        return *this;
    }

    bool Allocate(std::size_t count) {
        Reset();
        if (count == 0u) {
            return true;
        }
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            RefuseAllocation("an impossible size", 0u, 0u, 0u, cudaSuccess);
            return false;
        }
        std::size_t available = 0, total = 0;
        cudaError_t info = cudaMemGetInfo(&available, &total);
        if (info == cudaSuccess) available = CardFreeMemory(available);
        ReusedDeviceMemory *const reused = ReusedDeviceMemory::Current();
        if (reused != nullptr && reused->Bytes() != 0u && info == cudaSuccess) {
            const bool fits = GpuAllocationFitsNow(
                    count * sizeof(T),
                    std::min(available + reused->Bytes(), total), total);
            void *const data = fits
                    ? reused->Take(count * sizeof(T), &held_) : nullptr;
            if (data != nullptr) {
                data_ = static_cast<T *>(data);
                count_ = count;
                return true;
            }
            if (!GpuAllocationFitsNow(
                        count * sizeof(T), available, total)) {
                // (what is kept for later allocations may be the shortage)
                reused->Release();
                info = cudaMemGetInfo(&available, &total);
                if (info == cudaSuccess) available = CardFreeMemory(available);
            }
        }
        if (info == cudaSuccess &&
            !GpuAllocationFitsNow(count * sizeof(T), available, total) &&
            GiveUpIdleMemory()) {
            info = cudaMemGetInfo(&available, &total);
            if (info == cudaSuccess) available = CardFreeMemory(available);
        }
        if (info != cudaSuccess ||
            !GpuAllocationFitsNow(count * sizeof(T), available, total)) {
            RefuseAllocation("device memory", count * sizeof(T), available, total, info);
            return false;
        }
        cudaError_t error = cudaMalloc(
                reinterpret_cast<void **>(&data_), count * sizeof(T));
        if (error == cudaErrorMemoryAllocation && GiveUpIdleMemory()) {
            static_cast<void>(cudaGetLastError());
            error = cudaMalloc(
                    reinterpret_cast<void **>(&data_), count * sizeof(T));
        }
        if (error != cudaSuccess) {
            data_ = nullptr;
            RefuseAllocation("device memory", count * sizeof(T), available, total, error);
            return false;
        }
        count_ = count;
        held_ = count * sizeof(T);
        GpuSearchMemoryHeld() += held_;
        return true;
    }

    void Reset() {
        if (data_ != nullptr) {
            ReusedDeviceMemory *const reused = ReusedDeviceMemory::Current();
            if (reused == nullptr || !reused->Keep(data_, held_)) {
                cudaFree(data_);
                GpuSearchMemoryHeld() -= held_;
            }
        }
        data_ = nullptr;
        count_ = 0u;
        held_ = 0u;
    }

    T *Get() const { return data_; }
    std::size_t Count() const { return count_; }
    std::size_t Bytes() const { return count_ * sizeof(T); }
    // Of the card's memory (a reused block may be a little larger).
    std::size_t HeldBytes() const { return held_; }

private:
    T *data_ = nullptr;
    std::size_t count_ = 0u;
    std::size_t held_ = 0u;
};

class MappedCancellation {
public:
    MappedCancellation() = default;
    ~MappedCancellation() { Reset(); }
    MappedCancellation(const MappedCancellation &) = delete;
    MappedCancellation &operator=(const MappedCancellation &) = delete;

    bool Allocate() {
        Reset();
        // The kernels poll it while they run: on AMD it must be fine-grained
        // (coherent), else a kernel may read a cached 0 until it ends.
#if defined(__HIP_PLATFORM_AMD__)
        // hipHostMalloc: hipHostAlloc refuses the coherent flag (ROCm 7.2,
        // "invalid argument")
        const cudaError_t error = hipHostMalloc(
                reinterpret_cast<void **>(&host_), sizeof(*host_),
                hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent);
#else
        const cudaError_t error = cudaHostAlloc(
                reinterpret_cast<void **>(&host_), sizeof(*host_),
                cudaHostAllocMapped | cudaHostAllocPortable);
#endif
        if (error != cudaSuccess) {
            host_ = nullptr;
            RefuseAllocation("mapped host memory", sizeof(*host_), 0u, 0u, error);
            return false;
        }
        const cudaError_t mapped = cudaHostGetDevicePointer(
                reinterpret_cast<void **>(&device_), host_, 0u);
        if (mapped != cudaSuccess) {
            Reset();
            RefuseAllocation("mapping host memory", sizeof(*host_), 0u, 0u, mapped);
            return false;
        }
        *host_ = 0u;
        return true;
    }

    void Reset() {
        if (host_ != nullptr) {
            cudaFreeHost(host_);
        }
        host_ = nullptr;
        device_ = nullptr;
    }

    std::uint32_t *Host() const { return host_; }
    std::uint32_t *Get() const { return device_; }
    std::size_t HeldBytes() const { return sizeof(std::uint32_t); }

private:
    std::uint32_t *host_ = nullptr;
    std::uint32_t *device_ = nullptr;
};

class Event {
public:
    Event() {
        valid_ = cudaEventCreate(&event_) == cudaSuccess;
    }
    ~Event() {
        if (valid_) {
            cudaEventDestroy(event_);
        }
    }
    bool Valid() const { return valid_; }
    cudaEvent_t Get() const { return event_; }

private:
    cudaEvent_t event_{};
    bool valid_ = false;
};

std::string CudaFailure(const char *operation, cudaError_t error) {
    return std::string(operation) + " failed: " +
            cudaGetErrorName(error) + " (" +
            cudaGetErrorString(error) + ")";
}

// A slice's limits: at most `ticks` ticks (UINT32_MAX: none), until the
// timer passes `time` units after the candidate's launch began (0: none).
// Every candidate runs one tick at least.
struct SliceLimits {
    std::uint32_t ticks = UINT32_MAX;
    std::uint64_t time = 0u;

    __host__ __device__ bool Any() const {
        return ticks != UINT32_MAX || time != 0u;
    }
};

constexpr std::uint32_t SliceSlots = 3u;   // (SlicedLaunch::kSlots)
// When the first block of this launch began (launch_start.h). word: 0 before it.
__device__ __forceinline__ std::uint64_t LaunchStarted(std::uint32_t *word) {
    const std::uint64_t now = cuda::SliceTimer();
    return LaunchBegan(now, atomicCAS(word, 0u, LaunchMark(now)));
}

// Words the GPU copies to and the host reads after an event (page-locked).
class PinnedWords {
public:
    PinnedWords() = default;
    ~PinnedWords() { Reset(); }
    PinnedWords(const PinnedWords &) = delete;
    PinnedWords &operator=(const PinnedWords &) = delete;

    bool Allocate(std::size_t count) {
        Reset();
        if (cudaMallocHost(reinterpret_cast<void **>(&words_),
                           count * sizeof(*words_)) != cudaSuccess) {
            words_ = nullptr;
            return false;
        }
        return true;
    }
    std::uint32_t *Get() const { return words_; }

private:
    void Reset() {
        if (words_ != nullptr) {
            cudaFreeHost(words_);
            words_ = nullptr;
        }
    }
    std::uint32_t *words_ = nullptr;
};

// Runs a launch in slices until no candidate runs any more: each slice runs
// every candidate on within `limits`, at most two are queued at once so the
// GPU never waits for the host, and each is measured. A slice zeroes its
// running word, which candidates still running set and the host reads once
// the slice is done. launch(resumed, limits, running) queues one; cancel()
// is asked while waiting and, once it says so, a slice of no tick records
// the cancellation and no further one is queued.
//
// A time limit is each candidate's: `scale` (kept from batch to batch)
// stretches it so that a slice that ran to it takes about `milliseconds`
// (the GPU may run fewer of the launch's blocks at once than it reports).
class SlicedLaunch {
public:
    static constexpr std::uint32_t kSlots = SliceSlots;

    template <typename Launch, typename Cancel>
    cudaError_t Run(
            const SliceLimits &base,
            double milliseconds,
            double &scale,
            std::uint32_t *runningDevice,
            std::uint32_t *runningHost,
            Launch &&launch,
            Cancel &&cancel,
            double mostScale = 4.0) {
        base_ = base;
        mostScale_ = mostScale;
        milliseconds_ = milliseconds;
        scale = std::min(scale, mostScale);   // (what another kind of launch learnt)
        scale_ = &scale;
        cudaError_t error = Queue(launch, false, Limits(), runningDevice, runningHost);
        while (error == cudaSuccess) {
            if (queued_ == kDepth) {
                error = WaitOldest(cancel);
                if (error != cudaSuccess || over_) {
                    break;
                }
                if (cancelled_) {
                    SliceLimits none;
                    none.ticks = 0u;
                    error = Queue(launch, true, none, runningDevice, runningHost);
                    break;
                }
            }
            error = Queue(launch, true, Limits(), runningDevice, runningHost);
        }
        return error;
    }

    // After the batch (every slice done): the slices still unmeasured.
    void Finish() {
        while (queued_ != 0u) {
            Measure();
        }
    }

    std::uint32_t Launches() const { return launches_; }
    double LongestMilliseconds() const { return longest_; }
    // What the last slice that is over left in its running word (0: none is over yet).
    std::uint32_t LastRunning() const { return lastRunning_; }
    // Asked with each slice that is over, in their order: its slot, whether it ran to its time limit, its milliseconds (with all that was done before its
    // kernel: LongestMilliseconds() and the next slices' length go by the kernel alone, where KernelBegins() said when that is).
    std::function<void(std::uint32_t, bool, double)> measured;
    // From within 'launch': the slice's kernel comes now, and what went before it were others (the map table's), or the processor's time.
    void KernelBegins() {
        Slice &slice = slices_[(first_ + queued_) % kSlots];
        slice.apart = slice.kernel.Valid() && cudaEventRecord(slice.kernel.Get()) == cudaSuccess;
    }
    // From within 'launch': a second kernel comes now. It is a launch of its own: LongestMilliseconds() has each for itself, the next
    // slices' length goes by both.
    void NextKernelBegins() {
        Slice &slice = slices_[(first_ + queued_) % kSlots];
        slice.two = slice.second.Valid() && cudaEventRecord(slice.second.Get()) == cudaSuccess;
    }
    // So many slices one after the other in which no attempt ended, and five minutes of them, are an error: a kernel that never gets
    // further must not hold the search for ever. (Where all attempts end on the same tick, a slow card has thousands before it.)
    std::uint32_t mostStalls = UINT32_MAX;
    // For measurements (FOREVERVALIDATOR_CORE_SAYS=2): each slice's milliseconds, and how many attempts it left.
    static bool Traces() { static const bool traces = [] { const char *const said = std::getenv("FOREVERVALIDATOR_CORE_SAYS"); return said != nullptr && std::atoi(said) > 1; }(); return traces; }
    const std::vector<std::pair<float, std::uint32_t>> &Trace() const { return trace_; }

private:
    static constexpr std::uint32_t kDepth = 2u;
    struct Slice {
        Event started;
        Event kernel;
        Event second;
        Event finished;
        std::uint32_t slot = 0u;
        bool timed = false;
        bool apart = false;   // (kernel is recorded)
        bool two = false;     // (second is)
    };

    SliceLimits Limits() const {
        SliceLimits limits = base_;
        if (limits.time != 0u) {
            limits.time = std::max<std::uint64_t>(
                    1u, static_cast<std::uint64_t>(
                                static_cast<double>(base_.time) * *scale_));
        }
        return limits;
    }

    template <typename Launch>
    cudaError_t Queue(Launch &launch, bool resumed, const SliceLimits &limits,
                      std::uint32_t *runningDevice, std::uint32_t *runningHost) {
        const std::uint32_t slot = (first_ + queued_) % kSlots;
        Slice &slice = slices_[slot];
        if (!slice.started.Valid() || !slice.finished.Valid()) {
            return cudaErrorMemoryAllocation;
        }
        cudaEventRecord(slice.started.Get());
        slice.apart = slice.two = false;
        // (and behind the slots' words, when each one's launch began)
        cudaError_t error = cudaMemsetAsync(runningDevice + slot, 0, sizeof(*runningDevice));
        if (error == cudaSuccess) error = cudaMemsetAsync(runningDevice + kSlots + slot, 0, sizeof(*runningDevice));
        if (error == cudaSuccess) {
            error = launch(resumed, limits, runningDevice + slot);
        }
        if (error == cudaSuccess) {
            error = cudaMemcpyAsync(runningHost + slot, runningDevice + slot,
                                    sizeof(*runningHost), cudaMemcpyDeviceToHost);
        }
        if (error != cudaSuccess) {
            return error;
        }
        cudaEventRecord(slice.finished.Get());
        slice.slot = slot;
        slice.timed = limits.time != 0u;
        runningHost_ = runningHost;
        ++queued_;
        ++launches_;
        return cudaSuccess;
    }

    template <typename Cancel>
    cudaError_t WaitOldest(Cancel &cancel) {
        const Slice &slice = slices_[first_];
        cudaError_t error;
        while ((error = cudaEventQuery(slice.finished.Get())) ==
               cudaErrorNotReady) {
            if (!cancelled_ && cancel()) {
                cancelled_ = true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (error != cudaSuccess) {
            return error;
        }
        const std::uint32_t before = lastRunning_;
        lastRunning_ = runningHost_[slice.slot];
        const bool ranOut = lastRunning_ != 0u;
        stalls_ = lastRunning_ == before ? stalls_ + 1u : 0u;
        if (stalls_ == 0u) lastEnd_ = std::chrono::steady_clock::now();
        if (ranOut && stalls_ >= mostStalls && std::chrono::steady_clock::now() - lastEnd_ > std::chrono::minutes(5)) return cudaErrorUnknown;
        if (!ranOut) {
            over_ = true;
        }
        Measure(ranOut && slice.timed);
        return cudaSuccess;
    }

    // timed: the slice ran to its time limit (candidates still ran after it)
    void Measure(bool timed = false) {
        Slice &slice = slices_[first_];
        float milliseconds = 0.0f;
        if (cudaEventElapsedTime(&milliseconds, slice.started.Get(),
                                 slice.finished.Get()) == cudaSuccess) {
            if (measured) measured(slice.slot, timed, milliseconds);
            if (float its = 0.0f; slice.apart && cudaEventElapsedTime(&its, slice.kernel.Get(), slice.finished.Get()) == cudaSuccess) milliseconds = its;
            float one = milliseconds;
            if (float other = 0.0f; slice.two && cudaEventElapsedTime(&other, slice.second.Get(), slice.finished.Get()) == cudaSuccess) one = std::max(other, milliseconds - other);
            longest_ = std::max(longest_, static_cast<double>(one));
            if (Traces()) trace_.push_back({milliseconds, lastRunning_});
            if (timed && milliseconds > 0.0f) {
                // (a step at a time: the next slice is queued already)
                const double step = std::clamp(
                        milliseconds_ / milliseconds, 0.7, 1.4);
                *scale_ = std::clamp(*scale_ * step, 1.0 / 64.0, mostScale_);
            }
        }
        first_ = (first_ + 1u) % kSlots;
        --queued_;
    }

    std::array<Slice, kSlots> slices_;
    std::vector<std::pair<float, std::uint32_t>> trace_;
    SliceLimits base_;
    double milliseconds_ = 0.0;
    double mostScale_ = 4.0;
    double *scale_ = nullptr;
    std::uint32_t *runningHost_ = nullptr;
    std::uint32_t first_ = 0u;
    std::uint32_t queued_ = 0u;
    std::uint32_t launches_ = 0u;
    std::uint32_t lastRunning_ = 0u;
    std::uint32_t stalls_ = 0u;
    std::chrono::steady_clock::time_point lastEnd_ = std::chrono::steady_clock::now();
    double longest_ = 0.0;
    bool cancelled_ = false;
    bool over_ = false;
};

// How long each of a batch's launches takes that are not slices: a mark in
// front of the first and one behind each (the events stay for the next batch).
class LaunchMarks {
public:
    void Begin() {
        count_ = 0u;
        Mark(0u);
    }
    // launched: what lies between the mark before and this one is a launch,
    // and of which kind (0: is none)
    void Mark(std::uint32_t launched = 1u) {
        if (count_ == marks_.size()) marks_.push_back(std::make_unique<Event>());
        if (!marks_[count_]->Valid()) return;
        cudaEventRecord(marks_[count_]->Get());
        launched_.resize(marks_.size());
        launched_[count_++] = launched;
    }
    // Waits for the last one: its milliseconds (below 0: not known).
    double WaitForLast() const {
        float milliseconds = -1.0f;
        if (count_ < 2u || cudaEventSynchronize(marks_[count_ - 1u]->Get()) != cudaSuccess ||
            cudaEventElapsedTime(&milliseconds, marks_[count_ - 2u]->Get(), marks_[count_ - 1u]->Get()) != cudaSuccess) return -1.0;
        return milliseconds;
    }
    // (the card has done them all)
    double LongestMilliseconds(std::uint32_t kind = 0u) const {
        double longest = 0.0;
        for (std::size_t mark = 1u; mark < count_; ++mark) {
            if (kind != 0u && launched_[mark] != kind) continue;
            float milliseconds = 0.0f;
            if (launched_[mark] != 0u && cudaEventElapsedTime(&milliseconds, marks_[mark - 1u]->Get(), marks_[mark]->Get()) == cudaSuccess) {
                longest = std::max(longest, static_cast<double>(milliseconds));
            }
        }
        return longest;
    }

private:
    std::vector<std::unique_ptr<Event>> marks_;
    std::vector<std::uint32_t> launched_;
    std::size_t count_ = 0u;
};

bool CanonicalBaselineInputs(
        const std::vector<CudaSearchInputEvent> &inputs,
        std::int64_t mutableFromTimeMs) {
    bool mutableInputSeen = false;
    std::int32_t previousMutableTime = INT32_MIN;
    for (std::size_t index = 0u; index < inputs.size(); ++index) {
        const CudaSearchInputEvent &input = inputs[index];
        if (input.timeMs < mutableFromTimeMs) {
            if (mutableInputSeen) {
                return false;
            }
            continue;
        }
        mutableInputSeen = true;
        if (input.timeMs < 0 ||
            input.timeMs < previousMutableTime ||
            (input.valueKind == 2u &&
             (input.value < -65536 || input.value > 65536)) ||
            (input.valueKind == 1u &&
             input.value != 0 && input.value != 1)) {
            return false;
        }
        for (std::size_t duplicate = index;
             duplicate != 0u &&
             inputs[duplicate - 1u].timeMs == input.timeMs;
             --duplicate) {
            if (inputs[duplicate - 1u].action == input.action) {
                return false;
            }
        }
        previousMutableTime = input.timeMs;
    }
    return true;
}

std::uint32_t CompactOutputEditCapacity(
        const CudaSearchExecutorConfiguration &configuration) {
    std::uint64_t baselineEdits = 0u;
    std::uint64_t insertedEdits = 0u;
    const auto baselineMatches =
            [&](const CudaSearchModifierConfiguration &modifier,
                const auto &selected) {
                return static_cast<std::uint64_t>(std::count_if(
                        configuration.baselineInputs.begin(),
                        configuration.baselineInputs.end(),
                        [&](const CudaSearchInputEvent &event) {
                            return event.timeMs >=
                                            modifier.window.minimumTimeMs &&
                                    event.timeMs <=
                                            modifier.window.maximumTimeMs &&
                                    selected(event);
                        }));
            };
    for (const CudaSearchModifierConfiguration &modifier :
         configuration.modifiers) {
        switch (modifier.kind) {
        case CudaSearchModifierKind::RandomSteering:
            baselineEdits += baselineMatches(
                    modifier,
                    [](const CudaSearchInputEvent &event) {
                        return event.action == 4u &&
                                event.valueKind == 2u;
                    });
            break;
        case CudaSearchModifierKind::ExistingEvent:
            baselineEdits += modifier.maximumCount;
            break;
        case CudaSearchModifierKind::SmoothSteering: {
            const std::uint64_t windowTicks =
                    static_cast<std::uint64_t>(
                            modifier.window.maximumTimeMs -
                            modifier.window.minimumTimeMs) /
                            configuration.tickDurationMs +
                    1u;
            const std::uint64_t radiusTicks =
                    static_cast<std::uint64_t>(
                            modifier.timeParameterMs) *
                            2u /
                            configuration.tickDurationMs +
                    1u;
            insertedEdits +=
                    static_cast<std::uint64_t>(
                            modifier.minimumCount) *
                    std::min(windowTicks, radiusTicks);
            break;
        }
        case CudaSearchModifierKind::InputInsertion:
            for (const CudaSearchChannel *channel :
                 {&modifier.steering,
                  &modifier.accelerate,
                  &modifier.brake}) {
                if (channel->enabled != 0u) {
                    insertedEdits +=
                            static_cast<std::uint64_t>(
                                    channel->maximumCount) *
                            (channel->maximumHoldMs > 0 ? 2u : 1u);
                }
            }
            break;
        case CudaSearchModifierKind::InputDeletion:
            break;
        }
    }
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(
            configuration.maximumEventCount,
            std::min<std::uint64_t>(
                    configuration.baselineInputs.size(),
                    baselineEdits) +
                    insertedEdits));
}

// How many events the sparse candidates' passes can change at the most. (An insertion has two places while it is merged, with a hold or not.)
// Each segment that changes has all of a pass, and what gives the controls back after it.
std::uint32_t SparseEditCapacity(const CudaSearchExecutorConfiguration &configuration) {
    std::uint64_t edits = CompactOutputEditCapacity(configuration);
    for (const CudaSearchModifierConfiguration &modifier : configuration.modifiers) {
        if (modifier.kind != CudaSearchModifierKind::InputInsertion) continue;
        for (const CudaSearchChannel *channel : {&modifier.steering, &modifier.accelerate, &modifier.brake}) {
            if (channel->enabled != 0u && channel->maximumHoldMs <= 0) edits += channel->maximumCount;
        }
    }
    if (!configuration.mutationSegments.empty()) {
        // (all of them may be asked to change later)
        edits = (edits + cuda_search_detail::MostRestoredControls) * configuration.mutationSegments.size();
    }
    return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(edits, 1u, configuration.maximumEventCount));
}

__device__ bool IsAnalog(const CudaSearchInputEvent &event) {
    return event.valueKind == 2u;
}

__device__ bool IsSwitch(const CudaSearchInputEvent &event) {
    return event.valueKind == 1u;
}

__device__ bool IsSteerAction(std::uint32_t action) {
    return action == 4u;
}

__device__ std::int32_t SaturateAnalog(std::int64_t value) {
    if (value < -65536) {
        return -65536;
    }
    if (value > 65536) {
        return 65536;
    }
    return static_cast<std::int32_t>(value);
}

__device__ bool SameEvent(const CudaSearchInputEvent &left,
                          const CudaSearchInputEvent &right) {
    return left.timeMs == right.timeMs &&
            left.action == right.action &&
            left.valueKind == right.valueKind &&
            left.value == right.value;
}

__device__ CudaSearchInputEvent CandidateInputAt(
        const CudaSearchInputEvent *baselineInputs,
        const CudaSearchInputEvent *materializedInputs,
        const std::int32_t *compactValues,
        const std::uint32_t *compactOffsets,
        bool compact,
        std::uint32_t index,
        std::uint32_t candidateSlot,
        std::uint32_t candidateStride) {
    if (!compact) {
        return materializedInputs[index];
    }
    CudaSearchInputEvent result = baselineInputs[index];
    const std::uint32_t offset = compactOffsets[index];
    if (offset != UINT32_MAX) {
        result.value = compactValues[
                static_cast<std::uint64_t>(offset) *
                        candidateStride +
                candidateSlot];
    }
    return result;
}

class CandidateInputCursor {
public:
    __device__ CandidateInputCursor(
            const CudaSearchInputEvent *baselineInputs,
            std::uint32_t baselineInputCount,
            const CudaSearchInputEvent *materializedInputs,
            const std::int32_t *compactValues,
            const std::uint32_t *compactOffsets,
            bool compactRandom,
            bool compactEdits,
            bool sparseEvents,
            cuda::candidate_events::CoalescedEditStorage edits,
            sparse_events::Storage sparseStorage,
            std::uint32_t finalCount,
            std::uint32_t candidateSlot,
            std::uint32_t candidateStride)
        : baselineInputs_(baselineInputs),
          materializedInputs_(materializedInputs),
          compactValues_(compactValues),
          compactOffsets_(compactOffsets),
          compactRandom_(compactRandom),
          compactEdits_(compactEdits),
          sparseEvents_(sparseEvents),
          candidateSlot_(candidateSlot),
          candidateStride_(candidateStride),
          finalCount_(finalCount),
          editCursor_({
                  {baselineInputs, baselineInputCount, 0},
                  edits,
                  candidateSlot,
                  finalCount}),
          sparseCursor_(
                  baselineInputs, sparseStorage,
                  candidateSlot, finalCount) {}

    __device__ bool Next(CudaSearchInputEvent *event) {
        if (sparseEvents_) {
            return sparseCursor_.Next(event);
        }
        if (compactEdits_) {
            return editCursor_.Next(event);
        }
        if (index_ >= finalCount_) {
            return false;
        }
        *event = CandidateInputAt(
                baselineInputs_, materializedInputs_,
                compactValues_, compactOffsets_, compactRandom_,
                index_++, candidateSlot_, candidateStride_);
        return true;
    }

private:
    const CudaSearchInputEvent *baselineInputs_ = nullptr;
    const CudaSearchInputEvent *materializedInputs_ = nullptr;
    const std::int32_t *compactValues_ = nullptr;
    const std::uint32_t *compactOffsets_ = nullptr;
    bool compactRandom_ = false;
    bool compactEdits_ = false;
    bool sparseEvents_ = false;
    std::uint32_t candidateSlot_ = 0u;
    std::uint32_t candidateStride_ = 0u;
    std::uint32_t finalCount_ = 0u;
    std::uint32_t index_ = 0u;
    cuda::candidate_events::CandidateCursor editCursor_;
    sparse_events::Cursor sparseCursor_;
};

class DeviceMt19937 {
public:
    __device__ DeviceMt19937(std::uint32_t *stateWords,
                             std::uint32_t slot,
                             std::uint32_t stride)
        : stateWords_(stateWords), slot_(slot), stride_(stride) {}

    __device__ void Seed(std::uint32_t seed,
                         std::uint64_t candidateId,
                         std::uint32_t passIndex) {
        const std::uint32_t seeds[4]{
                seed,
                static_cast<std::uint32_t>(candidateId),
                static_cast<std::uint32_t>(candidateId >> 32u),
                passIndex};
        // std::seed_seq's generate() for 624 words: in each of its two
        // passes a step from word k changes the words k + 306, k + 317 and
        // k. Only what the last of the three gets is stored, once a step:
        // it tells the other two as well, so every word is made from what
        // was stored 306, 317, 318 and 11 steps before. What a loop has
        // read or made in its last 13 steps stays in registers (unrolled
        // by 13 these are never moved). A half of the memory traffic of
        // keeping the words themselves.
        constexpr std::uint32_t n = 624u;
        constexpr std::uint32_t unchanged = 0x8b8b8b8bu;
        // (what was made in step k - 13 ... k - 1, and what is stored for
        // 13 neighbouring words)
        std::uint32_t made[13], kept[13];
#pragma unroll
        for (std::uint32_t index = 0u; index < 13u; ++index) {
            made[index] = 0u;
            kept[index] = 0u;
        }
        // The first pass. (Step 0, whose argument is 0 as its three words
        // are equal and cancel to one of them: 0x8b8b8b8b mixed gives
        // 1371501266.)
        std::uint32_t previous = 1371501266u + 4u;
        State(0u) = previous;
        Push(made, previous);
#pragma unroll 13
        for (std::uint32_t k = 1u; k < 306u; ++k) {
            // (made[2] is 0 before the 11th step)
            previous = 1664525u * Mixed(unchanged ^ (unchanged + made[2]) ^ previous) +
                       k + (k <= 4u ? seeds[k - 1u] : 0u);
            State(k) = previous;
            Push(made, previous);
        }
#pragma unroll 1
        for (std::uint32_t k = 306u; k < 318u; ++k) {
            const std::uint32_t from = k - 306u;
            Push(kept, State(from));
            const std::uint32_t own =
                    unchanged + kept[12] - from -
                    (from == 0u ? 4u : from <= 4u ? seeds[from - 1u] : 0u) +
                    kept[1];
            previous = 1664525u * Mixed(own ^ (unchanged + made[2]) ^ previous) + k;
            State(k) = previous;
            Push(made, previous);
        }
#pragma unroll 13
        for (std::uint32_t k = 318u; k < n; ++k) {
            const std::uint32_t from = k - 306u;
            Push(kept, State(from));
            const std::uint32_t own = unchanged + kept[12] - from + kept[1];
            previous = 1664525u * Mixed(own ^ (kept[0] + made[2]) ^ previous) + k;
            State(k) = previous;
            Push(made, previous);
        }
        // The second one. (kept: the words k + 306 ... k + 318)
#pragma unroll
        for (std::uint32_t index = 0u; index < 13u; ++index) {
            made[index] = 0u;
        }
#pragma unroll 1
        for (std::uint32_t index = 306u; index < 318u; ++index) {
            Push(kept, State(index));
        }
#pragma unroll 13
        for (std::uint32_t k = 0u; k < 306u; ++k) {
            Push(kept, State(k + 318u));
            const std::uint32_t own =
                    State(k) + (kept[12] - (k + 318u)) + kept[1];
            const std::uint32_t other =
                    (kept[0] + (k < 11u ? State(k + 613u) : 0u)) ^ made[2];
            previous = 1566083941u * Mixed(own + other + previous) - k;
            State(k) = previous;
            Push(made, previous);
        }
#pragma unroll 1
        for (std::uint32_t k = 306u; k < 318u; ++k) {
            Push(kept, State(k - 306u));
            const std::uint32_t own =
                    (State(k) + (k < 317u ? State(k + 307u) : 0u)) ^
                    (kept[12] + (k - 306u)) ^ (k < 317u ? 0u : kept[1]);
            previous = 1566083941u * Mixed(own + (State(k + 306u) ^ made[2]) + previous) - k;
            State(k) = previous;
            Push(made, previous);
        }
#pragma unroll 13
        for (std::uint32_t k = 318u; k < Ahead; ++k) {
            Push(kept, State(k - 306u));
            const std::uint32_t own =
                    State(k) ^ (kept[12] + (k - 306u)) ^ kept[1];
            previous = 1566083941u *
                               Mixed(own + (kept[0] ^ made[2]) + previous) -
                       k;
            State(k) = previous;
            Push(made, previous);
        }
        // (a number takes the word 397 later: the steps after the first 16
        // numbers' are done if more are asked for)
        made_ = Ahead;
        cursor_ = 0u;
        seeded_ = true;
        ahead_ = Seeded(0u);
    }

    __device__ std::uint32_t Next() {
        // (each word is renewed when it is taken: few are)
        if (cursor_ >= 624u) {
            cursor_ = 0u;
            seeded_ = false;
        }
        std::uint32_t value = Renew(cursor_++);
        value ^= value >> 11u;
        value ^= (value << 7u) & 0x9d2c5680u;
        value ^= (value << 15u) & 0xefc60000u;
        value ^= value >> 18u;
        return value;
    }

    // A number from 0 to range, of at most 32 bits.
    __device__ std::uint64_t UniformWord(std::uint64_t range) {
        if (range == UINT32_MAX) {
            return Next();
        }
        const std::uint32_t extendedRange =
                static_cast<std::uint32_t>(range + 1u);
        std::uint64_t product =
                static_cast<std::uint64_t>(Next()) * extendedRange;
        std::uint32_t low = static_cast<std::uint32_t>(product);
        if (low < extendedRange) {
            const std::uint32_t threshold =
                    static_cast<std::uint32_t>(-extendedRange) %
                    extendedRange;
            while (low < threshold) {
                product = static_cast<std::uint64_t>(Next()) * extendedRange;
                low = static_cast<std::uint32_t>(product);
            }
        }
        return product >> 32u;
    }

    // Does not call itself for the upper half: nvcc leaves the stack of a
    // function that does out of its kernel's size.
    __device__ std::uint64_t UniformUnsigned(std::uint64_t minimum,
                                             std::uint64_t maximum) {
        if (minimum > maximum) {
            const std::uint64_t swap = minimum;
            minimum = maximum;
            maximum = swap;
        }
        const std::uint64_t range = maximum - minimum;
        if (range <= UINT32_MAX) {
            return UniformWord(range) + minimum;
        }
        constexpr std::uint64_t generatorRange = UINT64_C(1) << 32u;
        std::uint64_t result = 0u;
        do {
            const std::uint64_t temporary =
                    generatorRange * UniformWord(range / generatorRange);
            result = temporary + Next();
            if (result <= range && result >= temporary) {
                break;
            }
        } while (true);
        return result + minimum;
    }

    __device__ std::uint32_t UniformU32(std::uint32_t minimum,
                                       std::uint32_t maximum) {
        return static_cast<std::uint32_t>(
                UniformUnsigned(minimum, maximum));
    }

    __device__ std::int32_t UniformS32(std::int32_t minimum,
                                      std::int32_t maximum) {
        if (minimum > maximum) {
            const std::int32_t swap = minimum;
            minimum = maximum;
            maximum = swap;
        }
        const std::uint32_t unsignedMinimum =
                static_cast<std::uint32_t>(minimum);
        const std::uint32_t range =
                static_cast<std::uint32_t>(maximum) - unsignedMinimum;
        return static_cast<std::int32_t>(
                static_cast<std::uint32_t>(
                        UniformUnsigned(0u, range)) +
                unsignedMinimum);
    }

    __device__ std::int64_t UniformS64(std::int64_t minimum,
                                      std::int64_t maximum) {
        if (minimum > maximum) {
            const std::int64_t swap = minimum;
            minimum = maximum;
            maximum = swap;
        }
        const std::uint64_t unsignedMinimum =
                static_cast<std::uint64_t>(minimum);
        const std::uint64_t range =
                static_cast<std::uint64_t>(maximum) - unsignedMinimum;
        return static_cast<std::int64_t>(
                UniformUnsigned(0u, range) + unsignedMinimum);
    }

private:
    __device__ std::uint32_t &State(std::uint32_t index) {
        return stateWords_[
                static_cast<std::uint64_t>(index) * stride_ + slot_];
    }

    static constexpr std::uint32_t Ahead = 397u + 16u;

    // A word that Seed has made: what the steps after its own did to it is not
    // stored with it.
    __device__ std::uint32_t Seeded(std::uint32_t index) {
        std::uint32_t value = State(index);
        if (index < 317u) value ^= State(index + 307u);
        if (index < 306u) value ^= State(index + 318u) + (index + 318u);
        return value;
    }

    // The next steps of the second pass, up to 52 of them.
    __device__ __noinline__ void Extend() {
        std::uint32_t made[13], kept[13];
#pragma unroll 1
        for (std::uint32_t index = 0u; index < 13u; ++index) {
            made[index] = State(made_ - 13u + index);
            kept[index] = State(made_ - 319u + index);
        }
        const std::uint32_t end = made_ + 52u < 624u ? made_ + 52u : 624u;
        std::uint32_t previous = made[12];
#pragma unroll 13
        for (std::uint32_t k = made_; k < end; ++k) {
            Push(kept, State(k - 306u));
            previous = 1566083941u *
                               Mixed((State(k) ^ (kept[12] + (k - 306u)) ^
                                      kept[1]) +
                                     (kept[0] ^ made[2]) + previous) -
                       k;
            State(k) = previous;
            Push(made, previous);
        }
        made_ = end;
    }

    __device__ static std::uint32_t Mixed(std::uint32_t value) {
        return value ^ (value >> 27u);
    }

    __device__ static void Push(std::uint32_t (&window)[13],
                                std::uint32_t last) {
#pragma unroll
        for (std::uint32_t index = 0u; index < 12u; ++index) {
            window[index] = window[index + 1u];
        }
        window[12] = last;
    }

    // (ahead_: the word at index as it was before)
    __device__ std::uint32_t Renew(std::uint32_t index) {
        if (seeded_ && index < 227u && index + 397u >= made_) Extend();
        const std::uint32_t old = ahead_;
        ahead_ = index == 623u ? State(0u)
                 : seeded_     ? Seeded(index + 1u)
                               : State(index + 1u);
        const std::uint32_t value =
                (old & 0x80000000u) | (ahead_ & 0x7fffffffu);
        const std::uint32_t renewed =
                State(index < 227u ? index + 397u : index - 227u) ^
                (value >> 1u) ^ ((value & 1u) ? 0x9908b0dfu : 0u);
        State(index) = renewed;
        return renewed;
    }

    std::uint32_t *stateWords_ = nullptr;
    std::uint32_t slot_ = 0u;
    std::uint32_t stride_ = 0u;
    std::uint32_t cursor_ = 624u;
    std::uint32_t ahead_ = 0u;
    std::uint32_t made_ = 0u;
    bool seeded_ = false;
};

__device__ void ShuffleIndices(std::uint32_t *indices,
                               std::uint32_t count,
                               DeviceMt19937 &random) {
    if (count <= 1u) {
        return;
    }
    const std::uint64_t generatorRange = UINT32_MAX;
    const std::uint64_t range = count;
    if (generatorRange / range >= range) {
        std::uint32_t index = 1u;
        if ((range % 2u) == 0u) {
            const std::uint32_t selected =
                    random.UniformU32(0u, 1u);
            const std::uint32_t swap = indices[index];
            indices[index] = indices[selected];
            indices[selected] = swap;
            ++index;
        }
        while (index != count) {
            const std::uint64_t swapRange =
                    static_cast<std::uint64_t>(index) + 1u;
            const std::uint64_t position = random.UniformUnsigned(
                    0u, swapRange * (swapRange + 1u) - 1u);
            const std::uint32_t first =
                    static_cast<std::uint32_t>(
                            position / (swapRange + 1u));
            const std::uint32_t second =
                    static_cast<std::uint32_t>(
                            position % (swapRange + 1u));
            std::uint32_t swap = indices[index];
            indices[index] = indices[first];
            indices[first] = swap;
            ++index;
            swap = indices[index];
            indices[index] = indices[second];
            indices[second] = swap;
            ++index;
        }
        return;
    }
    for (std::uint32_t index = 1u; index < count; ++index) {
        const std::uint32_t selected =
                random.UniformU32(0u, index);
        const std::uint32_t swap = indices[index];
        indices[index] = indices[selected];
        indices[selected] = swap;
    }
}

// The first places of a list of count indices after ShuffleIndices, by the
// same random numbers: what a step puts at one of them is the index it has
// come to, and nothing comes back from a later place. So the list itself is
// not needed.
constexpr std::uint32_t FirstShuffled = 8u;
__device__ void ShuffleFirstPlaces(std::uint32_t (&first)[FirstShuffled],
                                   std::uint32_t count,
                                   DeviceMt19937 &random) {
    for (std::uint32_t place = 0u; place < FirstShuffled; ++place) {
        first[place] = place;
    }
    if (count <= 1u) {
        return;
    }
    const auto exchange = [&](std::uint32_t index, std::uint32_t selected) {
        if (selected >= FirstShuffled) {
            return;
        }
        if (index < FirstShuffled) {
            const std::uint32_t other = first[index];
            first[index] = first[selected];
            first[selected] = other;
        } else {
            first[selected] = index;
        }
    };
    const std::uint64_t range = count;
    std::uint32_t index = 1u;
    if (UINT32_MAX / range < range) {
        for (; index < count; ++index) {
            exchange(index, random.UniformU32(0u, index));
        }
        return;
    }
    if ((range % 2u) == 0u) {
        exchange(index, random.UniformU32(0u, 1u));
        ++index;
    }
    while (index != count) {
        const std::uint64_t swapRange =
                static_cast<std::uint64_t>(index) + 1u;
        const std::uint64_t position = random.UniformUnsigned(
                0u, swapRange * (swapRange + 1u) - 1u);
        exchange(index++, static_cast<std::uint32_t>(
                position / (swapRange + 1u)));
        exchange(index++, static_cast<std::uint32_t>(
                position % (swapRange + 1u)));
    }
}

__device__ std::uint32_t NormalizeEvents(
        CudaSearchInputEvent *events,
        std::uint32_t count,
        CudaSearchInputEvent *temporary,
        const CudaSearchInputEvent *passBaseline,
        std::uint32_t passBaselineCount,
        std::int64_t mutableFromTimeMs,
        bool legacyMutationPipeline,
        std::uint32_t capacity) {
    (void)legacyMutationPipeline;
    return cuda::candidate_events::NormalizeWithPrefix(
            events, count, temporary,
            passBaseline, passBaselineCount,
            mutableFromTimeMs, capacity);
}

// The earliest time from which a candidate's inputs may differ from the
// baseline's, from the first entry of the two lists that does (INT32_MAX: no
// entry). Both are worked off in order, so up to it they do the same.
struct FirstChange {
    std::int32_t timeMs = INT32_MAX;
    bool found = false;

    __device__ void At(std::int32_t time) {
        if (!found) timeMs = time;
        found = true;
    }
    __device__ void At(std::int32_t left, std::int32_t right) {
        At(left < right ? left : right);
    }
    // The tick (from the branch) that first takes the changed input.
    __device__ std::uint32_t Tick(std::uint32_t tickDurationMs) const {
        return timeMs <= 0
                ? 0u
                : (static_cast<std::uint32_t>(timeMs) + tickDurationMs - 1u) /
                          tickDurationMs;
    }
};

__device__ std::uint32_t EffectiveChangeCount(
        const CudaSearchInputEvent *baseline,
        std::uint32_t baselineCount,
        const CudaSearchInputEvent *events,
        std::uint32_t eventCount,
        FirstChange *firstChange) {
    const std::uint32_t common =
            baselineCount < eventCount ? baselineCount : eventCount;
    std::uint32_t result = baselineCount > eventCount
            ? baselineCount - eventCount
            : eventCount - baselineCount;
    for (std::uint32_t index = 0u; index < common; ++index) {
        if (!SameEvent(baseline[index], events[index])) {
            firstChange->At(baseline[index].timeMs, events[index].timeMs);
            ++result;
        }
    }
    if (baselineCount != eventCount) {
        firstChange->At(baselineCount > eventCount
                ? baseline[common].timeMs : events[common].timeMs);
    }
    return result;
}

__device__ bool EncodeCandidateEdits(
        const CudaSearchInputEvent *baseline,
        std::uint32_t baselineCount,
        const CudaSearchInputEvent *events,
        std::uint32_t eventCount,
        std::uint32_t *sourceStates,
        cuda::candidate_events::CoalescedEditStorage storage,
        std::uint32_t slot) {
    storage.counts[slot] = 0u;
    storage.erasedCounts[slot] = 0u;
    for (std::uint32_t source = 0u;
         source < baselineCount; ++source) {
        sourceStates[source] = 0u;
    }

    cuda::candidate_events::EditWriter writer(storage, slot);
    std::uint32_t nextSource = 0u;
    for (std::uint32_t output = 0u;
         output < eventCount; ++output) {
        std::uint32_t source = nextSource;
        while (source < baselineCount &&
               !SameEvent(events[output], baseline[source])) {
            ++source;
        }
        if (source < baselineCount) {
            sourceStates[source] = 1u;
            nextSource = source + 1u;
        } else if (!writer.Insert(output, events[output])) {
            return false;
        }
    }
    for (std::uint32_t source = 0u;
         source < baselineCount; ++source) {
        if (sourceStates[source] != 1u &&
            !writer.Erase(source)) {
            return false;
        }
    }
    return true;
}

__device__ std::int32_t SteeringStateAt(
        const CudaSearchInputEvent *events,
        std::uint32_t count,
        std::int64_t timeMs,
        std::int32_t initialState,
        bool sortedByTime = false) {
    return modifier_ops::ChannelStateAt(
            events, count, 4u, 2u, timeMs,
            sortedByTime, initialState);
}

__device__ bool SwitchStateAt(
        const CudaSearchInputEvent *events,
        std::uint32_t count,
        std::uint32_t action,
        std::int64_t timeMs,
        bool initialState,
        bool sortedByTime = false) {
    return modifier_ops::ChannelStateAt(
                   events, count, action, 1u,
                   timeMs, sortedByTime,
                   initialState ? 1 : 0) != 0;
}

__device__ bool PushEvent(CudaSearchInputEvent *events,
                          std::uint32_t *count,
                          std::uint32_t capacity,
                          CudaSearchInputEvent event) {
    if (*count >= capacity) {
        return false;
    }
    events[*count] = event;
    ++*count;
    return true;
}

__device__ CudaSearchInputEvent AnalogEvent(
        std::int64_t timeMs,
        std::uint32_t action,
        std::int32_t value) {
    return {static_cast<std::int32_t>(timeMs), action, 2u, value};
}

__device__ CudaSearchInputEvent SwitchEvent(
        std::int64_t timeMs,
        std::uint32_t action,
        bool value) {
    return {static_cast<std::int32_t>(timeMs),
            action,
            1u,
            value ? 1 : 0};
}

__device__ std::uint32_t CollectEligible(
        const CudaSearchInputEvent *events,
        std::uint32_t count,
        std::uint32_t *eligible,
        const CudaSearchModifierConfiguration &modifier,
        bool sortedByTime) {
    return modifier_ops::CollectExistingEventEligible(
            events, count, eligible,
            modifier.window.minimumTimeMs,
            modifier.window.maximumTimeMs,
            modifier.optionFlags, sortedByTime);
}

// Both the dense and sparse insertion paths draw the same two clocks.
__device__ void DrawSteeringInsertionHold(
        const CudaSearchModifierConfiguration &modifier,
        std::uint32_t tickDurationMs,
        DeviceMt19937 &random,
        std::int64_t *start,
        std::int64_t *end) {
    const std::int64_t minimumHold = modifier.timeParameterMs;
    const std::int64_t passEnd = modifier.window.maximumTimeMs;
    *start = random.UniformS64(
                     modifier.window.minimumTimeMs / tickDurationMs,
                     (passEnd - minimumHold) / tickDurationMs) * tickDurationMs;
    const std::int64_t maximumHold = modifier.steering.maximumHoldMs;
    if (maximumHold <= 0) {
        *end = *start;
        return;
    }
    const std::int64_t remaining = passEnd - *start;
    // At zero, draw from the old full range, then clip to the window.
    const std::int64_t drawLimit = minimumHold == 0 || maximumHold <= remaining
            ? maximumHold : remaining;
    const std::int64_t hold = random.UniformS64(
            minimumHold / tickDurationMs, drawLimit / tickDurationMs) * tickDurationMs;
    *end = *start + (hold <= remaining ? hold : remaining);
}

__device__ bool ApplyModifier(
        const CudaSearchModifierConfiguration &modifier,
        std::uint32_t passIndex,
        std::uint64_t candidateId,
        DeviceMt19937 &random,
        std::uint32_t tickDurationMs,
        std::int64_t mutableFromTimeMs,
        const DeviceControlState &initialControls,
        const CudaSearchInputEvent *globalBaseline,
        std::uint32_t globalBaselineCount,
        CudaSearchInputEvent *events,
        std::uint32_t *eventCount,
        std::uint32_t eventCapacity,
        CudaSearchInputEvent *temporary,
        CudaSearchInputEvent *passBaseline,
        std::uint32_t *eligible,
        const double *smoothWeights,
        bool legacyMutationPipeline,
        bool *normalized) {
    const std::uint32_t passBaselineCount = *eventCount;
    const bool passBaselineCanonical = *normalized;
    const bool insertionRestoresHeldState =
            modifier.kind == CudaSearchModifierKind::InputInsertion &&
            ((modifier.steering.enabled != 0u &&
              modifier.steering.maximumHoldMs > 0) ||
             (modifier.accelerate.enabled != 0u &&
              modifier.accelerate.maximumHoldMs > 0) ||
             (modifier.brake.enabled != 0u &&
              modifier.brake.maximumHoldMs > 0));
    const bool needsPassSnapshot =
            legacyMutationPipeline ||
            insertionRestoresHeldState ||
            (modifier.kind == CudaSearchModifierKind::InputInsertion &&
             (modifier.optionFlags & 2u) != 0u) ||
            modifier.window.minimumTimeMs < mutableFromTimeMs;
    if (needsPassSnapshot) {
        for (std::uint32_t index = 0u;
             index < passBaselineCount; ++index) {
            passBaseline[index] = events[index];
        }
    }
    const CudaSearchInputEvent *normalizationBaseline =
            needsPassSnapshot ? passBaseline : globalBaseline;
    const std::uint32_t normalizationBaselineCount =
            needsPassSnapshot ? passBaselineCount : globalBaselineCount;
    random.Seed(modifier.window.seed, candidateId, passIndex);

    switch (modifier.kind) {
    case CudaSearchModifierKind::RandomSteering: {
        const std::uint32_t begin = *normalized
                ? modifier_ops::LowerBoundTime(
                          events, *eventCount,
                          modifier.window.minimumTimeMs)
                : 0u;
        const std::uint32_t end = *normalized
                ? modifier_ops::UpperBoundTime(
                          events, *eventCount,
                          modifier.window.maximumTimeMs)
                : *eventCount;
        for (std::uint32_t index = begin; index < end; ++index) {
            CudaSearchInputEvent &event = events[index];
            if ((!*normalized &&
                 (event.timeMs < modifier.window.minimumTimeMs ||
                  event.timeMs > modifier.window.maximumTimeMs)) ||
                event.action != 4u || !IsAnalog(event)) {
                continue;
            }
            std::int32_t value =
                    random.UniformS32(-65536, 65536);
            if (value == event.value) {
                value = value == 65536 ? -65536 : 65536;
            }
            event.value = value;
        }
        if (!legacyMutationPipeline &&
            modifier.window.minimumTimeMs >= mutableFromTimeMs &&
            *normalized) {
            break;
        }
        *eventCount = NormalizeEvents(
                events, *eventCount, temporary,
                normalizationBaseline, normalizationBaselineCount,
                mutableFromTimeMs, legacyMutationPipeline,
                eventCapacity);
        if (*eventCount == UINT32_MAX) {
            return false;
        }
        *normalized = true;
        break;
    }
    case CudaSearchModifierKind::ExistingEvent: {
        const std::uint32_t eligibleCount = CollectEligible(
                events, *eventCount, eligible, modifier, *normalized);
        if (eligibleCount == 0u) {
            break;
        }
        ShuffleIndices(eligible, eligibleCount, random);
        const std::uint32_t requested = random.UniformU32(
                modifier.minimumCount, modifier.maximumCount);
        const std::uint32_t count =
                requested < eligibleCount ? requested : eligibleCount;
        const std::int64_t maximumShiftTicks =
                modifier.timeParameterMs /
                static_cast<std::int64_t>(tickDurationMs);
        for (std::uint32_t index = 0u; index < count; ++index) {
            CudaSearchInputEvent &event = events[eligible[index]];
            const std::int64_t shiftTicks = random.UniformS64(
                    -maximumShiftTicks, maximumShiftTicks);
            std::int64_t time =
                    static_cast<std::int64_t>(event.timeMs) +
                    shiftTicks * tickDurationMs;
            if (time < modifier.window.minimumTimeMs) {
                time = modifier.window.minimumTimeMs;
            }
            if (time > modifier.window.maximumTimeMs) {
                time = modifier.window.maximumTimeMs;
            }
            event.timeMs = static_cast<std::int32_t>(time);
            if (IsSteerAction(event.action)) {
                if ((modifier.optionFlags & 1u) != 0u) {
                    event.value = random.UniformS32(
                            modifier.secondaryAnalogMinimum,
                            modifier.secondaryAnalogMaximum);
                } else {
                    const std::int32_t delta = random.UniformS32(
                            modifier.analogMinimum,
                            modifier.analogMaximum);
                    event.value = SaturateAnalog(
                            static_cast<std::int64_t>(event.value) +
                            delta);
                }
            } else if (IsSwitch(event)) {
                event.value = event.value != 0 ? 0 : 1;
            }
        }
        if (!legacyMutationPipeline &&
            modifier.timeParameterMs == 0 &&
            modifier.window.minimumTimeMs >= mutableFromTimeMs &&
            *normalized) {
            break;
        }
        *eventCount = NormalizeEvents(
                events, *eventCount, temporary,
                normalizationBaseline, normalizationBaselineCount,
                mutableFromTimeMs, legacyMutationPipeline,
                eventCapacity);
        if (*eventCount == UINT32_MAX) {
            return false;
        }
        *normalized = true;
        break;
    }
    case CudaSearchModifierKind::SmoothSteering:
        for (std::uint32_t deformation = 0u;
             deformation < modifier.minimumCount; ++deformation) {
            const std::uint32_t deformationBaselineCount =
                    *eventCount;
            const bool deformationBaselineCanonical =
                    *normalized;
            const std::int64_t minimumTick =
                    modifier.window.minimumTimeMs / tickDurationMs;
            const std::int64_t maximumTick =
                    modifier.window.maximumTimeMs / tickDurationMs;
            const std::int64_t center =
                    random.UniformS64(minimumTick, maximumTick) *
                    tickDurationMs;
            const std::int32_t amplitude = random.UniformS32(
                    modifier.analogMinimum, modifier.analogMaximum);
            std::int64_t start =
                    center - modifier.timeParameterMs;
            if (start < modifier.window.minimumTimeMs) {
                start = modifier.window.minimumTimeMs;
            }
            std::int64_t end = center + modifier.timeParameterMs;
            if (end > modifier.window.maximumTimeMs) {
                end = modifier.window.maximumTimeMs;
            }
            start = start <= 0
                    ? 0
                    : (start / tickDurationMs) * tickDurationMs;
            for (std::int64_t time = start;
                 time <= end; time += tickDurationMs) {
                const std::uint64_t distance =
                        static_cast<std::uint64_t>(
                                time > center ? time - center
                                              : center - time);
                const std::uint32_t weightIndex =
                        modifier.weightOffset +
                        static_cast<std::uint32_t>(
                                distance / tickDurationMs);
                const std::int64_t delta = static_cast<std::int64_t>(
                        llround(static_cast<double>(amplitude) *
                                smoothWeights[weightIndex]));
                const std::int32_t steeringState =
                        deformationBaselineCanonical
                        ? modifier_ops::
                                  ChannelStateAtWithAppendedRun(
                                          events,
                                          deformationBaselineCount,
                                          *eventCount,
                                          4u, 2u, time,
                                          initialControls.steerValue)
                        : SteeringStateAt(
                                  events, *eventCount, time,
                                  initialControls.steerValue);
                const std::int32_t value = SaturateAnalog(
                        static_cast<std::int64_t>(steeringState) +
                        delta);
                if (!PushEvent(
                            events, eventCount, eventCapacity,
                            AnalogEvent(time, 4u, value))) {
                    return false;
                }
            }
            *eventCount = NormalizeEvents(
                    events, *eventCount, temporary,
                    normalizationBaseline, normalizationBaselineCount,
                    mutableFromTimeMs, legacyMutationPipeline,
                    eventCapacity);
            if (*eventCount == UINT32_MAX) {
                return false;
            }
            *normalized = true;
        }
        break;
    case CudaSearchModifierKind::InputInsertion: {
        const auto randomTime = [&]() {
            return random.UniformS64(
                           modifier.window.minimumTimeMs /
                                   tickDurationMs,
                           modifier.window.maximumTimeMs /
                                   tickDurationMs) *
                    tickDurationMs;
        };
        const auto randomHold = [&](std::int64_t maximum) {
            return maximum <= 0
                    ? INT64_C(0)
                    : random.UniformS64(
                                      0, maximum / tickDurationMs) *
                              tickDurationMs;
        };
        if (modifier.steering.enabled != 0u &&
            modifier.timeParameterMs <=
                    modifier.window.maximumTimeMs - modifier.window.minimumTimeMs) {
            const std::uint32_t count = random.UniformU32(
                    modifier.steering.minimumCount,
                    modifier.steering.maximumCount);
            for (std::uint32_t index = 0u; index < count; ++index) {
                std::int64_t start;
                std::int64_t end;
                DrawSteeringInsertionHold(modifier, tickDurationMs, random, &start, &end);
                const std::int32_t previous =
                        modifier_ops::RemoveActionRangeAndReadState(
                                events, eventCount, 4u, 2u,
                                start, end,
                                initialControls.steerValue);
                const std::int32_t value =
                        (modifier.optionFlags & 1u) != 0u
                        ? SaturateAnalog(
                                  static_cast<std::int64_t>(previous) +
                                  random.UniformS32(
                                          modifier.secondaryAnalogMinimum,
                                          modifier.secondaryAnalogMaximum))
                        : random.UniformS32(
                                  modifier.analogMinimum,
                                  modifier.analogMaximum);
                if (!PushEvent(
                            events, eventCount, eventCapacity,
                            AnalogEvent(start, 4u, value))) {
                    return false;
                }
                if (end > start &&
                    !PushEvent(
                            events, eventCount, eventCapacity,
                            AnalogEvent(
                                    end, 4u,
                                    SteeringStateAt(
                                            passBaseline,
                                            passBaselineCount,
                                            end,
                                            initialControls.steerValue,
                                            passBaselineCanonical)))) {
                    return false;
                }
            }
        }
        const auto insertSwitch =
                [&](const CudaSearchChannel &channel,
                    std::uint32_t action) {
                    if (channel.enabled == 0u) {
                        return true;
                    }
                    const std::uint32_t count = random.UniformU32(
                            channel.minimumCount,
                            channel.maximumCount);
                    for (std::uint32_t index = 0u;
                         index < count; ++index) {
                        const std::int64_t start = randomTime();
                        std::int64_t end =
                                start + randomHold(
                                                channel.maximumHoldMs);
                        if (end > modifier.window.maximumTimeMs) {
                            end = modifier.window.maximumTimeMs;
                        }
                        const bool previous =
                                modifier_ops::
                                        RemoveActionRangeAndReadState(
                                                events, eventCount,
                                                action, 1u,
                                                start, end,
                                                action == 1u
                                                        ? initialControls.
                                                                  accelerate
                                                        : initialControls.
                                                                  brake) != 0;
                        if (!PushEvent(
                                    events, eventCount,
                                    eventCapacity,
                                    SwitchEvent(
                                            start, action, !previous))) {
                            return false;
                        }
                        if (end > start &&
                            !PushEvent(
                                    events, eventCount,
                                    eventCapacity,
                                    SwitchEvent(
                                            end, action,
                                            SwitchStateAt(
                                                    passBaseline,
                                                    passBaselineCount,
                                                    action, end,
                                                    action == 1u
                                                            ? initialControls.
                                                                      accelerate
                                                            : initialControls.
                                                                      brake,
                                                    passBaselineCanonical)))) {
                            return false;
                        }
                    }
                    return true;
                };
        if (!insertSwitch(modifier.accelerate, 1u) ||
            !insertSwitch(modifier.brake, 3u)) {
            return false;
        }
        *eventCount = NormalizeEvents(
                events, *eventCount, temporary,
                normalizationBaseline, normalizationBaselineCount,
                mutableFromTimeMs, legacyMutationPipeline,
                eventCapacity);
        if (*eventCount == UINT32_MAX) {
            return false;
        }
        if ((modifier.optionFlags & 2u) != 0u && passBaselineCanonical) {
            std::int32_t held = initialControls.steerValue;
            std::uint32_t source = 0u;
            std::uint32_t retained = 0u;
            for (std::uint32_t index = 0u; index < *eventCount; ++index) {
                const CudaSearchInputEvent event = events[index];
                while (source < passBaselineCount && passBaseline[source].timeMs < event.timeMs) ++source;
                bool originalEvent = false;
                for (std::uint32_t match = source; match < passBaselineCount &&
                     passBaseline[match].timeMs == event.timeMs; ++match) {
                    originalEvent = originalEvent || SameEvent(passBaseline[match], event);
                }
                if (event.action == 4u && IsAnalog(event)) {
                    if (!originalEvent && event.value == held) continue;
                    held = event.value;
                }
                events[retained++] = event;
            }
            *eventCount = retained;
        }
        *normalized = true;
        break;
    }
    case CudaSearchModifierKind::InputDeletion: {
        const auto deleteChannel =
                [&](const CudaSearchChannel &channel,
                    std::uint32_t kind) {
                    if (channel.enabled == 0u) {
                        return;
                    }
                    const std::uint32_t requested =
                            random.UniformU32(
                                    0u, channel.maximumCount);
                    if (requested == 0u) {
                        return;
                    }
                    const std::uint32_t initialEligibleCount =
                            modifier_ops::CollectDeletionEligible(
                                    events, *eventCount, eligible,
                                    modifier.window.minimumTimeMs,
                                    modifier.window.maximumTimeMs,
                                    kind, *normalized);
                    std::uint32_t eligibleCount =
                            initialEligibleCount;
                    for (std::uint32_t removal = 0u;
                         removal < requested; ++removal) {
                        if (eligibleCount == 0u) {
                            break;
                        }
                        modifier_ops::SelectDeletionRank(
                                eligible, &eligibleCount,
                                random.UniformU32(
                                        0u, eligibleCount - 1u));
                    }
                    if (eligibleCount != initialEligibleCount) {
                        modifier_ops::CompactSelectedDeletionTail(
                                events, eventCount, eligible,
                                eligibleCount, initialEligibleCount);
                    }
                };
        deleteChannel(modifier.steering, 0u);
        deleteChannel(modifier.accelerate, 1u);
        deleteChannel(modifier.brake, 2u);
        if (!legacyMutationPipeline &&
            modifier.window.minimumTimeMs >= mutableFromTimeMs &&
            *normalized) {
            break;
        }
        *eventCount = NormalizeEvents(
                events, *eventCount, temporary,
                normalizationBaseline, normalizationBaselineCount,
                mutableFromTimeMs, legacyMutationPipeline,
                eventCapacity);
        if (*eventCount == UINT32_MAX) {
            return false;
        }
        *normalized = true;
        break;
    }
    }
    return true;
}

__device__ bool SparseExistingEventEligible(
        const CudaSearchInputEvent &event,
        const CudaSearchModifierConfiguration &modifier) {
    return event.timeMs >= modifier.window.minimumTimeMs &&
            event.timeMs <= modifier.window.maximumTimeMs &&
            ((event.action == 4u && event.valueKind == 2u) ||
             ((modifier.optionFlags & 2u) != 0u &&
              (event.action == 1u || event.action == 2u)) ||
             ((modifier.optionFlags & 4u) != 0u &&
              event.action == 3u));
}

__device__ bool SparseDeletionEligible(
        const CudaSearchInputEvent &event,
        const CudaSearchModifierConfiguration &modifier,
        std::uint32_t group) {
    return event.timeMs >= modifier.window.minimumTimeMs &&
            event.timeMs <= modifier.window.maximumTimeMs &&
            modifier_ops::ActionInGroup(event.action, group);
}

template<typename Predicate>
__device__ std::uint32_t CollectSparseEligible(
        const sparse_events::Candidate &candidate,
        std::uint32_t *eligible,
        const std::uint32_t *sharedEligible,
        std::uint32_t sharedEligibleCount,
        bool identityReferences,
        Predicate predicate) {
    std::uint32_t result = 0u;
    if (identityReferences && sharedEligible != nullptr) {
        for (std::uint32_t index = 0u;
             index < sharedEligibleCount; ++index) {
            const std::uint32_t ordinal = sharedEligible[index];
            if (ordinal < candidate.Count() &&
                predicate(candidate.EventAt(ordinal))) {
                eligible[result++] = ordinal;
            }
        }
        return result;
    }
    for (std::uint32_t ordinal = 0u;
         ordinal < candidate.Count(); ++ordinal) {
        if (predicate(candidate.EventAt(ordinal))) {
            eligible[result++] = ordinal;
        }
    }
    return result;
}

__device__ void EraseSparseSelectedTail(
        sparse_events::Candidate *candidate,
        std::uint32_t *eligible,
        std::uint32_t remaining,
        std::uint32_t initialEligibleCount) {
    for (std::uint32_t index = remaining + 1u;
         index < initialEligibleCount; ++index) {
        const std::uint32_t value = eligible[index];
        std::uint32_t insertion = index;
        while (insertion > remaining &&
               eligible[insertion - 1u] > value) {
            eligible[insertion] = eligible[insertion - 1u];
            --insertion;
        }
        eligible[insertion] = value;
    }
    candidate->EraseSortedOrdinals(
            eligible + remaining,
            initialEligibleCount - remaining);
}

__device__ std::uint32_t SparseEffectiveChangeCount(
        const CudaSearchInputEvent *baseline,
        std::uint32_t baselineCount,
        const sparse_events::Candidate &candidate,
        FirstChange *firstChange) {
    const std::uint32_t eventCount = candidate.Count();
    const std::uint32_t common =
            baselineCount < eventCount ? baselineCount : eventCount;
    std::uint32_t result = baselineCount > eventCount
            ? baselineCount - eventCount
            : eventCount - baselineCount;
    for (std::uint32_t index = 0u; index < common; ++index) {
        if (candidate.IsBaselineAt(index)) {
            continue;
        }
        const CudaSearchInputEvent event = candidate.EventAt(index);
        if (!SameEvent(baseline[index], event)) {
            firstChange->At(baseline[index].timeMs, event.timeMs);
            ++result;
        }
    }
    if (baselineCount != eventCount) {
        firstChange->At(baselineCount > eventCount
                ? baseline[common].timeMs
                : candidate.EventAt(common).timeMs);
    }
    return result;
}

__device__ bool ApplySparseModifier(
        const CudaSearchModifierConfiguration &modifier,
        std::uint32_t passIndex,
        std::uint64_t candidateId,
        DeviceMt19937 &random,
        std::uint32_t tickDurationMs,
        const DeviceControlState &initialControls,
        sparse_events::Candidate *candidate,
        std::uint32_t *eligible,
        const std::uint32_t *sharedEligible,
        std::uint32_t sharedEligibleCount,
        bool identityReferences,
        const double *smoothWeights) {
    random.Seed(modifier.window.seed, candidateId, passIndex);

    switch (modifier.kind) {
    case CudaSearchModifierKind::RandomSteering:
        for (std::uint32_t index = 0u;
             index < candidate->Count(); ++index) {
            CudaSearchInputEvent event = candidate->EventAt(index);
            if (event.timeMs < modifier.window.minimumTimeMs ||
                event.timeMs > modifier.window.maximumTimeMs ||
                event.action != 4u || !IsAnalog(event)) {
                continue;
            }
            std::int32_t value =
                    random.UniformS32(-65536, 65536);
            if (value == event.value) {
                value = value == 65536 ? -65536 : 65536;
            }
            event.value = value;
            if (!candidate->SetAt(index, event)) {
                return false;
            }
        }
        break;
    case CudaSearchModifierKind::ExistingEvent: {
        const std::uint32_t eligibleCount = CollectSparseEligible(
                *candidate, eligible, sharedEligible,
                sharedEligibleCount, identityReferences,
                [&](const CudaSearchInputEvent &event) {
                    return SparseExistingEventEligible(event, modifier);
                });
        if (eligibleCount == 0u) {
            break;
        }
        std::uint32_t places[FirstShuffled];
        const bool few = modifier.maximumCount <= FirstShuffled;
        if (few) {
            ShuffleFirstPlaces(places, eligibleCount, random);
        } else {
            ShuffleIndices(eligible, eligibleCount, random);
        }
        const std::uint32_t requested = random.UniformU32(
                modifier.minimumCount, modifier.maximumCount);
        const std::uint32_t count =
                requested < eligibleCount ? requested : eligibleCount;
        const std::int64_t maximumShiftTicks =
                modifier.timeParameterMs /
                static_cast<std::int64_t>(tickDurationMs);
        for (std::uint32_t index = 0u; index < count; ++index) {
            const std::uint32_t ordinal =
                    eligible[few ? places[index] : index];
            CudaSearchInputEvent event = candidate->EventAt(ordinal);
            const std::int64_t shiftTicks = random.UniformS64(
                    -maximumShiftTicks, maximumShiftTicks);
            std::int64_t time =
                    static_cast<std::int64_t>(event.timeMs) +
                    shiftTicks * tickDurationMs;
            if (time < modifier.window.minimumTimeMs) {
                time = modifier.window.minimumTimeMs;
            }
            if (time > modifier.window.maximumTimeMs) {
                time = modifier.window.maximumTimeMs;
            }
            event.timeMs = static_cast<std::int32_t>(time);
            if (IsSteerAction(event.action)) {
                if ((modifier.optionFlags & 1u) != 0u) {
                    event.value = random.UniformS32(
                            modifier.secondaryAnalogMinimum,
                            modifier.secondaryAnalogMaximum);
                } else {
                    const std::int32_t delta = random.UniformS32(
                            modifier.analogMinimum,
                            modifier.analogMaximum);
                    event.value = SaturateAnalog(
                            static_cast<std::int64_t>(event.value) +
                            delta);
                }
            } else if (IsSwitch(event)) {
                event.value = event.value != 0 ? 0 : 1;
            }
            if (!candidate->SetAt(ordinal, event)) {
                return false;
            }
        }
        candidate->Canonicalize();
        break;
    }
    case CudaSearchModifierKind::SmoothSteering:
        for (std::uint32_t deformation = 0u;
             deformation < modifier.minimumCount; ++deformation) {
            const std::int64_t minimumTick =
                    modifier.window.minimumTimeMs / tickDurationMs;
            const std::int64_t maximumTick =
                    modifier.window.maximumTimeMs / tickDurationMs;
            const std::int64_t center =
                    random.UniformS64(minimumTick, maximumTick) *
                    tickDurationMs;
            const std::int32_t amplitude = random.UniformS32(
                    modifier.analogMinimum, modifier.analogMaximum);
            std::int64_t start =
                    center - modifier.timeParameterMs;
            if (start < modifier.window.minimumTimeMs) {
                start = modifier.window.minimumTimeMs;
            }
            std::int64_t end = center + modifier.timeParameterMs;
            if (end > modifier.window.maximumTimeMs) {
                end = modifier.window.maximumTimeMs;
            }
            start = start <= 0
                    ? 0
                    : (start / tickDurationMs) * tickDurationMs;
            if (!candidate->ApplySmoothSteeringRun(
                        start, end, tickDurationMs, center, amplitude,
                        smoothWeights, modifier.weightOffset,
                        initialControls.steerValue)) {
                return false;
            }
        }
        break;
    case CudaSearchModifierKind::InputInsertion: {
        static_cast<void>(candidate->BeginInsertionBatch(
                (modifier.steering.enabled != 0u
                         ? modifier.steering.maximumCount : 0u) +
                (modifier.accelerate.enabled != 0u
                         ? modifier.accelerate.maximumCount : 0u) +
                (modifier.brake.enabled != 0u
                         ? modifier.brake.maximumCount : 0u)));
        auto *operationTimes =
                reinterpret_cast<std::int32_t *>(eligible);
        std::uint32_t operationCount = 0u;
        const auto randomTime = [&]() {
            return random.UniformS64(
                           modifier.window.minimumTimeMs /
                                   tickDurationMs,
                           modifier.window.maximumTimeMs /
                                   tickDurationMs) *
                    tickDurationMs;
        };
        const auto randomHold = [&](std::int64_t maximum) {
            return maximum <= 0
                    ? INT64_C(0)
                    : random.UniformS64(
                                      0, maximum / tickDurationMs) *
                              tickDurationMs;
        };
        std::uint32_t steeringOperationCount = 0u;
        if (modifier.steering.enabled != 0u &&
            modifier.timeParameterMs <=
                    modifier.window.maximumTimeMs - modifier.window.minimumTimeMs) {
            steeringOperationCount = random.UniformU32(
                    modifier.steering.minimumCount,
                    modifier.steering.maximumCount);
            for (std::uint32_t index = 0u;
                 index < steeringOperationCount; ++index) {
                std::int64_t start;
                std::int64_t end;
                DrawSteeringInsertionHold(modifier, tickDurationMs, random, &start, &end);
                const std::int32_t previous =
                        candidate->InsertionBatchChannelStateAt(
                                operationTimes,
                                0u, index, 4u, 2u, start,
                                initialControls.steerValue);
                const std::int32_t value =
                        (modifier.optionFlags & 1u) != 0u
                        ? SaturateAnalog(
                                  static_cast<std::int64_t>(previous) +
                                  random.UniformS32(
                                          modifier.secondaryAnalogMinimum,
                                          modifier.secondaryAnalogMaximum))
                        : random.UniformS32(
                                  modifier.analogMinimum,
                                  modifier.analogMaximum);
                const CudaSearchInputEvent startEvent =
                        AnalogEvent(start, 4u, value);
                const CudaSearchInputEvent endEvent =
                        AnalogEvent(
                                end, 4u,
                                candidate->ChannelStateAt(
                                        4u, 2u, end,
                                        initialControls.steerValue));
                if (!candidate->AppendInsertionBatchOperation(
                            operationTimes, operationCount++,
                            startEvent, endEvent, end > start)) {
                    return false;
                }
            }
        }
        std::uint32_t accelerateOperationCount = 0u;
        std::uint32_t brakeOperationCount = 0u;
        const auto insertSwitch =
                [&](const CudaSearchChannel &channel,
                    std::uint32_t action,
                    std::uint32_t firstOperation,
                    std::uint32_t *channelOperationCount) {
                    if (channel.enabled == 0u) {
                        return true;
                    }
                    *channelOperationCount = random.UniformU32(
                            channel.minimumCount,
                            channel.maximumCount);
                    for (std::uint32_t index = 0u;
                         index < *channelOperationCount; ++index) {
                        const std::int64_t start = randomTime();
                        std::int64_t end =
                                start + randomHold(
                                                channel.maximumHoldMs);
                        if (end > modifier.window.maximumTimeMs) {
                            end = modifier.window.maximumTimeMs;
                        }
                        const std::int32_t initialState =
                                action == 1u
                                ? initialControls.accelerate
                                : initialControls.brake;
                        const bool previous =
                                candidate->InsertionBatchChannelStateAt(
                                        operationTimes,
                                        firstOperation, index,
                                        action, 1u, start,
                                        initialState) != 0;
                        const CudaSearchInputEvent startEvent =
                                SwitchEvent(start, action, !previous);
                        const CudaSearchInputEvent endEvent =
                                SwitchEvent(
                                        end, action,
                                        candidate->ChannelStateAt(
                                                action, 1u, end,
                                                initialState) != 0);
                        if (!candidate->AppendInsertionBatchOperation(
                                    operationTimes, operationCount++,
                                    startEvent, endEvent,
                                    end > start)) {
                            return false;
                        }
                    }
                    return true;
                };
        if (!insertSwitch(
                    modifier.accelerate, 1u,
                    steeringOperationCount,
                    &accelerateOperationCount) ||
            !insertSwitch(
                    modifier.brake, 3u,
                    steeringOperationCount +
                            accelerateOperationCount,
                    &brakeOperationCount) ||
            !candidate->FinishInsertionBatch(
                    operationTimes,
                    steeringOperationCount,
                    accelerateOperationCount,
                    brakeOperationCount,
                    (modifier.optionFlags & 2u) != 0u,
                    initialControls.steerValue)) {
            return false;
        }
        break;
    }
    case CudaSearchModifierKind::InputDeletion: {
        bool sharedIdentityReferences = identityReferences;
        const auto deleteChannel =
                [&](const CudaSearchChannel &channel,
                    std::uint32_t group) {
                    if (channel.enabled == 0u) {
                        return;
                    }
                    const std::uint32_t requested =
                            random.UniformU32(0u, channel.maximumCount);
                    if (requested == 0u) {
                        return;
                    }
                    const std::uint32_t initialEligibleCount =
                            CollectSparseEligible(
                                    *candidate, eligible,
                                    sharedEligible, sharedEligibleCount,
                                    sharedIdentityReferences,
                                    [&](const CudaSearchInputEvent &event) {
                                        return SparseDeletionEligible(
                                                event, modifier, group);
                                    });
                    if (requested <= FirstShuffled) {
                        // (the ranks in the whole list, in order, and none
                        // of the list moves)
                        std::uint32_t removed[FirstShuffled];
                        std::uint32_t count = 0u;
                        while (count < requested &&
                               count < initialEligibleCount) {
                            std::uint32_t rank = random.UniformU32(
                                    0u, initialEligibleCount - count - 1u);
                            std::uint32_t place = 0u;
                            while (place < count && rank >= removed[place]) {
                                ++rank;
                                ++place;
                            }
                            for (std::uint32_t later = count; later > place;
                                 --later) {
                                removed[later] = removed[later - 1u];
                            }
                            removed[place] = rank;
                            ++count;
                        }
                        // (never before one that is still to be read)
                        for (std::uint32_t place = 0u; place < count;
                             ++place) {
                            eligible[place] = eligible[removed[place]];
                        }
                        if (count != 0u) {
                            candidate->EraseSortedOrdinals(eligible, count);
                            sharedIdentityReferences = false;
                        }
                        return;
                    }
                    std::uint32_t eligibleCount =
                            initialEligibleCount;
                    for (std::uint32_t removal = 0u;
                         removal < requested; ++removal) {
                        if (eligibleCount == 0u) {
                            break;
                        }
                        modifier_ops::SelectDeletionRank(
                                eligible, &eligibleCount,
                                random.UniformU32(
                                        0u, eligibleCount - 1u));
                    }
                    if (eligibleCount != initialEligibleCount) {
                        EraseSparseSelectedTail(
                                candidate, eligible, eligibleCount,
                                initialEligibleCount);
                        sharedIdentityReferences = false;
                    }
                };
        deleteChannel(modifier.steering, 0u);
        deleteChannel(modifier.accelerate, 1u);
        deleteChannel(modifier.brake, 2u);
        break;
    }
    }
    return true;
}

__device__ void ApplyControlPrefix(CudaCandidatePhysicsState &state,
                                   const CudaControlTick &tick) {
    state.world.schemePeriodMs = tick.periodMs;
    state.world.tickTimeMs = tick.timeMs;
}

__device__ bool ValidPackedInputs(
        const void *sceneData,
        const void *configurationData) {
    if (sceneData == nullptr || configurationData == nullptr) {
        return false;
    }
    const auto *scene =
            static_cast<const CudaPackedSceneHeader *>(sceneData);
    const auto *configuration =
            static_cast<const CudaPackedStaticConfigurationHeader *>(
                    configurationData);
    return scene->magic == CudaPackedSceneHeader::Magic &&
            scene->schemaVersion == CudaPackedSceneHeader::SchemaVersion &&
            configuration->magic ==
                    CudaPackedStaticConfigurationHeader::Magic &&
            configuration->schemaVersion ==
                    CudaPackedStaticConfigurationHeader::SchemaVersion;
}

__device__ bool ContainsVolume(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const GmVec3 &position) {
    return static_cast<double>(position.x) >= evaluator.values[0] &&
            static_cast<double>(position.y) >= evaluator.values[1] &&
            static_cast<double>(position.z) >= evaluator.values[2] &&
            static_cast<double>(position.x) <= evaluator.values[3] &&
            static_cast<double>(position.y) <= evaluator.values[4] &&
            static_cast<double>(position.z) <= evaluator.values[5];
}

__device__ bool SegmentEntry(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const GmVec3 &from,
        const GmVec3 &to,
        double *fraction) {
    const double fromValues[3]{from.x, from.y, from.z};
    const double toValues[3]{to.x, to.y, to.z};
    for (std::uint32_t axis = 0u; axis < 3u; ++axis) {
        const double sweptMinimum =
                fromValues[axis] < toValues[axis]
                ? fromValues[axis] : toValues[axis];
        const double sweptMaximum =
                fromValues[axis] > toValues[axis]
                ? fromValues[axis] : toValues[axis];
        if (sweptMaximum < evaluator.values[axis] ||
            sweptMinimum > evaluator.values[axis + 3u]) {
            return false;
        }
    }

    double enter = 0.0;
    double leave = 1.0;
    for (std::uint32_t axis = 0u; axis < 3u; ++axis) {
        const double delta = toValues[axis] - fromValues[axis];
        if (fabs(delta) <= 1e-12) {
            if (fromValues[axis] < evaluator.values[axis] ||
                fromValues[axis] > evaluator.values[axis + 3u]) {
                return false;
            }
            continue;
        }
        double low =
                (evaluator.values[axis] - fromValues[axis]) / delta;
        double high =
                (evaluator.values[axis + 3u] - fromValues[axis]) / delta;
        if (low > high) {
            const double swap = low;
            low = high;
            high = swap;
        }
        enter = enter > low ? enter : low;
        leave = leave < high ? leave : high;
        if (enter > leave) {
            return false;
        }
    }
    if (enter < 0.0 || enter > 1.0) {
        return false;
    }
    *fraction = enter;
    return true;
}

// (The default values are needed: without them nvcc's code for {x} left
// "vector" as it was in the memory, and a number was taken for a vector.)
struct DeviceConditionValue {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    bool vector = false;
};

// An expression's stack: bytes, or the default values would be written into
// all of it before each evaluation. Only what was pushed is read.
struct DeviceConditionStack {
    static constexpr std::uint32_t Places = 32u;
    alignas(DeviceConditionValue) unsigned char bytes[Places * sizeof(DeviceConditionValue)];
    __device__ __forceinline__ DeviceConditionValue &operator[](std::uint32_t place) {
        return reinterpret_cast<DeviceConditionValue *>(bytes)[place];
    }
};

__device__ double ConditionLength(const GmVec3 &value) {
    return sqrt(static_cast<double>(value.x) * value.x +
                static_cast<double>(value.y) * value.y +
                static_cast<double>(value.z) * value.z);
}

__device__ GmVec3 ConditionLocalSpeed(
        const CHmsDyna::CHmsStateDyna &body) {
    const auto dot = [](const GmVec3 &a, const GmVec3 &b) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    };
    return {
            dot(body.linearSpeed, body.rotation.basisX),
            dot(body.linearSpeed, body.rotation.basisY),
            dot(body.linearSpeed, body.rotation.basisZ)};
}

__device__ DeviceConditionValue ConditionAngles(
        const GmQuat &q) {
    const double sinPitch = 2.0 *
            (static_cast<double>(q.w) * q.x -
             static_cast<double>(q.y) * q.z);
    const double sinYaw = 2.0 *
            (static_cast<double>(q.w) * q.y +
             static_cast<double>(q.x) * q.z);
    const double cosYaw = 1.0 - 2.0 *
            (static_cast<double>(q.x) * q.x +
             static_cast<double>(q.y) * q.y);
    const double sinRoll = 2.0 *
            (static_cast<double>(q.w) * q.z +
             static_cast<double>(q.x) * q.y);
    const double cosRoll = 1.0 - 2.0 *
            (static_cast<double>(q.x) * q.x +
             static_cast<double>(q.z) * q.z);
    const double pitch = fabs(sinPitch) >= 1.0
            ? copysign(1.57079632679489661923, sinPitch)
            : forevervalidator::experimental::SearchAsin(sinPitch);
    DeviceConditionValue angles{
            forevervalidator::experimental::SearchAtan2(sinYaw, cosYaw), pitch,
            forevervalidator::experimental::SearchAtan2(sinRoll, cosRoll), true};
    // A turn has two sets of angles. The one whose roll is within 90 degrees
    // is read: past vertical the pitch goes on to 180, and the yaw and the
    // roll stay as they were. (The products are exact, so that every engine
    // takes the same set.) CPU: ForeverTAS, CarAnglesFromRotation.
    if (cosRoll < 0.0) {
        constexpr double halfTurn = 3.14159265358979323846;
        angles.x -= copysign(halfTurn, angles.x);
        angles.y = copysign(halfTurn, sinPitch) - angles.y;
        angles.z -= copysign(halfTurn, angles.z);
    }
    return angles;
}

// A length of the car's shapes on a car `scale` times as large
// (CudaRaceClipState::carScale), as the physics multiplies it.
__device__ inline double ForCarScale(double length, float scale) {
    return static_cast<double>(static_cast<float>(length) * scale);
}

// At least as large as the car is along any axis. A script can turn a size
// negative, which mirrors the car.
__device__ inline float FarthestScale(const GmVec3 &scale) {
    return fmaxf(fmaxf(fabsf(scale.x), fabsf(scale.y)), fabsf(scale.z));
}

// What the radii of a shape are multiplied by: a round one stays round.
__device__ inline GmVec3 RadiiScale(const GmVec3 &scale, bool round) {
    if (!round) return {fabsf(scale.x), fabsf(scale.y), fabsf(scale.z)};
    const float largest = fabsf(fmaxf(fmaxf(scale.x, scale.y), scale.z));
    return {largest, largest, largest};
}

__device__ DeviceConditionValue ConditionSource(
        CudaSearchConditionValue source,
        const CudaCandidatePhysicsState &state,
        std::uint64_t iterationCount,
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds,
        double currentTimeSeconds,
        double raceTimeMs) {
    const CHmsDyna::CHmsStateDyna &current = state.body.current;
    const CHmsDyna::CHmsStateDyna &previous = state.body.temporary;
    // From the body, as the previous tick's: the vehicle's frame history
    // held 0 (car.localvel read 0 everywhere).
    const auto vector = [](const GmVec3 &value) {
        return DeviceConditionValue{value.x, value.y, value.z, true};
    };
    switch (source) {
    case CudaSearchConditionValue::Position: return vector(current.position);
    case CudaSearchConditionValue::PreviousPosition: return vector(previous.position);
    case CudaSearchConditionValue::Velocity: return vector(current.linearSpeed);
    case CudaSearchConditionValue::PreviousVelocity: return vector(previous.linearSpeed);
    case CudaSearchConditionValue::LocalVelocity: return vector(ConditionLocalSpeed(current));
    case CudaSearchConditionValue::PreviousLocalVelocity: return vector(ConditionLocalSpeed(previous));
    case CudaSearchConditionValue::AngularVelocity: return vector(current.angularSpeed);
    case CudaSearchConditionValue::PreviousAngularVelocity: return vector(previous.angularSpeed);
    case CudaSearchConditionValue::BodyAngularVelocity:
    case CudaSearchConditionValue::PreviousBodyAngularVelocity: {
        const auto &body = source == CudaSearchConditionValue::BodyAngularVelocity ? current : previous;
        const auto bodyRate = experimental::ProjectBodyAngularVelocity(body.rotation, body.angularSpeed);
        return {bodyRate.pitch, bodyRate.yaw, bodyRate.roll, true};
    }
    case CudaSearchConditionValue::Yaw: return {ConditionAngles(current.rotationQuat).x};
    case CudaSearchConditionValue::Pitch: return {ConditionAngles(current.rotationQuat).y};
    case CudaSearchConditionValue::Roll: return {ConditionAngles(current.rotationQuat).z};
    case CudaSearchConditionValue::PreviousYaw: return {ConditionAngles(previous.rotationQuat).x};
    case CudaSearchConditionValue::PreviousPitch: return {ConditionAngles(previous.rotationQuat).y};
    case CudaSearchConditionValue::PreviousRoll: return {ConditionAngles(previous.rotationQuat).z};
    case CudaSearchConditionValue::Speed: return {ConditionLength(current.linearSpeed)};
    case CudaSearchConditionValue::PreviousSpeed: return {ConditionLength(previous.linearSpeed)};
    case CudaSearchConditionValue::LocalSpeed: return {ConditionLength(ConditionLocalSpeed(current))};
    case CudaSearchConditionValue::PreviousLocalSpeed: return {ConditionLength(ConditionLocalSpeed(previous))};
    case CudaSearchConditionValue::FreeWheeling: return {state.vehicle.controls.forcedLowSpeedFriction ? 1.0 : 0.0};
    case CudaSearchConditionValue::LateralContact: return {state.vehicle.contacts.lateralSlowDownContactActive ? 1.0 : 0.0};
    case CudaSearchConditionValue::Sliding: {
        bool sliding = false;
        for (std::uint32_t i = 0u; i < cuda::facts::WheelCount(state.vehicle); ++i) {
            sliding = sliding || (state.vehicle.wheels.values[i].realTime.contactPresent &&
                                  state.vehicle.wheels.values[i].realTime.slipping);
        }
        return {sliding ? 1.0 : 0.0};
    }
    case CudaSearchConditionValue::Gear:
        return {state.vehicle.engine.useLowSpeedGateB ? -1.0 :
                static_cast<double>(state.vehicle.engine.gearIndex)};
    case CudaSearchConditionValue::Rpm: return {state.vehicle.engine.engineInputMemory};
    case CudaSearchConditionValue::TurningRate: return {state.vehicle.radiusSteering.steerAngle};
    case CudaSearchConditionValue::TurboType: return {static_cast<double>(state.vehicle.turbo.type)};
    case CudaSearchConditionValue::TurboBoostFactor:
        return {state.vehicle.turbo.type == CSceneVehicleCar::ETurboType_Roulette
                ? static_cast<double>(state.vehicle.turbo.type2Phase) + 1.0
                : state.vehicle.turbo.impulseScale};
    case CudaSearchConditionValue::Iterations: return {static_cast<double>(iterationCount)};
    case CudaSearchConditionValue::LastImprovementTime: return {lastImprovementTimeSeconds};
    case CudaSearchConditionValue::LastRestartTime: return {lastRestartTimeSeconds};
    case CudaSearchConditionValue::CurrentTime: return {currentTimeSeconds};
    case CudaSearchConditionValue::CompletedLaps:
        return {static_cast<double>(state.race.progress.completedLapCount)};
    case CudaSearchConditionValue::CheckpointCount:
        // with every pass of the lap line and the finish
        return {static_cast<double>(state.race.progress.checkpointCount) +
                static_cast<double>(state.race.progress.completedLapCount)};
    case CudaSearchConditionValue::InputSteer:
        return {static_cast<double>(state.vehicle.controls.steeringControl) * 65536.0};
    case CudaSearchConditionValue::InputAccelerate:
        return {static_cast<double>(state.vehicle.controls.lowSpeedGateA)};
    case CudaSearchConditionValue::InputBrake:
        return {static_cast<double>(state.vehicle.controls.lowSpeedGateB)};
    case CudaSearchConditionValue::RaceTime: return {raceTimeMs / 1000.0};
    case CudaSearchConditionValue::MapCheckpoints:
        return {static_cast<double>(state.race.progress.requiredCheckpointCount)};
    case CudaSearchConditionValue::MapLaps:
        return {static_cast<double>(state.race.progress.requiredLapCount)};
    case CudaSearchConditionValue::Burnout:
        return {state.vehicle.gearedDrive.burnoutPhase != CSceneVehicleCarBurnoutPhase_Inactive ? 1.0 : 0.0};
    case CudaSearchConditionValue::BurnoutPhase:
        return {static_cast<double>(state.vehicle.gearedDrive.burnoutPhase)};
    default: break;
    }
    const std::uint32_t raw = static_cast<std::uint32_t>(source);
    const std::uint32_t ground0 = static_cast<std::uint32_t>(CudaSearchConditionValue::WheelGroundContact0);
    const std::uint32_t sliding0 = static_cast<std::uint32_t>(CudaSearchConditionValue::WheelSliding0);
    const std::uint32_t surface0 = static_cast<std::uint32_t>(CudaSearchConditionValue::WheelSurface0);
    std::uint32_t wheel = 0u;
    if (raw >= ground0 && raw < ground0 + 4u) {
        wheel = raw - ground0;
        return {wheel < cuda::facts::WheelCount(state.vehicle) &&
                state.vehicle.wheels.values[wheel].realTime.contactPresent ? 1.0 : 0.0};
    }
    if (raw >= sliding0 && raw < sliding0 + 4u) {
        wheel = raw - sliding0;
        const auto &value = state.vehicle.wheels.values[wheel].realTime;
        return {wheel < cuda::facts::WheelCount(state.vehicle) &&
                value.contactPresent && value.slipping ? 1.0 : 0.0};
    }
    wheel = raw - surface0;
    if (raw >= surface0 && raw < surface0 + 4u &&
        wheel < cuda::facts::WheelCount(state.vehicle)) {
        const auto &value = state.vehicle.wheels.values[wheel].realTime;
        return {value.contactPresent
                ? static_cast<double>(value.contactMaterial)
                : 65535.0};
    }
    return {};
}

// The values the programs read as the previous tick left them
// (CudaSearchEvaluatorConfiguration::previousValues: car, wheel and input
// values), from the state before the tick's step.
__device__ void ReadPreviousValues(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const CudaCandidatePhysicsState &state,
        double *values) {
    for (std::uint32_t index = 0u;
         index < evaluator.previousValueCount &&
         index < CudaSearchMaximumPreviousValues; ++index) {
        values[index] = ConditionSource(
                evaluator.previousValues[index], state, 0u, 0.0, 0.0,
                0.0, 0.0).x;
    }
}

// TMUnlimiterMovedLocation
__device__ __noinline__ GmIso4 MovedBlockLocation(
        const tmunlimiter_motion::Keys &motion, const GmIso4 &placed,
        std::uint32_t clockMs) {
    return tmunlimiter_motion::MovedLocation<cuda::collision::detail::MotionMath>(
            motion, placed, clockMs);
}

// A trigger of the evaluator's, where it is now.
struct TriggerPlace {
    const double *trigger;            // distanceTriggers'
    const double (*triangles)[9];     // distanceTriangles
    ::forevervalidator::experimental::car_trigger_distance::Placement placed;

    // From a point to the trigger's box.
    __device__ double BoxDistance(double x, double y, double z) const {
        const auto p = placed.AtRest({x, y, z});
        const double dx = fmax(fmax(trigger[3] - p.x, 0.0), p.x - trigger[6]);
        const double dy = fmax(fmax(trigger[4] - p.y, 0.0), p.y - trigger[7]);
        const double dz = fmax(fmax(trigger[5] - p.z, 0.0), p.z - trigger[8]);
        return sqrt(dx * dx + dy * dy + dz * dz);
    }
    __device__ ::forevervalidator::experimental::car_trigger_distance::Vec Corner(
            std::uint32_t triangle, int corner) const {
        const double *at = triangles[triangle] + corner * 3;
        return placed.Moved({at[0], at[1], at[2]});
    }
};

__device__ __noinline__ ::forevervalidator::experimental::car_trigger_distance::Placement TriggerPlacement(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const CudaSearchTriggerMotion &motion, std::uint32_t blockClockMs) {
    const ::GmIso4 now = tmunlimiter_motion::FromRest(
            motion.rest,
            MovedBlockLocation({evaluator.distanceMotionKeys + motion.firstKey,
                                motion.keyCount, motion.wave},
                               motion.block, blockClockMs));
    const ::GmMat3 &axes = now.rotation;
    return {{axes.basisX.x, axes.basisX.y, axes.basisX.z},
            {axes.basisY.x, axes.basisY.y, axes.basisY.z},
            {axes.basisZ.x, axes.basisZ.y, axes.basisZ.z},
            {now.translation.x, now.translation.y, now.translation.z},
            true};
}

__device__ inline TriggerPlace PlaceTrigger(
        const CudaSearchEvaluatorConfiguration &evaluator,
        std::uint32_t trigger, std::uint32_t blockClockMs) {
    TriggerPlace place{evaluator.distanceTriggers[trigger], evaluator.distanceTriangles, {}};
    const std::uint32_t motion = evaluator.distanceTriggerMotions[trigger];
    if (motion != 0u) {
        place.placed = TriggerPlacement(evaluator, evaluator.distanceMotions[motion - 1u], blockClockMs);
    }
    return place;
}

// The collision shapes of a car of the race (CudaRaceClipState::car): the
// evaluator's distanceShape* and body* fields, or another car's.
struct ShapesOfCar {
    std::uint32_t count;
    const double (*shapes)[10];
    const std::uint32_t *sources;
    const std::int32_t *wheels;
    const std::uint32_t *round;
    const double *bodyCenter;
    double bodyRadius;
    double radius;
};

__device__ inline ShapesOfCar CarShapes(
        const CudaSearchEvaluatorConfiguration &evaluator, std::uint32_t car) {
    if (car == 0u) {
        return {evaluator.distanceShapeCount, evaluator.distanceShapes, evaluator.distanceShapeSources,
                evaluator.distanceShapeWheels, evaluator.distanceShapeRound, evaluator.bodyCenter, evaluator.bodyRadius, evaluator.values[6]};
    }
    const CudaSearchOtherCar &other = evaluator.otherCars[car - 1u];
    return {other.shapeCount, other.shapes, other.shapeSources, other.shapeWheels, other.shapeRound,
            other.bodyCenter, other.bodyRadius, other.radius};
}

// Matches the CPU ConditionProgram's current-state collision distance.
// Unlike the ordinary Distance target, this uses neither a coarse far-field
// value nor a route proxy. Moving wheels are the native judge's current poses.
// Of a distance of more than `matters` nobody asks how much more it is: any
// larger number may be the answer.
__device__ __noinline__ double CarTriggerDistanceAtState(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const CudaCandidatePhysicsState &state, double selector, double matters = DBL_MAX) {
    namespace metric = ::forevervalidator::experimental::car_trigger_distance;
    const auto asVec = [](const GmVec3 &value) -> metric::Vec { return {value.x, value.y, value.z}; };
    const auto asRough = [](const GmVec3 &value) -> metric::RoughVec { return {value.x, value.y, value.z}; };
    const auto &body = state.body.current;
    const metric::Vec position = asVec(body.position);
    const auto &q = body.rotationQuat;
    const metric::Quat rotation{q.x, q.y, q.z, q.w};
    const metric::RoughQuat roughRotation{q.x, q.y, q.z, q.w};
    const GmVec3 carScale = state.raceClips.carScale;
    const ShapesOfCar car = CarShapes(evaluator, state.raceClips.car);
    const auto radiiOf = [&](std::uint32_t s) -> metric::Vec {
        const double *shape = car.shapes[s];
        const GmVec3 scale = RadiiScale(carScale, car.round[s] != 0u);
        return {ForCarScale(shape[7], scale.x), ForCarScale(shape[8], scale.y), ForCarScale(shape[9], scale.z)};
    };
    const auto centerOf = [&](std::uint32_t s) -> metric::Vec {
        const double *shape = car.shapes[s];
        return {ForCarScale(shape[0], carScale.x), ForCarScale(shape[1], carScale.y), ForCarScale(shape[2], carScale.z)};
    };

    // The shapes in small numbers, from the car's place.
    constexpr std::uint32_t MostShapes = sizeof(evaluator.distanceShapes) / sizeof(evaluator.distanceShapes[0]);
    metric::RoughShape rough[MostShapes];
    std::uint32_t shapes = 0u;
    bool lacksWheel = false;   // (what comes after it is not measured)
    for (std::uint32_t s = 0u; s < car.count; ++s) {
        metric::RoughVec center, x, y, z;
        const std::int32_t wheel = car.wheels[s];
        if (wheel < 0) {
            const double *shape = car.shapes[s];
            const metric::RoughQuat turn{static_cast<float>(shape[3]), static_cast<float>(shape[4]),
                                         static_cast<float>(shape[5]), static_cast<float>(shape[6])};
            center = metric::Rough(centerOf(s));
            x = metric::Rotate(turn, {1.0f, 0.0f, 0.0f});
            y = metric::Rotate(turn, {0.0f, 1.0f, 0.0f});
            z = metric::Rotate(turn, {0.0f, 0.0f, 1.0f});
        } else if (static_cast<std::uint32_t>(wheel) < cuda::facts::WheelCount(state.vehicle)) {
            const auto &local = state.vehicle.wheels.values[wheel].currentPose;
            center = asRough(local.translation);
            x = asRough(local.rotation.basisX);
            y = asRough(local.rotation.basisY);
            z = asRough(local.rotation.basisZ);
        } else {
            lacksWheel = true;
            break;
        }
        rough[s] = metric::MakeRoughShape(metric::Rotate(roughRotation, center), metric::Rotate(roughRotation, x),
                                          metric::Rotate(roughRotation, y), metric::Rotate(roughRotation, z),
                                          metric::Rough(radiiOf(s)));
        ++shapes;
    }

    metric::RoughShapeLanes lanes;
    static_assert(MostShapes <= metric::RoughShapeLanes::Most && MostShapes <= 32u);
    if (metric::kRoughShapeLanes) {
        for (std::uint32_t s = 0u; s < shapes; ++s) lanes.Add(rough[s]);
        lanes.Close();
    }

    // The pairs that may be the nearest: mostly those of the triangles around
    // one corner. Each with what it is at least.
    constexpr std::uint32_t MostPairs = 16u;
    struct Pair {
        float least;
        std::uint32_t trigger, triangle, shape;
    } pairs[MostPairs];
    std::uint32_t pairCount = 0u;
    float most = FLT_MAX;   // the nearest is no farther than this, or than what matters
    double best = DBL_MAX;
    // Whether a triangle has a distance (none has where the car is behind all
    // of them): from then on only what matters is looked for.
    bool measurable = false;
    const auto limit = [&] {
        measurable = true;
        if (lacksWheel || !(matters < static_cast<double>(FLT_MAX))) return;
        float least = static_cast<float>(matters);
        least += fabsf(least) * 1.2e-7f + 1.0e-30f;
        if (least < most) most = least;
    };
    const auto keepNearPairs = [&] {
        std::uint32_t kept = 0u;
        for (std::uint32_t k = 0u; k < pairCount; ++k) {
            if (!(pairs[k].least > most)) pairs[kept++] = pairs[k];
        }
        pairCount = kept;
    };
    const auto poseOf = [&](std::uint32_t s) -> metric::Pose {
        const metric::Vec radii = radiiOf(s);
        if (car.wheels[s] >= 0) {
            const auto &local = state.vehicle.wheels.values[car.wheels[s]].currentPose;
            return metric::WheelPose(position, rotation, asVec(local.translation),
                                     asVec(local.rotation.basisX), asVec(local.rotation.basisY),
                                     asVec(local.rotation.basisZ), radii);
        }
        const double *shape = car.shapes[s];
        return metric::BodyPose(position, rotation, centerOf(s),
                                {shape[3], shape[4], shape[5], shape[6]}, radii);
    };
    const auto measurePairs = [&] {
        for (std::uint32_t k = 0u; k < pairCount; ++k) {
            const Pair &pair = pairs[k];
            const metric::Pose pose = poseOf(pair.shape);
            const TriggerPlace place = PlaceTrigger(evaluator, pair.trigger, state.raceClips.blockClockMs);
            const double distance = metric::Measure(
                    pose, place.Corner(pair.triangle, 0), place.Corner(pair.triangle, 1), place.Corner(pair.triangle, 2));
            if (distance < best) best = distance;
        }
        pairCount = 0u;
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    // Of the pairs that floats cannot tell apart, those that twice as long
    // numbers can: far away floats leave dozens, and this mostly one or two.
    const auto refinePairs = [&] {
        if (pairCount < 2u) return;
        const metric::FineQuat fineRotation{metric::FineOf(rotation.x), metric::FineOf(rotation.y),
                                             metric::FineOf(rotation.z), metric::FineOf(rotation.w)};
        metric::Fine atLeast[MostPairs];
        metric::Fine atMost{most, 0.0f};
        for (std::uint32_t s = 0u; s < shapes; ++s) {
            std::uint32_t next = 0u;
            while (next < pairCount && pairs[next].shape != s) ++next;
            if (next == pairCount) continue;
            metric::FineShape fine;
            if (car.wheels[s] >= 0) {
                const auto &local = state.vehicle.wheels.values[car.wheels[s]].currentPose;
                fine = metric::FineWheelShape(fineRotation, asVec(local.translation), asVec(local.rotation.basisX),
                                              asVec(local.rotation.basisY), asVec(local.rotation.basisZ), radiiOf(s));
            } else {
                const double *shape = car.shapes[s];
                fine = metric::FineBodyShape(fineRotation, centerOf(s), {shape[3], shape[4], shape[5], shape[6]}, radiiOf(s));
            }
            for (; next < pairCount; ++next) {
                const Pair &pair = pairs[next];
                if (pair.shape != s) continue;
                const TriggerPlace place = PlaceTrigger(evaluator, pair.trigger, state.raceClips.blockClockMs);
                metric::FineVec corners[3];
                for (int c = 0; c < 3; ++c) corners[c] = metric::FineOf(place.Corner(pair.triangle, c) - position);
                const metric::FineDistance found = metric::MeasureFinely(fine, corners[0], corners[1], corners[2]);
                atLeast[next] = found.isBehind ? metric::Fine{FLT_MAX, 0.0f} : found.metres + metric::Fine{-found.error, 0.0f};
                const metric::Fine highest = found.metres + metric::Fine{found.error, 0.0f};
                if (found.isInFront && highest < atMost) atMost = highest;
            }
        }
        std::uint32_t kept = 0u;
        for (std::uint32_t k = 0u; k < pairCount; ++k) {
            if (!(atMost < atLeast[k])) pairs[kept++] = pairs[k];
        }
        pairCount = kept;
        most = atMost.high;   // (isFar allows for the rounding, and so does what follows)
        if (atMost.low > 0.0f) most += fabsf(most) * 1.2e-7f;
    };
#endif
    // How near a box comes to the car's place, and whether a shape of the car
    // may be as near to what is in it as what is known already.
    float carReach = 0.0f;
    for (std::uint32_t s = 0u; s < shapes; ++s) {
        const float reach = sqrtf(metric::Dot(rough[s].center, rough[s].center)) + rough[s].longest;
        if (reach > carReach) carReach = reach;
    }
    const auto isFar = [&](float square, float reach) {
        const float within = (most + reach) * metric::kRoughShare + metric::kRoughMetres;
        return within > 0.0f && square > within * within;
    };
    const auto selects = [&](const double *trigger) {
        // The table tags finish as -1; the script requests it as -2.
        return !(selector == -2.0 ? trigger[0] != -1.0 : selector == -1.0 ? trigger[0] < 0.0 : trigger[0] != selector);
    };
    const auto wayFrom = [&](const CudaSearchRoughTrigger &rough) -> metric::RoughVec {
        return {body.position.x - rough.place[0], body.position.y - rough.place[1], body.position.z - rough.place[2]};
    };
    const auto triggerSquare = [&](std::uint32_t i) {
        const CudaSearchRoughTrigger &rough = evaluator.distanceRoughTriggers[i];
        if (rough.isRough != 0u) {
            return metric::RoughBoxSquare({rough.lower[0], rough.lower[1], rough.lower[2]},
                                          {rough.upper[0], rough.upper[1], rough.upper[2]}, wayFrom(rough));
        }
        const TriggerPlace place = PlaceTrigger(evaluator, i, state.raceClips.blockClockMs);
        const metric::Vec at = place.placed.AtRest(position);
        const double *const box = place.trigger;
        return metric::RoughBoxSquare(metric::Rough(metric::Vec{box[3], box[4], box[5]} - at),
                                      metric::Rough(metric::Vec{box[6], box[7], box[8]} - at), {0.0f, 0.0f, 0.0f});
    };
    // The nearest first: then the others are mostly too far away already by
    // their boxes, the triggers and then the triangles.
#if !defined(__CUDACC__) && !defined(__HIPCC__)
    // On the processor doubles cost as much as floats: each pair at once, and
    // the car's shapes and the triangles' boxes only once.
    metric::Pose poses[MostShapes];
    std::uint32_t posed = 0u;
    constexpr std::uint32_t MostBoxes = 64u;
    metric::RoughBox boxes[MostBoxes];
#endif
    std::uint32_t nearest = UINT32_MAX;
    float nearestSquare = FLT_MAX;
    for (std::uint32_t i = 0u; i < evaluator.carTriggerExpressionCount; ++i) {
        if (!selects(evaluator.distanceTriggers[i])) continue;
        const float square = triggerSquare(i);
        if (nearest == UINT32_MAX || square < nearestSquare) {
            nearest = i;
            nearestSquare = square;
        }
        if (lacksWheel) break;
    }
    if (nearest == UINT32_MAX) return DBL_MAX;
    std::uint32_t firstTurn = 0u;
#if defined(__CUDACC__) || defined(__HIPCC__)
    // Of a few triangles (a box has twelve) each at once in doubles: the cars
    // of a warp then all do the same, which looking for the likely pairs costs
    // more than it saves.
    constexpr double FewTriangles = 16.0;
    if (evaluator.distanceTriggers[nearest][2] <= FewTriangles) {
        const TriggerPlace place = PlaceTrigger(evaluator, nearest, state.raceClips.blockClockMs);
        const auto first = static_cast<std::uint32_t>(place.trigger[1]);
        const auto count = static_cast<std::uint32_t>(place.trigger[2]);
        for (std::uint32_t s = 0u; s < shapes; ++s) {
            const metric::Pose pose = poseOf(s);
            const double radius = fmax(fmax(pose.radii.x, pose.radii.y), pose.radii.z);
            const double atLeast = place.BoxDistance(pose.center.x, pose.center.y, pose.center.z) - radius;
            if (atLeast >= best || (best < DBL_MAX && !lacksWheel && (matters < 0.0 || atLeast > matters))) continue;
            for (std::uint32_t t = first; t < first + count; ++t) {
                const double distance = metric::Measure(pose, place.Corner(t, 0), place.Corner(t, 1), place.Corner(t, 2));
                if (distance < best) best = distance;
            }
            if (best <= 0.0) return 0.0;
        }
        if (best < static_cast<double>(most)) most = static_cast<float>(best);
        if (lacksWheel) return DBL_MAX;
        if (best < DBL_MAX) limit();
        firstTurn = 1u;
    }
#endif
    for (std::uint32_t turn = firstTurn; turn <= evaluator.carTriggerExpressionCount; ++turn) {
        const std::uint32_t i = turn == 0u ? nearest : turn - 1u;
        if (turn != 0u && (i == nearest || !selects(evaluator.distanceTriggers[i]) || isFar(triggerSquare(i), carReach))) continue;
        const TriggerPlace place = PlaceTrigger(evaluator, i, state.raceClips.blockClockMs);
        const auto first = static_cast<std::uint32_t>(place.trigger[1]);
        const auto count = static_cast<std::uint32_t>(place.trigger[2]);
        if (count == 0u) continue;
        const CudaSearchRoughTrigger &roughTrigger = evaluator.distanceRoughTriggers[i];
        const metric::RoughVec way = wayFrom(roughTrigger);
        const auto cornerOf = [&](std::uint32_t t, int corner) -> metric::RoughVec {
            if (roughTrigger.isRough == 0u) return metric::Rough(place.Corner(t, corner) - position);
            const float *const at = evaluator.distanceRoughTriangles[t] + corner * 3;
            return metric::RoughVec{at[0], at[1], at[2]} - way;
        };
        std::uint32_t nearestTriangle = 0u;
        float nearestTriangleSquare = FLT_MAX;
        for (std::uint32_t look = 0u; look <= 2u * count; ++look) {
            const bool looksOnly = look < count;
            const std::uint32_t t = looksOnly ? look : look == count ? nearestTriangle : look - count - 1u;
            if (look > count && t == nearestTriangle) continue;
#if !defined(__CUDACC__) && !defined(__HIPCC__)
            metric::RoughBox made;
            metric::RoughBox &box = t < MostBoxes ? boxes[t] : made;
            if (looksOnly || t >= MostBoxes) {
                if (roughTrigger.isRough != 0u) {
                    box = metric::BoxOfTriangle(evaluator.distanceRoughTriangles[first + t], way);
                } else {
                    const metric::RoughVec a = cornerOf(first + t, 0), b = cornerOf(first + t, 1), c = cornerOf(first + t, 2);
                    box = {metric::Lowest(metric::Lowest(a, b), c), metric::Highest(metric::Highest(a, b), c)};
                }
            }
            const metric::RoughVec low = box.low, high = box.high;
#else
            const metric::RoughVec a = cornerOf(first + t, 0);
            const metric::RoughVec b = cornerOf(first + t, 1);
            const metric::RoughVec c = cornerOf(first + t, 2);
            const metric::RoughVec low = metric::Lowest(metric::Lowest(a, b), c), high = metric::Highest(metric::Highest(a, b), c);
#endif
            const float square = metric::RoughBoxSquare(low, high, {0.0f, 0.0f, 0.0f});
            if (looksOnly) {
                if (square < nearestTriangleSquare) {
                    nearestTriangle = t;
                    nearestTriangleSquare = square;
                }
                continue;
            }
            if (isFar(square, carReach)) continue;
            const std::uint32_t near = lanes.Near(low, high, most);
            if (metric::kRoughShapeLanes && near == 0u) continue;
            for (std::uint32_t s = 0u; s < shapes; ++s) {
                if (metric::kRoughShapeLanes && (near >> s & 1u) == 0u) continue;
                if (isFar(metric::RoughBoxSquare(low, high, rough[s].center), rough[s].longest)) continue;
#if !defined(__CUDACC__) && !defined(__HIPCC__)
                if ((posed >> s & 1u) == 0u) {
                    poses[s] = poseOf(s);
                    posed |= 1u << s;
                }
                const double distance = metric::Measure(poses[s], place.Corner(first + t, 0), place.Corner(first + t, 1), place.Corner(first + t, 2));
                if (distance < best) best = distance;
                if (best < static_cast<double>(most)) most = static_cast<float>(best);   // (isFar allows for the rounding)
                if (!measurable && distance < DBL_MAX) limit();
                if (measurable && matters < 0.0 && !lacksWheel) return 0.0;
                continue;
#else
                const metric::RoughDistance found = metric::MeasureRoughly(rough[s], a, b, c);
                const float least = found.metres - found.error;
                if (found.isBehind || least > most) continue;
                if (found.isInFront && found.metres + found.error < most) most = found.metres + found.error;
                if (!measurable && found.isInFront) {
                    limit();
                    if (matters < 0.0 && !lacksWheel) return 0.0;
                    if (least > most) continue;
                }
                if (pairCount == MostPairs) keepNearPairs();
                if (pairCount == MostPairs) {
                    refinePairs();
                    if (pairCount > MostPairs / 2u) measurePairs();
                }
                pairs[pairCount++] = {least, i, first + t, s};
#endif
            }
        }
        if (lacksWheel) break;
    }
    keepNearPairs();
#if defined(__CUDACC__) || defined(__HIPCC__)
    refinePairs();
#endif
    measurePairs();
    // The public expression measures clearance: touching and penetration both
    // mean zero, not a negative depth.
    if (best <= 0.0) return 0.0;
    if (lacksWheel) return DBL_MAX;
    return best == DBL_MAX && measurable && matters < static_cast<double>(FLT_MAX) ? matters + 1.0 : best;
}

struct DeviceExpressionResult {
    double value = 0.0;
    bool valid = false;
};

__device__ bool ReadsLatestTicks(CudaSearchConditionOpcode opcode) {
    return opcode >= CudaSearchConditionOpcode::TicksAtLeast && opcode <= CudaSearchConditionOpcode::FirstTick;
}

// TriggerEntryTime, TriggerEntrySpeed and TriggerDistance (`point`'s): where
// `use` finds the zone's numbers was checked when the program was bound.
__device__ __noinline__ double TriggerZoneValue(
        const CudaSearchConditionInstruction *use,
        const CudaCandidatePhysicsState &state,
        double raceTimeMs,
        const DeviceConditionValue &point) {
    namespace zones = ::forevervalidator::experimental::trigger_zone;
    const CudaSearchConditionInstruction *const zone = zones::Zone(use);
    if (use->opcode == CudaSearchConditionOpcode::TriggerDistance)
        return zones::Distance(zone, {point.x, point.y, point.z});
    const auto asPoint = [](const GmVec3 &value) -> zones::Point { return {value.x, value.y, value.z}; };
    const CHmsDyna::CHmsStateDyna &before = state.body.temporary;
    const CHmsDyna::CHmsStateDyna &now = state.body.current;
    double fraction = 0.0;
    if (!zones::Enters(zone, asPoint(before.position), asPoint(now.position), &fraction)) return 0.0;
    return use->opcode == CudaSearchConditionOpcode::TriggerEntryTime
            ? zones::EntrySeconds(raceTimeMs, fraction)
            : zones::EntrySpeed(asPoint(before.linearSpeed), asPoint(now.linearSpeed), fraction);
}

// What a read of the latest ticks answers on the tick recorded last. Its bounds
// and slot were checked when the program was bound. On its own, so programs
// without such a read keep the registers it needs.
__device__ __noinline__ DeviceExpressionResult ReadLatestTicks(
        const CudaSearchConditionInstruction &instruction, const experimental::TemporalHistory &history) {
    const auto slot = static_cast<std::uint32_t>(instruction.value);
    const auto width = static_cast<std::uint32_t>(instruction.x);
    if (instruction.opcode == CudaSearchConditionOpcode::TicksAtLeast) {
        const auto answer = history.ticks.AtLeast(slot, width, static_cast<std::uint32_t>(instruction.y));
        return {answer.holds ? 1.0 : 0.0, answer.known};
    }
    if (instruction.opcode == CudaSearchConditionOpcode::FirstTick)
        return {history.ticks.First(slot) ? 1.0 : 0.0, true};
    const auto answer = instruction.opcode == CudaSearchConditionOpcode::TickAgo ? history.scalars.Ago(slot, width)
                      : instruction.opcode == CudaSearchConditionOpcode::SumTicks ? history.scalars.Sum(slot, width)
                                                                                  : history.scalars.Maximum(slot, width);
    return {answer.value, answer.known};
}

__device__ __noinline__ DeviceExpressionResult EvaluateExpression(
        const CudaSearchConditionInstruction *instructions,
        std::uint32_t instructionCount,
        const CudaCandidatePhysicsState &state,
        std::uint64_t iterationCount,
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds,
        double currentTimeSeconds,
        double raceTimeMs,
        const double *previous,
        const CudaSearchEvaluatorConfiguration *geometry,
        std::int64_t stuntPoints = -1,
        const experimental::TemporalHistory *history = nullptr,
        double known = DBL_MAX) {   // of a distance alone: a larger one than this changes nothing
    if (instructionCount == 0u) {
        return {1.0, true};
    }
    DeviceConditionStack stack;
    std::uint32_t size = 0u;
    for (std::uint32_t index = 0u; index < instructionCount; ++index) {
        const CudaSearchConditionInstruction instruction = instructions[index];
        if (instruction.opcode >= CudaSearchConditionOpcode::TriggerEntryTime) {
            const bool distance = instruction.opcode == CudaSearchConditionOpcode::TriggerDistance;
            if (distance ? size == 0u || !stack[size - 1u].vector : size >= 32u) return {};
            if (!distance) stack[size++] = {};
            stack[size - 1u] = {TriggerZoneValue(instructions + index, state, raceTimeMs, stack[size - 1u])};
            index += static_cast<std::uint32_t>(instruction.z);
            continue;
        }
        if (instruction.opcode == CudaSearchConditionOpcode::Constant) {
            if (size >= 32u) return {};
            stack[size++] = {instruction.x};
            continue;
        }
        if (instruction.opcode == CudaSearchConditionOpcode::ConstantVector) {
            if (size >= 32u) return {};
            stack[size++] = {instruction.x, instruction.y, instruction.z, true};
            continue;
        }
        if (instruction.opcode == CudaSearchConditionOpcode::CarTriggerDistance) {
            if (size >= 32u || geometry == nullptr) return {};
            // (compared with a number right away: how much more it is than that matters to nobody)
            double matters = known;
            if (index + 2u < instructionCount && instructions[index + 1u].opcode == CudaSearchConditionOpcode::Constant &&
                (instructions[index + 2u].opcode == CudaSearchConditionOpcode::Less || instructions[index + 2u].opcode == CudaSearchConditionOpcode::LessOrEqual ||
                 instructions[index + 2u].opcode == CudaSearchConditionOpcode::Greater || instructions[index + 2u].opcode == CudaSearchConditionOpcode::GreaterOrEqual)) {
                matters = instructions[index + 1u].x;
            }
            const double distance = CarTriggerDistanceAtState(*geometry, state, instruction.x, matters);
            if (distance == DBL_MAX || !isfinite(distance)) return {};
            stack[size++] = {distance};
            continue;
        }
        if (instruction.opcode == CudaSearchConditionOpcode::StuntPoints) {
            // Abort the expression on missing data, before any arithmetic,
            // negation or comparison can turn it into a valid tick.
            if (size >= 32u || stuntPoints < 0) return {};
            stack[size++] = {static_cast<double>(stuntPoints)};
            continue;
        }
        if (instruction.opcode == CudaSearchConditionOpcode::Previous) {
            // (read before the tick's step, at its place in x)
            const std::uint32_t place = static_cast<std::uint32_t>(instruction.x);
            if (size >= 32u || previous == nullptr ||
                place >= CudaSearchMaximumPreviousValues) return {};
            stack[size++] = {previous[place]};
            continue;
        }
        if (instruction.opcode == CudaSearchConditionOpcode::Scalar ||
            instruction.opcode == CudaSearchConditionOpcode::Vector) {
            if (size >= 32u) return {};
            DeviceConditionValue value = ConditionSource(
                    instruction.value, state, iterationCount,
                    lastImprovementTimeSeconds,
                    lastRestartTimeSeconds, currentTimeSeconds, raceTimeMs);
            if (instruction.opcode == CudaSearchConditionOpcode::Scalar &&
                value.vector) {
                const int component = static_cast<int>(instruction.x);
                value = {component == 1 ? value.x
                         : component == 2 ? value.y
                         : component == 3 ? value.z : 0.0};
            }
            if ((instruction.opcode == CudaSearchConditionOpcode::Scalar &&
                 value.vector) ||
                (instruction.opcode == CudaSearchConditionOpcode::Vector &&
                 !value.vector)) return {};
            stack[size++] = value;
            continue;
        }
        if (instruction.opcode == CudaSearchConditionOpcode::KilometersPerHour ||
            instruction.opcode == CudaSearchConditionOpcode::Degrees) {
            if (size == 0u || stack[size - 1u].vector) return {};
            stack[size - 1u].x *= instruction.opcode ==
                    CudaSearchConditionOpcode::KilometersPerHour
                    ? 3.6 : 57.2957795130823208768;
            continue;
        }
        if (instruction.opcode == CudaSearchConditionOpcode::WheelShapeDistance) {
            // (the wheel's radii in x, y, z, put there by the search: none
            // for a wheel without a shape)
            const std::uint32_t wheel = static_cast<std::uint32_t>(instruction.value) -
                    static_cast<std::uint32_t>(CudaSearchConditionValue::WheelShape0);
            if (size == 0u || !stack[size - 1u].vector || wheel >= cuda::facts::WheelCount(state.vehicle) ||
                !(instruction.x > 0.0)) return {};
            const GmMat3 &rotation = state.body.current.rotation;
            const GmVec3 &position = state.body.current.position;
            const GmMat3 &turn = state.vehicle.wheels.values[wheel].currentPose.rotation;
            const GmVec3 &shift = state.vehicle.wheels.values[wheel].currentPose.translation;
            const float body[12] = {rotation.basisX.x, rotation.basisX.y, rotation.basisX.z,
                                    rotation.basisY.x, rotation.basisY.y, rotation.basisY.z,
                                    rotation.basisZ.x, rotation.basisZ.y, rotation.basisZ.z,
                                    position.x, position.y, position.z};
            const float onBody[12] = {turn.basisX.x, turn.basisX.y, turn.basisX.z,
                                      turn.basisY.x, turn.basisY.y, turn.basisY.z,
                                      turn.basisZ.x, turn.basisZ.y, turn.basisZ.z,
                                      shift.x, shift.y, shift.z};
            const DeviceConditionValue point = stack[size - 1u];
            const std::uint32_t car = state.raceClips.car;
            const float *const other =
                    car == 0u || geometry == nullptr ? nullptr : geometry->otherCars[car - 1u].wheelRadii[wheel];
            const bool round = geometry != nullptr &&
                               (car == 0u ? geometry->wheelRound : geometry->otherCars[car - 1u].wheelRound)[wheel] != 0u;
            const GmVec3 scale = RadiiScale(state.raceClips.carScale, round);
            stack[size - 1u] = {forevervalidator::experimental::WheelShapeDistance(
                    body, onBody,
                    ForCarScale(other == nullptr ? instruction.x : other[0], scale.x),
                    ForCarScale(other == nullptr ? instruction.y : other[1], scale.y),
                    ForCarScale(other == nullptr ? instruction.z : other[2], scale.z),
                    point.x, point.y, point.z)};
            continue;
        }
        if (instruction.opcode == CudaSearchConditionOpcode::Absolute ||
            instruction.opcode == CudaSearchConditionOpcode::SquareRoot ||
            instruction.opcode == CudaSearchConditionOpcode::Round) {
            if (size == 0u || stack[size - 1u].vector) return {};
            double &x = stack[size - 1u].x;
            x = instruction.opcode == CudaSearchConditionOpcode::Absolute ? fabs(x)
                : instruction.opcode == CudaSearchConditionOpcode::SquareRoot ? sqrt(x)
                                                                               : round(x);
            continue;
        }
        if (ReadsLatestTicks(instruction.opcode)) {
            if (history == nullptr || size >= 32u) return {};
            const DeviceExpressionResult answer = ReadLatestTicks(instructions[index], *history);   // (not the copy: it stays in registers)
            if (!answer.valid) return {};
            stack[size++] = {answer.value};
            index += static_cast<std::uint32_t>(instruction.z);   // (its body was judged when the tick was recorded)
            continue;
        }
        if (size < 2u) return {};
        const DeviceConditionValue right = stack[--size];
        DeviceConditionValue &left = stack[size - 1u];
        switch (instruction.opcode) {
        case CudaSearchConditionOpcode::Distance:
            if (!left.vector || !right.vector) return {};
            left = {sqrt((left.x-right.x)*(left.x-right.x) +
                         (left.y-right.y)*(left.y-right.y) +
                         (left.z-right.z)*(left.z-right.z))};
            break;
        case CudaSearchConditionOpcode::Add: left.x += right.x; break;
        case CudaSearchConditionOpcode::Subtract: left.x -= right.x; break;
        case CudaSearchConditionOpcode::Multiply: left.x *= right.x; break;
        case CudaSearchConditionOpcode::Divide: left.x = right.x == 0.0 ? 0.0 : left.x / right.x; break;
        case CudaSearchConditionOpcode::Greater: left = {left.x > right.x ? 1.0 : 0.0}; break;
        case CudaSearchConditionOpcode::Less: left = {left.x < right.x ? 1.0 : 0.0}; break;
        case CudaSearchConditionOpcode::GreaterOrEqual: left = {left.x >= right.x ? 1.0 : 0.0}; break;
        case CudaSearchConditionOpcode::LessOrEqual: left = {left.x <= right.x ? 1.0 : 0.0}; break;
        case CudaSearchConditionOpcode::Equal: left = {left.x == right.x ? 1.0 : 0.0}; break;
        case CudaSearchConditionOpcode::NotEqual: left = {left.x != right.x ? 1.0 : 0.0}; break;
        case CudaSearchConditionOpcode::LogicalAnd: left = {left.x != 0.0 && right.x != 0.0 ? 1.0 : 0.0}; break;
        case CudaSearchConditionOpcode::LogicalOr: left = {left.x != 0.0 || right.x != 0.0 ? 1.0 : 0.0}; break;
        case CudaSearchConditionOpcode::Minimum: left = {right.x < left.x ? right.x : left.x}; break;
        case CudaSearchConditionOpcode::Maximum: left = {right.x > left.x ? right.x : left.x}; break;
        default: return {};
        }
    }
    // (a square root of a negative: no value, as on the CPU)
    if (size != 1u || stack[0].vector || !isfinite(stack[0].x)) return {};
    return {stack[0].x, true};
}

// The tick's answers and values of a program's reads of the latest ticks: the
// `count` reads at `places`, a read inside another one before it, so that the
// outer one's body finds the inner one's answer of this tick.
__device__ void RecordLatestTicks(
        const CudaSearchConditionInstruction *instructions, const std::uint32_t *places, std::uint32_t count,
        const CudaCandidatePhysicsState &state, double publicTime, const double *previous,
        const CudaSearchEvaluatorConfiguration &evaluator, std::int64_t stuntPoints,
        experimental::TemporalHistory &history) {
    for (std::uint32_t i = 0u; i < count; ++i) {
        const auto &instruction = instructions[places[i]];
        const auto slot = static_cast<std::uint32_t>(instruction.value);
        const auto sample = EvaluateExpression(&instruction + 1, static_cast<std::uint32_t>(instruction.z), state,
                0u, 0.0, 0.0, 0.0, publicTime, previous, &evaluator, stuntPoints, &history);
        if (instruction.opcode == CudaSearchConditionOpcode::TicksAtLeast) {
            history.ticks.Record(slot, sample.valid, sample.valid && sample.value != 0.0);
        } else if (instruction.opcode == CudaSearchConditionOpcode::FirstTick) {
            history.ticks.RecordFirst(slot, sample.valid && sample.value != 0.0);
        } else {
            history.scalars.Record(slot, sample.valid, sample.value);
        }
    }
}

// One observed tick into a candidate's history, before its programs are
// judged. The Custom target's reads start with its time window. Only for
// searches with such reads: on its own, so the others' tick loop has no more
// than a call it never takes.
__device__ __noinline__ void AdvanceTemporalHistory(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const CudaSearchConditionInstruction *condition, const CudaCandidatePhysicsState &state,
        std::int64_t publicTime, std::uint32_t tickDurationMs, bool observeTarget,
        const double *previous, std::int64_t stuntPoints, experimental::TemporalHistory &history) {
    history.Begin(publicTime, tickDurationMs, evaluator.temporalPredicateCount, evaluator.temporalScalarCount);
    RecordLatestTicks(condition, evaluator.temporalReads, evaluator.temporalConditionReads, state,
                      static_cast<double>(publicTime), previous, evaluator, stuntPoints, history);
    if (observeTarget)
        RecordLatestTicks(evaluator.scriptedInstructions, evaluator.temporalReads + evaluator.temporalConditionReads,
                          evaluator.temporalScriptedReads, state, static_cast<double>(publicTime), previous, evaluator,
                          stuntPoints, history);
}

__device__ bool EvaluateCondition(
        const CudaSearchConditionInstruction *instructions,
        std::uint32_t instructionCount,
        const CudaCandidatePhysicsState &state,
        std::uint64_t iterationCount,
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds,
        double currentTimeSeconds,
        double raceTimeMs,
        const double *previous,
        const CudaSearchEvaluatorConfiguration *geometry,
        std::int64_t stuntPoints = -1,
        const experimental::TemporalHistory *history = nullptr) {
    const DeviceExpressionResult result = EvaluateExpression(
            instructions, instructionCount, state, iterationCount,
            lastImprovementTimeSeconds, lastRestartTimeSeconds,
            currentTimeSeconds, raceTimeMs, previous, geometry, stuntPoints, history);
    return result.valid && result.value != 0.0;
}

// The conditions' windowed rules on a tick at race time publicTime (always:
// must hold on each tick of its window; once: on one of them, `met` keeping
// which). False once the run can't meet them: an `always` rule fails, or a
// `once` rule's window ends unmet.
__device__ bool ConditionWindowsTick(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const CudaSearchConditionInstruction *condition,
        const CudaCandidatePhysicsState &state,
        std::uint64_t iterationCount,
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds,
        double currentTimeSeconds,
        std::int64_t publicTime,
        std::uint32_t *met,
        const double *previous,
        std::int64_t stuntPoints = -1,
        const experimental::TemporalHistory *history = nullptr) {
    for (std::uint32_t index = 0u; index < evaluator.conditionWindowCount; ++index) {
        const CudaSearchConditionWindow &window = evaluator.conditionWindows[index];
        const std::uint32_t bit = 1u << index;
        if (window.once != 0u && (*met & bit) != 0u) continue;
        if (publicTime >= window.fromMs && publicTime <= window.toMs) {
            const bool holds = EvaluateCondition(
                    condition + window.first, window.count, state, iterationCount,
                    lastImprovementTimeSeconds, lastRestartTimeSeconds, currentTimeSeconds,
                    static_cast<double>(publicTime), previous, &evaluator, stuntPoints, history);
            if (window.once != 0u) {
                if (holds) *met |= bit;
            } else if (!holds) {
                return false;
            }
        } else if (window.once != 0u && publicTime > window.toMs) {
            return false;
        }
    }
    return true;
}

// At a run's end: every `once` rule met.
__device__ bool ConditionWindowsMet(
        const CudaSearchEvaluatorConfiguration &evaluator,
        std::uint32_t met) {
    for (std::uint32_t index = 0u; index < evaluator.conditionWindowCount; ++index) {
        if (evaluator.conditionWindows[index].once != 0u && (met & (1u << index)) == 0u) return false;
    }
    return true;
}

__device__ __forceinline__ double ScriptedScore(const CudaSearchScriptedObjective &objective, double value) {
    return objective.kind == 0u ? -value
            : objective.kind == 1u ? value
            : -fabs(value - objective.target);
}

// The lines beyond the sample's own (scripted_lines.h): all their values at
// this tick first, then each one's best.
__device__ __noinline__ bool ReadMoreScriptedLines(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const CudaCandidatePhysicsState &state,
        std::uint64_t iterationCount,
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds,
        double currentTimeSeconds,
        double currentTimeMs,
        const double *previous,
        std::int64_t stuntPoints,
        const experimental::TemporalHistory *history,
        std::uint64_t *rows) {
    for (std::uint32_t line = scripted_lines::Kept; line < evaluator.scriptedObjectiveCount; ++line, rows += scripted_lines::RowWords) {
        const CudaSearchScriptedObjective objective = scripted_lines::Line<CudaSearchScriptedObjective>(evaluator, line);
        const DeviceExpressionResult expression = EvaluateExpression(
                evaluator.scriptedInstructions + objective.firstInstruction, objective.instructionCount, state, iterationCount,
                lastImprovementTimeSeconds, lastRestartTimeSeconds, currentTimeSeconds, currentTimeMs,
                previous, &evaluator, stuntPoints, history);
        if (!expression.valid || !isfinite(expression.value) || !isfinite(ScriptedScore(objective, expression.value))) return false;
        scripted_lines::Put(rows + 2u, expression.value);
    }
    return true;
}
__device__ __noinline__ void KeepMoreScriptedLines(
        const CudaSearchEvaluatorConfiguration &evaluator, bool first, std::uint64_t *rows) {
    for (std::uint32_t line = scripted_lines::Kept; line < evaluator.scriptedObjectiveCount; ++line, rows += scripted_lines::RowWords) {
        const double value = scripted_lines::Number(rows + 2u);
        const double score = ScriptedScore(scripted_lines::Line<CudaSearchScriptedObjective>(evaluator, line), value);
        if (first || score > scripted_lines::Number(rows)) {
            scripted_lines::Put(rows, score);
            scripted_lines::Put(rows + 1u, value);
        }
    }
}

__device__ bool UpdateScriptedSample(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const CudaCandidatePhysicsState &state,
        std::uint64_t iterationCount,
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds,
        double currentTimeSeconds,
        double currentTimeMs,
        DeviceSample *sample,
        const double *previous,
        std::int64_t stuntPoints = -1,
        const experimental::TemporalHistory *history = nullptr) {
    double values[16];
    double scores[16];
    const std::uint32_t kept = scripted_lines::InSample(evaluator.scriptedObjectiveCount);
    for (std::uint32_t i = 0u;
         i < kept; ++i) {
        const CudaSearchScriptedObjective objective =
                evaluator.scriptedObjectives[i];
        const DeviceExpressionResult expression = EvaluateExpression(
                &evaluator.scriptedInstructions[
                        objective.firstInstruction],
                objective.instructionCount, state, iterationCount,
                lastImprovementTimeSeconds,
                lastRestartTimeSeconds, currentTimeSeconds, currentTimeMs,
                previous, &evaluator, stuntPoints, history,
                sample->valid && objective.kind == 0u && objective.instructionCount == 1u ? -sample->objectiveScores[i] : DBL_MAX);
        values[i] = expression.value;
        if (!expression.valid || !isfinite(values[i])) return false;
        scores[i] = objective.kind == 0u
                ? -values[i]
                : objective.kind == 1u
                  ? values[i]
                  : -fabs(values[i] - objective.target);
        if (!isfinite(scores[i])) return false;
    }
    if (kept != evaluator.scriptedObjectiveCount) {
        if (history == nullptr) return false;
        std::uint64_t *const rows = reinterpret_cast<std::uint64_t *>(const_cast<experimental::TemporalHistory *>(history)) +
                scripted_lines::HistoryWords(evaluator);
        if (!ReadMoreScriptedLines(evaluator, state, iterationCount, lastImprovementTimeSeconds, lastRestartTimeSeconds,
                                   currentTimeSeconds, currentTimeMs, previous, stuntPoints, history, rows)) return false;
        KeepMoreScriptedLines(evaluator, !sample->valid, rows);
    }
    // the time is when the first objective reached its best
    if (!sample->valid || scores[0] > sample->objectiveScores[0]) {
        sample->timeMs = currentTimeMs;
    }
    for (std::uint32_t i = 0u;
         i < kept; ++i) {
        if (!sample->valid ||
            scores[i] > sample->objectiveScores[i]) {
            sample->objectiveScores[i] = scores[i];
            sample->metricValues[i] = values[i];
        }
    }
    sample->valid = true;
    sample->scriptedObjectiveCount =
            evaluator.scriptedObjectiveCount;
    sample->score = sample->objectiveScores[0];
    return true;
}

// Speed at a fraction of the tick, as the interpolated entry time is.
__device__ inline double EntrySpeed(const GmVec3 &previous,
                                    const GmVec3 &current,
                                    double fraction) {
    const double x = previous.x + (current.x - previous.x) * fraction;
    const double y = previous.y + (current.y - previous.y) * fraction;
    const double z = previous.z + (current.z - previous.z) * fraction;
    return sqrt((x * x + y * y) + z * z);
}

namespace distance_target {

struct Vec {
    double x;
    double y;
    double z;
};

__device__ inline Vec Add(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ inline Vec Sub(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ inline Vec Mul(Vec a, double s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ inline double Dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ inline Vec Cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// q * v * conjugate(q), q = (x, y, z, w).
__device__ inline Vec Rotate(double qx, double qy, double qz, double qw, Vec v) {
    const Vec axis{qx, qy, qz};
    const Vec t = Mul(Cross(axis, v), 2.0);
    return Add(Add(v, Mul(t, qw)), Cross(axis, t));
}

// Closest point of triangle abc to the origin (Ericson 5.1.5).
__device__ inline Vec ClosestToOrigin(Vec a, Vec b, Vec c) {
    const Vec ab = Sub(b, a);
    const Vec ac = Sub(c, a);
    const double d1 = -Dot(ab, a);
    const double d2 = -Dot(ac, a);
    if (d1 <= 0.0 && d2 <= 0.0) return a;
    const double d3 = -Dot(ab, b);
    const double d4 = -Dot(ac, b);
    if (d3 >= 0.0 && d4 <= d3) return b;
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) return Add(a, Mul(ab, d1 / (d1 - d3)));
    const double d5 = -Dot(ab, c);
    const double d6 = -Dot(ac, c);
    if (d6 >= 0.0 && d5 <= d6) return c;
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) return Add(a, Mul(ac, d2 / (d2 - d6)));
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        return Add(b, Mul(Sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    const double denominator = 1.0 / (va + vb + vc);
    return Add(a, Add(Mul(ab, vb * denominator), Mul(ac, vc * denominator)));
}

// A triangle in a shape's unit-sphere space (corners moved into its frame and
// scaled by its radii) against the sphere: the gap in metres, or minus how
// deep they overlap (a touch the game did not count). As the game looks for
// contacts, a shape only meets a triangle's front (corners counter-clockwise
// seen from the centre): behind its plane, nothing (1e300)
// (distance_target_evaluator.cpp's ShapeDistance in ForeverTAS).
__device__ inline double UnitTriangleDistance(const Vec corners[3], const double *radii) {
    const Vec normal = Cross(Sub(corners[1], corners[0]), Sub(corners[2], corners[0]));
    if (Dot(corners[0], normal) > 0.0) return 1e300;
    const Vec closest = ClosestToOrigin(corners[0], corners[1], corners[2]);
    const double length = sqrt(Dot(closest, closest));
    if (length > 1.0) {
        const Vec gap = Sub(closest, Mul(closest, 1.0 / length));
        const Vec metres{gap.x * radii[0], gap.y * radii[1], gap.z * radii[2]};
        return sqrt(Dot(metres, metres));
    }
    const double normalLength = sqrt(Dot(normal, normal));
    const Vec out = length > 1e-12 ? Mul(closest, 1.0 / length)
            : normalLength > 0.0 ? Mul(normal, -1.0 / normalLength) : Vec{0.0, 1.0, 0.0};
    const Vec depth = Sub(out, closest);
    const Vec metres{depth.x * radii[0], depth.y * radii[1], depth.z * radii[2]};
    return -sqrt(Dot(metres, metres));
}

// One trigger's triangles against the car's collision shapes, each shape a
// unit sphere once the triangles are moved into its frame and scaled by its
// radii (distance_target_evaluator.cpp in ForeverTAS).
__device__ inline double TriggerDistance(
        const ShapesOfCar &car,
        const TriggerPlace &place,
        const Vec &p,
        const GmQuat &rotation,
        const GmVec3 &carScale) {
    double best = 1e300;
    const std::uint32_t first = static_cast<std::uint32_t>(place.trigger[1]);
    const std::uint32_t count = static_cast<std::uint32_t>(place.trigger[2]);
    for (std::uint32_t s = 0u; s < car.count; ++s) {
        const double *shape = car.shapes[s];
        const Vec center = Add(p, Rotate(rotation.x, rotation.y, rotation.z,
                                         rotation.w, {ForCarScale(shape[0], carScale.x),
                                                      ForCarScale(shape[1], carScale.y),
                                                      ForCarScale(shape[2], carScale.z)}));
        // orientation = rotation * shape rotation
        const double ax = rotation.x, ay = rotation.y, az = rotation.z, aw = rotation.w;
        const double bx = shape[3], by = shape[4], bz = shape[5], bw = shape[6];
        const double ox = aw * bx + ax * bw + ay * bz - az * by;
        const double oy = aw * by - ax * bz + ay * bw + az * bx;
        const double oz = aw * bz + ax * by - ay * bx + az * bw;
        const double ow = aw * bw - ax * bx - ay * by - az * bz;
        const GmVec3 radiiScale = RadiiScale(carScale, car.round[s] != 0u);
        const double radii[3] = {ForCarScale(shape[7], radiiScale.x), ForCarScale(shape[8], radiiScale.y),
                                 ForCarScale(shape[9], radiiScale.z)};
        const Vec inverseRadii{1.0 / radii[0], 1.0 / radii[1], 1.0 / radii[2]};
        for (std::uint32_t t = first; t < first + count; ++t) {
            Vec corners[3];
            for (int c = 0; c < 3; ++c) {
                const auto corner = place.Corner(t, c);
                const Vec local = Rotate(-ox, -oy, -oz, ow,
                        Sub({corner.x, corner.y, corner.z}, center));
                corners[c] = {local.x * inverseRadii.x, local.y * inverseRadii.y,
                              local.z * inverseRadii.z};
            }
            best = fmin(best, UnitTriangleDistance(corners, radii));
        }
    }
    return best;
}

__device__ inline bool SlotPassed(const CudaCheckpointSlots &slots,
                                  std::uint32_t slot) {
    return slot / 32u < CudaCheckpointSlots::WordCount &&
            ((slots.words[slot / 32u] >> (slot % 32u)) & 1u) != 0u;
}

// How far the car's shapes reach from its body centre along a unit
// direction (support function of the ellipsoids; ForeverTAS's Reach).
__device__ inline double BodyReach(const ShapesOfCar &car,
                                   const GmQuat &rotation, Vec direction, const GmVec3 &carScale) {
    const Vec local = Rotate(-rotation.x, -rotation.y, -rotation.z, rotation.w, direction);
    double farthest = 0.0;
    for (std::uint32_t s = 0u; s < car.count; ++s) {
        const double *shape = car.shapes[s];
        const Vec inShape = Rotate(-shape[3], -shape[4], -shape[5], shape[6], local);
        const GmVec3 radiiScale = RadiiScale(carScale, car.round[s] != 0u);
        const Vec scaled{inShape.x * ForCarScale(shape[7], radiiScale.x), inShape.y * ForCarScale(shape[8], radiiScale.y),
                         inShape.z * ForCarScale(shape[9], radiiScale.z)};
        const Vec offset{ForCarScale(shape[0], carScale.x) - car.bodyCenter[0] * carScale.x,
                         ForCarScale(shape[1], carScale.y) - car.bodyCenter[1] * carScale.y,
                         ForCarScale(shape[2], carScale.z) - car.bodyCenter[2] * carScale.z};
        farthest = fmax(farthest, Dot(offset, local) + sqrt(Dot(scaled, scaled)));
    }
    return farthest;
}

// Around walls: the car's way to one trigger, never shorter than straight
// (ForeverTAS's DistanceSession::Observe).
__device__ inline double AroundDistance(const CudaSearchEvaluatorConfiguration &evaluator,
                                        const ShapesOfCar &car,
                                        std::uint32_t trigger, double straight,
                                        const Vec &p, const GmQuat &rotation, const GmVec3 &carScale) {
    const Vec body = Add(p, Rotate(rotation.x, rotation.y, rotation.z, rotation.w,
                                   {car.bodyCenter[0] * carScale.x, car.bodyCenter[1] * carScale.y,
                                    car.bodyCenter[2] * carScale.z}));
    const experimental::around_walls::Path path = experimental::around_walls::PathTo(
            evaluator.aroundWalls + evaluator.aroundWallsOffsets[trigger], body.x, body.y,
            body.z);
    // Near a trigger in plain sight, the exact distance.
    if (path.inSight && straight <= 4.0) return straight;
    // The path starts at the sphere; the body reaches farther towards
    // where it first bends (or the trigger).
    const Vec toward = Sub({path.via[0], path.via[1], path.via[2]}, body);
    const double span = sqrt(Dot(toward, toward));
    const double reach = span > 1e-9 ? BodyReach(car, rotation, Mul(toward, 1.0 / span), carScale)
                                     : car.bodyRadius;
    const double around = path.length - fmin(span, fmax(0.0, reach - car.bodyRadius));
    return fmax(straight, around);
}

// The closest the car is to the target's triggers: the slot's, or with any
// slot the checkpoints not taken yet this lap (all once every one is), each
// trigger's straight distance from straightTo; around walls from the body
// at p, but straight to a trigger that moves: the ways are found once.
template <typename StraightTo>
__device__ inline double NearestTrigger(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const ShapesOfCar &car,
        const CudaCheckpointSlots &passed,
        const Vec &p,
        const GmQuat &rotation,
        const GmVec3 &carScale,
        std::uint32_t blockClockMs,
        const StraightTo &straightTo) {
    const bool anySlot = evaluator.values[0] == 0.0 && evaluator.values[3] < 0.0;
    bool anyOpen = false;
    for (std::uint32_t i = 0u; i < evaluator.distanceTriggerCount; ++i) {
        const double slot = evaluator.distanceTriggers[i][0];
        anyOpen |= slot < 0.0 || !SlotPassed(passed, static_cast<std::uint32_t>(slot));
    }
    const auto straightOf = [&](std::uint32_t i) {
        const double slot = evaluator.distanceTriggers[i][0];
        if (anySlot && anyOpen && slot >= 0.0 && SlotPassed(passed, static_cast<std::uint32_t>(slot))) return 1e300;
        return straightTo(PlaceTrigger(evaluator, i, blockClockMs));
    };
    double best = 1e300;
    if (evaluator.aroundWalls == nullptr) {
        for (std::uint32_t i = 0u; i < evaluator.distanceTriggerCount; ++i) best = fmin(best, straightOf(i));
        return best;
    }
    // Around walls: straight-nearest first; the way around is never
    // shorter, so a trigger straight-farther than the best way so far is
    // not measured. Of many triggers, some at a time.
    constexpr std::uint32_t AtOnce = 32u;
    double straight[AtOnce];
    for (std::uint32_t first = 0u; first < evaluator.distanceTriggerCount; first += AtOnce) {
        const std::uint32_t left = evaluator.distanceTriggerCount - first;
        const std::uint32_t count = left < AtOnce ? left : AtOnce;
        for (std::uint32_t i = 0u; i < count; ++i) straight[i] = straightOf(first + i);
        for (;;) {
            std::uint32_t next = count;
            for (std::uint32_t i = 0u; i < count; ++i) {
                if (straight[i] < 1e300 && (next == count || straight[i] < straight[next])) next = i;
            }
            if (next == count || straight[next] >= best) break;
            best = fmin(best, evaluator.distanceTriggerMotions[first + next] != 0u
                                      ? straight[next]
                                      : AroundDistance(evaluator, car, first + next, straight[next], p, rotation, carScale));
            straight[next] = 1e300;
        }
    }
    return best;
}

// At the tick's end: the car's shapes car-local. Far from a trigger its box
// stands in.
__device__ inline double CarDistance(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const CudaCheckpointSlots &passed,
        const GmVec3 &position,
        const GmQuat &rotation,
        std::uint32_t carNumber,
        const GmVec3 &carScale,
        std::uint32_t blockClockMs) {
    const Vec p{position.x, position.y, position.z};
    const ShapesOfCar car = CarShapes(evaluator, carNumber);
    return NearestTrigger(evaluator, car, passed, p, rotation, carScale, blockClockMs, [&](const TriggerPlace &place) {
        const double coarse = place.BoxDistance(p.x, p.y, p.z) - car.radius * FarthestScale(carScale);
        return coarse > 4.0 ? coarse : TriggerDistance(car, place, p, rotation, carScale);
    });
}

// Checkpoints (and finishes) still to come before the target.
__device__ inline double EventsBeforeTarget(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const ReplayRaceProgress &progress) {
    const double perLap = static_cast<double>(progress.requiredCheckpointCount) + 1.0;
    const double target = (evaluator.values[2] - 1.0) * perLap +
            (evaluator.values[0] != 0.0
                     ? static_cast<double>(progress.requiredCheckpointCount)
                     : evaluator.values[1]);
    const double done = static_cast<double>(progress.completedLapCount) * perLap +
            static_cast<double>(progress.currentLapCheckpointCount);
    return fmax(target - done, 0.0);
}

}  // namespace distance_target

__device__ DeviceSample EvaluateState(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const CudaCandidatePhysicsState &state,
        const GmVec3 &previousPosition,
        const GmVec3 &previousVelocity,
        double previousTimeMs,
        double currentTimeMs,
        std::uint32_t stuntsScore,
        bool *reported,
        const double *checkDistance = nullptr) {
    DeviceSample result;
    result.timeMs = currentTimeMs;
    const GmVec3 &position = state.body.current.position;
    switch (evaluator.kind) {
    case CudaSearchEvaluatorKind::Velocity: {
        const GmVec3 &velocity = state.body.current.linearSpeed;
        const double x = velocity.x;
        const double y = velocity.y;
        const double z = velocity.z;
        const double speed = sqrt((x * x + y * y) + z * z);
        double ax = evaluator.values[0];
        double ay = evaluator.values[1];
        double az = evaluator.values[2];
        if ((evaluator.optionFlags & CudaSearchVelocityTowardsPoint) != 0u) {
            ax = evaluator.values[4] - static_cast<double>(position.x);
            ay = evaluator.values[5] - static_cast<double>(position.y);
            az = evaluator.values[6] - static_cast<double>(position.z);
            const double length = sqrt((ax * ax + ay * ay) + az * az);
            if (length <= 1e-12) {
                ax = 0.0;
                ay = 0.0;
                az = 0.0;
            } else {
                ax /= length;
                ay /= length;
                az /= length;
            }
        }
        double alignment = 1.0;
        if ((evaluator.optionFlags & 3u) != 0u) {
            alignment = speed <= 1e-12
                    ? 0.0
                    : (x * ax + y * ay + z * az) / speed;
            if (alignment < evaluator.values[3]) {
                return result;
            }
        }
        result.score = (evaluator.optionFlags & 1u) != 0u
                ? x * ax + y * ay + z * az
                : speed;
        result.detail0 = speed;
        result.detail1 = alignment;
        result.valid = true;
        break;
    }
    case CudaSearchEvaluatorKind::Point: {
        const double x = static_cast<double>(position.x) -
                evaluator.values[0];
        const double y = static_cast<double>(position.y) -
                evaluator.values[1];
        const double z = static_cast<double>(position.z) -
                evaluator.values[2];
        result.score = sqrt((x * x + y * y) + z * z);
        result.valid = true;
        break;
    }
    case CudaSearchEvaluatorKind::Pose: {
        const double x = static_cast<double>(position.x) -
                evaluator.values[0];
        const double y = static_cast<double>(position.y) -
                evaluator.values[1];
        const double z = static_cast<double>(position.z) -
                evaluator.values[2];
        const double positionError =
                sqrt((evaluator.values[8] * x * x +
                      evaluator.values[9] * y * y) +
                     evaluator.values[10] * z * z);
        // conjugate(target) * car, as a rotation vector in the target's
        // axes: x pitch, y yaw, z roll (pose_target_evaluator.cpp).
        const GmQuat &rotation = state.body.current.rotationQuat;
        const double tx = -evaluator.values[3];
        const double ty = -evaluator.values[4];
        const double tz = -evaluator.values[5];
        const double tw = evaluator.values[6];
        double rx = tw * rotation.x + tx * rotation.w + ty * rotation.z - tz * rotation.y;
        double ry = tw * rotation.y - tx * rotation.z + ty * rotation.w + tz * rotation.x;
        double rz = tw * rotation.z + tx * rotation.y - ty * rotation.x + tz * rotation.w;
        double rw = tw * rotation.w - tx * rotation.x - ty * rotation.y - tz * rotation.z;
        if (rw < 0.0) {
            rx = -rx;
            ry = -ry;
            rz = -rz;
            rw = -rw;
        }
        const double sine = sqrt((rx * rx + ry * ry) + rz * rz);
        double rotationError = 0.0;
        if (sine > 1e-12) {
            // In the order of pose_target_evaluator.cpp: another one rounds otherwise.
            const double angle = 2.0 * forevervalidator::experimental::SearchAtan2(sine, rw);
            rx = rx / sine * angle;
            ry = ry / sine * angle;
            rz = rz / sine * angle;
            rotationError = sqrt((evaluator.values[12] * rx * rx +
                                  evaluator.values[11] * ry * ry) +
                                 evaluator.values[13] * rz * rz);
        }
        result.score =
                (1.0 - evaluator.values[7]) * positionError +
                evaluator.values[7] * rotationError;
        namespace secondary = forevervalidator::experimental::pose_secondary;
        const auto mode = secondary::FromFlags(evaluator.optionFlags);
        if (secondary::Qualifies(mode, result.score, evaluator.values[14])) {
            const GmVec3 &velocity = state.body.current.linearSpeed;
            result.score = secondary::Rank(mode, secondary::Metric(
                    mode, currentTimeMs, {velocity.x, velocity.y, velocity.z}));
        }
        result.detail0 = positionError;
        result.detail1 = rotationError;
        result.valid = true;
        break;
    }
    case CudaSearchEvaluatorKind::VolumeEntry:
        if (*reported || ContainsVolume(evaluator, previousPosition)) {
            return result;
        } else {
            double fraction = 0.0;
            if (!SegmentEntry(
                        evaluator, previousPosition, position,
                        &fraction)) {
                return result;
            }
            *reported = true;
            result.timeMs = previousTimeMs +
                    fraction * (currentTimeMs - previousTimeMs);
            result.score = (evaluator.optionFlags & CudaSearchEntrySpeed) != 0u
                    ? EntrySpeed(previousVelocity,
                                 state.body.current.linearSpeed, fraction)
                    : result.timeMs;
            result.valid = true;
        }
        break;
    case CudaSearchEvaluatorKind::CustomVolumeEntry: {
        using namespace cuda::custom_volume;
        if (*reported || Contains(evaluator, Project(evaluator,
                    previousPosition.x, previousPosition.y, previousPosition.z))) {
            return result;
        }
        double fraction = 0.0;
        if (!cuda::custom_volume::SegmentEntry(evaluator,
                    previousPosition.x, previousPosition.y, previousPosition.z,
                    position.x, position.y, position.z, &fraction)) return result;
        *reported = true;
        result.timeMs = previousTimeMs + fraction * (currentTimeMs - previousTimeMs);
        result.score = (evaluator.optionFlags & CudaSearchEntrySpeed) != 0u
                ? EntrySpeed(previousVelocity, state.body.current.linearSpeed,
                             fraction)
                : result.timeMs;
        result.valid = true;
        break;
    }
    case CudaSearchEvaluatorKind::Distance: {
        // Reaching the target is handled with the checkpoint counters
        // before this; here only the closest distance so far counts:
        // measured at the tick's contact checks (checkDistance) when it
        // was, else at its end; below 0 overlapping without a touch the
        // game counted.
        const double distance = checkDistance != nullptr
                ? *checkDistance
                : distance_target::CarDistance(
                          evaluator, state.race.checkpointSlotsPassed, position,
                          state.body.current.rotationQuat, state.raceClips.car, state.raceClips.carScale,
                          state.raceClips.blockClockMs);
        // (no trigger face the car could meet from here: inside one)
        if (distance >= 1e300) return result;
        result.score = 1e12 +
                distance_target::EventsBeforeTarget(evaluator, state.race.progress) * 1e6 +
                distance;
        result.detail0 = distance;
        result.valid = true;
        break;
    }
    case CudaSearchEvaluatorKind::StuntPoints:
        result.score = static_cast<double>(stuntsScore);
        result.valid = true;
        break;
    case CudaSearchEvaluatorKind::FinishTime:
        if (*reported || !state.race.progress.raceCompleted) {
            return result;
        }
        *reported = true;
        result.timeMs =
                state.race.progress.lastPrepareTimeMs;
        result.score = result.timeMs;
        result.valid = true;
        break;
    case CudaSearchEvaluatorKind::ConditionTimeEarliest:
    case CudaSearchEvaluatorKind::ConditionTimeLatest:
        // Only reached once the search conditions hold; the first such tick
        // is the candidate's score.
        if (*reported) {
            return result;
        }
        *reported = true;
        result.timeMs = currentTimeMs;
        result.score = currentTimeMs;
        result.valid = true;
        break;
    }
    return result;
}

// What an attempt keeps of the Gates target from tick to tick lies where the
// held velocity's window does (no search has both): gate_entry::State, then
// the car's rotation before the tick (x y z w).
static_assert(sizeof(experimental::gate_entry::State) == 16u &&
              sizeof(experimental::VelocityHold::scores) >= 32u);

// Before every tick's step.
__device__ __forceinline__ void KeepRotationForGates(
        const GmQuat &rotation, experimental::VelocityHold &kept) {
    const float before[4] = {rotation.x, rotation.y, rotation.z, rotation.w};
    memcpy(kept.scores + 2, before, sizeof before);
}

// The Gates target on a tick that the conditions accept; *over: no later tick
// can give a better sample.
__device__ __noinline__ DeviceSample EvaluateGates(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const CudaCandidatePhysicsState &state,
        const GmVec3 &previousPosition,
        const GmVec3 &previousVelocity,
        double previousTimeMs,
        double currentTimeMs,
        bool raceCompleted,
        experimental::VelocityHold &kept,
        bool *over) {
    namespace gates = experimental::gate_entry;
    const gates::Settings settings{
            reinterpret_cast<const gates::Gate *>(evaluator.customVolumeVertices),
            evaluator.customVolumeVertexCount,
            (evaluator.optionFlags & 1u) != 0u,
            evaluator.values[0], evaluator.values[1]};
    gates::Car before{previousTimeMs,
                      previousPosition.x, previousPosition.y, previousPosition.z,
                      {previousVelocity.x, previousVelocity.y, previousVelocity.z}};
    memcpy(before.rotation, kept.scores + 2, sizeof before.rotation);
    const auto &body = state.body.current;
    gates::Car here{currentTimeMs,
                    body.position.x, body.position.y, body.position.z,
                    {body.linearSpeed.x, body.linearSpeed.y, body.linearSpeed.z},
                    {body.rotationQuat.x, body.rotationQuat.y,
                     body.rotationQuat.z, body.rotationQuat.w}};
    for (std::uint32_t wheel = 0u; wheel < cuda::facts::WheelCount(state.vehicle) && wheel < 4u; ++wheel) {
        here.wheels += state.vehicle.wheels.values[wheel].realTime.contactPresent ? 1u : 0u;
    }
    gates::State progress;
    memcpy(&progress, kept.scores, sizeof progress);
    DeviceSample result;
    result.valid = gates::Observe(settings, before, here, raceCompleted,
                                  progress, result.score, result.timeMs);
    memcpy(kept.scores, &progress, sizeof progress);
    *over = progress.complete != 0u;
    return result;
}

// The baseline's tick loop (TransferSimulationLoop's record) every
// `interval` ticks from the branch, one after the other: a candidate begins
// at the last one before its first change. And the slot each lane runs:
// neighbours in the order of their first changes, so that a warp's
// candidates begin, and end, at about the same tick.
struct BaselineSnapshots {
    const std::uint32_t *words = nullptr;
    std::uint32_t recordWords = 0u;
    std::uint32_t interval = 0u;
    std::uint32_t count = 0u;
    // No candidate begins past this tick.
    std::uint32_t lastTick = 0u;
    const std::uint32_t *startTicks = nullptr;
    const std::uint32_t *order = nullptr;
    // With scripts, what they had done by then: CudaRaceScriptState and the
    // memory, for each snapshot.
    const std::uint32_t *scripts = nullptr;
    std::uint32_t scriptWords = 0u;

    __device__ const std::uint32_t *ScriptsAt(std::uint32_t snapshot, const std::uint32_t *atBranch) const {
        return snapshot == 0u || scripts == nullptr ? atBranch : scripts + static_cast<std::size_t>(snapshot) * scriptWords;
    }
    // What the baseline's programs remembered at each (TemporalHistory and
    // the lines behind it; null: they remember nothing).
    const std::uint64_t *histories = nullptr;

    // Into a candidate's own place, of 'words' words.
    __device__ void CopyHistory(std::uint32_t snapshot, std::uint32_t words, void *to) const {
        const std::uint64_t *const from = histories + static_cast<std::size_t>(snapshot) * words;
        for (std::uint32_t i = 0u; i < words; ++i) static_cast<std::uint64_t *>(to)[i] = from[i];
    }
    __device__ std::uint32_t At(std::uint32_t slot) const {
        const std::uint32_t tick =
                startTicks[slot] < lastTick ? startTicks[slot] : lastTick;
        const std::uint32_t index = tick / interval;
        return index < count ? index : count - 1u;
    }
};

// Race counters captured before a tick.
struct CheckpointProgressBefore {
    std::uint32_t lapCheckpoints = 0u;
    std::uint32_t events = 0u;
    std::uint32_t laps = 0u;
    std::uint32_t finishes = 0u;
};

// The configured checkpoint or finish as a number among all that the race takes, from 1 on: each lap takes all its checkpoints and
// then the finish. 0: there is none such.
__device__ __forceinline__ std::uint64_t ConfiguredEvent(const CudaSearchEvaluatorConfiguration &evaluator, std::uint32_t required) {
    const double ordinal = evaluator.values[0] != 0.0 ? static_cast<double>(required) : evaluator.values[1];
    if (!(evaluator.values[2] >= 1.0) || !(ordinal >= 0.0) || ordinal > static_cast<double>(required) ||
        (evaluator.values[0] == 0.0 && ordinal == static_cast<double>(required))) {
        return 0u;
    }
    return (static_cast<std::uint64_t>(evaluator.values[2]) - 1u) * (static_cast<std::uint64_t>(required) + 1u) + static_cast<std::uint64_t>(ordinal) + 1u;
}
// ... if its map slot is asked for too (race::AwaitEvent); 0: not.
__device__ __forceinline__ std::uint32_t AwaitedEvent(const CudaSearchEvaluatorConfiguration &evaluator, std::uint32_t required) {
    if ((evaluator.kind != CudaSearchEvaluatorKind::CheckpointEvent && evaluator.kind != CudaSearchEvaluatorKind::Distance) ||
        evaluator.values[0] != 0.0 || evaluator.values[3] < 0.0) {
        return 0u;
    }
    const std::uint64_t event = ConfiguredEvent(evaluator, required);
    return event <= UINT32_MAX ? static_cast<std::uint32_t>(event) : 0u;
}

// Whether this tick accepted the configured checkpoint or finish: its number
// is among those taken in the tick, however many they were, and the slot of
// a checkpoint is what the race read when it took that one.
__device__ bool CheckpointEventAccepted(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const CudaCandidatePhysicsState &state,
        const CheckpointProgressBefore &before) {
    const ReplayRaceProgress &after = state.race.progress;
    if (after.totalCheckpointEventCount == before.events &&
        after.finishCount == before.finishes) {
        return false;
    }
    const bool finishTarget = evaluator.values[0] != 0.0;
    const bool anySlot = evaluator.values[3] < 0.0;
    const std::uint32_t slot =
            anySlot ? 0u : static_cast<std::uint32_t>(evaluator.values[3]);
    const std::uint64_t eventIndex =
            static_cast<std::uint64_t>(evaluator.values[4]) |
            (static_cast<std::uint64_t>(evaluator.values[5]) << 32u);
    const std::uint64_t event = ConfiguredEvent(evaluator, after.requiredCheckpointCount);
    if (event == 0u || (eventIndex != 0u && eventIndex != event)) return false;
    if (finishTarget && !anySlot && slot != after.requiredCheckpointCount) return false;
    // (the finish of a shortcut race is none of the counted ones)
    const bool shortcut =
            state.race.replayPlayMode ==
            static_cast<std::uint32_t>(EChallengePlayMode::Shortcut);
    if (finishTarget && shortcut) {
        return after.finishCount != before.finishes && evaluator.values[2] == static_cast<double>(before.laps) + 1.0;
    }
    if (event <= before.events || event > after.totalCheckpointEventCount) return false;
    return finishTarget || anySlot || cuda::race::AwaitedSlotWas(state.race, slot);
}

// Whether this tick reached the Distance target: its selectors are the
// CheckpointEvent ones.
__device__ bool DistanceTargetReached(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const CudaCandidatePhysicsState &state,
        const CheckpointProgressBefore &before) {
    return CheckpointEventAccepted(evaluator, state, before);
}

// The race time (ms) after whose tick no candidate can improve on the
// incumbent any more, for the targets whose samples only get worse with time
// (ForeverTAS's LatestImprovingTimeMs); infinity for the others. A tick at
// that time may still equal the incumbent's score with fewer inputs.
__device__ double LastImprovingTimeMs(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const DeviceSample &incumbent) {
    if (!incumbent.valid || FOREVERVALIDATOR_SEARCH_STOPS_EARLY == 0) {
        return INFINITY;
    }
    switch (evaluator.kind) {
    case CudaSearchEvaluatorKind::FinishTime:
        return incumbent.preciseFinish ? incumbent.timeMs : INFINITY;
    case CudaSearchEvaluatorKind::CheckpointEvent:
    case CudaSearchEvaluatorKind::ConditionTimeEarliest:
        return incumbent.score;
    case CudaSearchEvaluatorKind::Distance:
        // (from 1e12 on: the target not reached)
        return incumbent.score < 1e12 ? incumbent.score : INFINITY;
    case CudaSearchEvaluatorKind::GateEntry:
        // (above: the last gate not passed)
        return incumbent.score < experimental::gate_entry::kMissScoreBase
                ? incumbent.timeMs : INFINITY;
    case CudaSearchEvaluatorKind::VolumeEntry:
    case CudaSearchEvaluatorKind::CustomVolumeEntry:
        // (the tick after may enter at the very time this one ended)
        return (evaluator.optionFlags & CudaSearchEntrySpeed) == 0u
                ? floor(incumbent.score) + 1.0 : INFINITY;
    default:
        return INFINITY;
    }
}

__host__ __device__ bool MaximizesScore(
        CudaSearchEvaluatorKind kind, std::uint32_t optionFlags) {
    return kind == CudaSearchEvaluatorKind::Velocity ||
            kind == CudaSearchEvaluatorKind::StuntPoints ||
            kind == CudaSearchEvaluatorKind::ConditionTimeLatest ||
            ((kind == CudaSearchEvaluatorKind::VolumeEntry ||
              kind == CudaSearchEvaluatorKind::CustomVolumeEntry) &&
             (optionFlags & CudaSearchEntrySpeed) != 0u);
}

// Triangle t of the trigger's against a shape of these radii placed there.
__device__ __forceinline__ double PosedShapeDistance(
        const GmIso4 &world, const GmVec3 &size, const TriggerPlace &place,
        std::uint32_t t) {
    using namespace distance_target;
    const Vec axisX{world.rotation.basisX.x, world.rotation.basisX.y, world.rotation.basisX.z};
    const Vec axisY{world.rotation.basisY.x, world.rotation.basisY.y, world.rotation.basisY.z};
    const Vec axisZ{world.rotation.basisZ.x, world.rotation.basisZ.y, world.rotation.basisZ.z};
    const Vec centre{world.translation.x, world.translation.y, world.translation.z};
    const double radii[3] = {size.x, size.y, size.z};
    const Vec inverseRadii{1.0 / radii[0], 1.0 / radii[1], 1.0 / radii[2]};
    Vec corners[3];
    for (int c = 0; c < 3; ++c) {
        const auto corner = place.Corner(t, c);
        const Vec d = Sub({corner.x, corner.y, corner.z}, centre);
        corners[c] = {Dot(axisX, d) * inverseRadii.x, Dot(axisY, d) * inverseRadii.y,
                      Dot(axisZ, d) * inverseRadii.z};
    }
    return UnitTriangleDistance(corners, radii);
}

// The Distance target at a contact check (ForeverTAS's DistanceAtCheck):
// each of the car's collision shapes where this check placed it (the wheels
// by their suspension and steering), the body as the dynamics moved it for
// the way around walls.
__device__ __noinline__ double DistanceAtCheck(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const CudaPackedStaticConfigurationHeader *configuration,
        const CudaCheckpointSlots &passed,
        const CudaCandidatePhysicsState &candidate) {
    using namespace distance_target;
    const CudaVehicleCollisionShape *shapes =
            cuda::tuning::Section<CudaVehicleCollisionShape>(
                    configuration, configuration->collisionShapes);
    const GmIso4 body = cuda::collision::detail::BodyPose(candidate.body);
    const GmVec3 &position = candidate.body.current.position;
    const Vec p{position.x, position.y, position.z};
    const ShapesOfCar car = CarShapes(evaluator, candidate.raceClips.car);
    const auto placed = [&](std::uint32_t s) {
        return cuda::collision::detail::ShapeWorldPose(
                car.sources[s], shapes, candidate, body);
    };
    // (the configuration has the shapes as large as the car is now)
    const auto radiiOf = [&](std::uint32_t s) -> const GmVec3 & {
        return shapes[car.sources[s]].localBounds.halfExtents;
    };
    const GmVec3 &carScale = candidate.raceClips.carScale;
    return NearestTrigger(evaluator, car, passed, p, candidate.body.current.rotationQuat, carScale,
                          candidate.raceClips.blockClockMs, [&](const TriggerPlace &place) {
        double coarse = 1e300;
        for (std::uint32_t s = 0u; s < car.count; ++s) {
            const GmVec3 &c = placed(s).translation;
            const GmVec3 &size = radiiOf(s);
            coarse = fmin(coarse, place.BoxDistance(c.x, c.y, c.z) -
                                          fmax(fmax(size.x, size.y), size.z));
        }
        if (coarse > 4.0) return coarse;
        double best = 1e300;
        const std::uint32_t first = static_cast<std::uint32_t>(place.trigger[1]);
        const std::uint32_t count = static_cast<std::uint32_t>(place.trigger[2]);
        for (std::uint32_t s = 0u; s < car.count; ++s) {
            const GmIso4 world = placed(s);
            for (std::uint32_t t = first; t < first + count; ++t) {
                best = fmin(best, PosedShapeDistance(world, radiiOf(s), place, t));
            }
        }
        return best;
    });
}

// The Distance target's triggers in single precision, for telling from below
// how near the car can be to them: cards for games run double precision at
// 1/32 or 1/64 of their speed. Only what can still be nearer than `cutoff`,
// past which nothing changes, is measured in double precision, as before.
// Why the bounds hold. A shape is an ellipsoid (centre c, largest radius R);
// UnitTriangleDistance is, with q the triangle's point nearest in the shape's
// unit-sphere space and r its radii,
//   1e300                      behind the triangle's plane,
//   |q o r| (1 - 1 / |q|)      for |q| > 1,
//   at least -(1 - |q|) R      for |q| <= 1.
// The point of the track that q stands for is on the triangle, at |q o r| <=
// |q| R from c, so both are at least dist(c, triangle) - R; and that distance
// is at least the one to the triangle's plane, to its box and to the
// trigger's box.
struct DistanceTriggerBounds {
    float lower[3];
    float upper[3];
    // for what single precision rounds, in metres
    float room;
    std::int32_t slot;   // -1: a finish
    std::uint32_t first;
    std::uint32_t count;
    std::uint32_t trigger;   // the evaluator's
};
// Triggers near each other (TriggerGroups).
struct DistanceGroupBounds {
    float lower[3];
    float upper[3];
    float room;
    std::uint32_t first;
    std::uint32_t count;
};
struct DistanceTriangleBounds {
    float normal[3];   // (0: too thin to tell its sides)
    float offset;
    float lower[3];
    float upper[3];
};
// What follows it: its groups, all their triggers and the triangles.
struct DistanceBounds {
    std::uint32_t groupCount;
    std::uint32_t triggerCount;
    std::uint32_t triangleCount;
    std::uint32_t anySlot;

    __host__ __device__ const DistanceGroupBounds *Groups() const {
        return reinterpret_cast<const DistanceGroupBounds *>(this + 1);
    }
    __host__ __device__ const DistanceTriggerBounds *Triggers() const {
        return reinterpret_cast<const DistanceTriggerBounds *>(Groups() + groupCount);
    }
    __host__ __device__ const DistanceTriangleBounds *Triangles() const {
        return reinterpret_cast<const DistanceTriangleBounds *>(Triggers() + triggerCount);
    }
};

// Empty: triggers these bounds do not hold for (some move). They are then
// measured in double precision only. The evaluator points at tables of the
// host.
__host__ inline std::vector<unsigned char> BuildDistanceBounds(
        const CudaSearchEvaluatorConfiguration &evaluator) {
    if (FOREVERVALIDATOR_SEARCH_DISTANCE_BOUNDS == 0 ||
        evaluator.kind != CudaSearchEvaluatorKind::Distance ||
        evaluator.distanceTriggerCount == 0u) {
        return {};
    }
    DistanceBounds bounds{};
    const auto usual = [](double value) {
        return value > -1e5 && value < 1e5;
    };
    bounds.triggerCount = evaluator.distanceTriggerCount;
    bounds.anySlot =
            evaluator.values[0] == 0.0 && evaluator.values[3] < 0.0 ? 1u : 0u;
    const experimental::TriggerGroups grouped = experimental::TriggerGroups::Of(
            evaluator.distanceTriggers, 3u, bounds.triggerCount);
    bounds.groupCount = static_cast<std::uint32_t>(grouped.firsts.size() - 1u);
    std::vector<DistanceGroupBounds> groups(bounds.groupCount);
    std::vector<DistanceTriggerBounds> triggers(bounds.triggerCount);
    std::vector<DistanceTriangleBounds> triangles;
    for (std::uint32_t at = 0u; at < bounds.triggerCount; ++at) {
        const std::uint32_t i = grouped.order[at];
        const double *trigger = evaluator.distanceTriggers[i];
        if (evaluator.distanceTriggerMotions[i] != 0u) return {};
        for (int k = 0; k < 9; ++k) {
            if (!usual(trigger[k])) return {};
        }
        DistanceTriggerBounds &own = triggers[at];
        own.trigger = i;
        own.slot = trigger[0] < 0.0 ? -1 : static_cast<std::int32_t>(trigger[0]);
        own.first = static_cast<std::uint32_t>(trigger[1]);
        own.count = static_cast<std::uint32_t>(trigger[2]);
        double farthest = 0.0;
        for (int k = 0; k < 3; ++k) {
            own.lower[k] = static_cast<float>(trigger[3 + k]);
            own.upper[k] = static_cast<float>(trigger[6 + k]);
            farthest = std::fmax(farthest, std::fmax(std::fabs(trigger[3 + k]),
                                                     std::fabs(trigger[6 + k])));
        }
        own.room = static_cast<float>(2e-3 + 4e-6 * farthest);
        if (own.first + own.count > evaluator.distanceTriangleCount) return {};
        const std::uint32_t firstTriangle = own.first;
        own.first = static_cast<std::uint32_t>(triangles.size());
        for (std::uint32_t t = firstTriangle; t < firstTriangle + own.count; ++t) {
            const double *corners = evaluator.distanceTriangles[t];
            DistanceTriangleBounds &triangle = triangles.emplace_back();
            double sides[2][3];
            double longest = 0.0;
            for (int k = 0; k < 3; ++k) {
                const double a = corners[k];
                const double b = corners[3 + k];
                const double c = corners[6 + k];
                const double low = std::fmin(std::fmin(a, b), c);
                const double high = std::fmax(std::fmax(a, b), c);
                if (!(low >= trigger[3 + k] && high <= trigger[6 + k])) {
                    return {};
                }
                triangle.lower[k] = static_cast<float>(low);
                triangle.upper[k] = static_cast<float>(high);
                sides[0][k] = b - a;
                sides[1][k] = c - a;
                longest = std::fmax(longest, high - low);
            }
            const double normal[3] = {
                    sides[0][1] * sides[1][2] - sides[0][2] * sides[1][1],
                    sides[0][2] * sides[1][0] - sides[0][0] * sides[1][2],
                    sides[0][0] * sides[1][1] - sides[0][1] * sides[1][0]};
            const double length =
                    std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] +
                              normal[2] * normal[2]);
            // (a sliver's side is not sure in double precision either)
            for (int k = 0; k < 3; ++k) triangle.normal[k] = 0.0f;
            triangle.offset = 0.0f;
            if (length > 1e-6 &&
                length > 1e-6 * longest * longest * std::fmax(longest, 1.0)) {
                double offset = 0.0;
                for (int k = 0; k < 3; ++k) {
                    triangle.normal[k] = static_cast<float>(normal[k] / length);
                    offset += normal[k] / length * corners[k];
                }
                triangle.offset = static_cast<float>(offset);
            }
        }
    }
    for (std::uint32_t g = 0u; g < bounds.groupCount; ++g) {
        DistanceGroupBounds &group = groups[g];
        group.first = grouped.firsts[g];
        group.count = grouped.firsts[g + 1u] - group.first;
        for (int k = 0; k < 3; ++k) {
            group.lower[k] = INFINITY;
            group.upper[k] = -INFINITY;
        }
        for (std::uint32_t at = group.first; at < group.first + group.count; ++at) {
            for (int k = 0; k < 3; ++k) {
                group.lower[k] = std::fmin(group.lower[k], triggers[at].lower[k]);
                group.upper[k] = std::fmax(group.upper[k], triggers[at].upper[k]);
            }
            group.room = std::fmax(group.room, triggers[at].room);
        }
    }
    bounds.triangleCount = static_cast<std::uint32_t>(triangles.size());
    std::vector<unsigned char> packed(sizeof(bounds));
    std::memcpy(packed.data(), &bounds, sizeof(bounds));
    const auto append = [&](const auto &rows) {
        const auto *const bytes = reinterpret_cast<const unsigned char *>(rows.data());
        packed.insert(packed.end(), bytes, bytes + rows.size() * sizeof(rows[0]));
    };
    append(groups);
    append(triggers);
    append(triangles);
    return packed;
}

// From a box (of one point, or more) to another.
__device__ __forceinline__ float BoxGap(
        const float *lower, const float *upper,
        const float *otherLower, const float *otherUpper) {
    const float x = fmaxf(fmaxf(otherLower[0] - upper[0], lower[0] - otherUpper[0]), 0.0f);
    const float y = fmaxf(fmaxf(otherLower[1] - upper[1], lower[1] - otherUpper[1]), 0.0f);
    const float z = fmaxf(fmaxf(otherLower[2] - upper[2], lower[2] - otherUpper[2]), 0.0f);
    return sqrtf(x * x + y * y + z * z);
}

// Not below `value` once rounded.
__device__ __forceinline__ float RoundedUp(double value) {
    const float rounded = static_cast<float>(value < -1e6 ? -1e6 : value);
    return rounded + fabsf(rounded) * 1e-6f + 1e-6f;
}

// DistanceAtCheck where that is below `cutoff`, else a number not below it.
__device__ __noinline__ double DistanceAtCheckWithin(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const DistanceBounds &bounds,
        const CudaPackedStaticConfigurationHeader *configuration,
        const CudaCheckpointSlots &passed,
        const CudaCandidatePhysicsState &candidate,
        double cutoff) {
    using namespace distance_target;
    constexpr float Less = 1.0f - 1e-5f;
    constexpr float More = 1.0f + 1e-5f;
    const CudaVehicleCollisionShape *shapes =
            cuda::tuning::Section<CudaVehicleCollisionShape>(
                    configuration, configuration->collisionShapes);
    const GmIso4 body = cuda::collision::detail::BodyPose(candidate.body);
    const ShapesOfCar car = CarShapes(evaluator, candidate.raceClips.car);
    const GmVec3 &carScale = candidate.raceClips.carScale;
    const bool upright =
            carScale.x > 0.0f && carScale.y > 0.0f && carScale.z > 0.0f;
    float centers[CudaSearchMaximumDistanceShapes][3];
    float reach[CudaSearchMaximumDistanceShapes];
    float lower[3] = {INFINITY, INFINITY, INFINITY};
    float upper[3] = {-INFINITY, -INFINITY, -INFINITY};
    float farthest = 0.0f;
    for (std::uint32_t s = 0u; s < car.count; ++s) {
        const GmVec3 center = cuda::collision::detail::ShapeWorldPose(
                car.sources[s], shapes, candidate, body).translation;
        const GmVec3 &size = shapes[car.sources[s]].localBounds.halfExtents;
        centers[s][0] = center.x;
        centers[s][1] = center.y;
        centers[s][2] = center.z;
        for (std::uint32_t k = 0u; k < 3u; ++k) {
            lower[k] = fminf(lower[k], centers[s][k]);
            upper[k] = fmaxf(upper[k], centers[s][k]);
        }
        // (no bound for a shape as thin as that)
        reach[s] = size.x >= 1e-3f && size.y >= 1e-3f && size.z >= 1e-3f
                ? fmaxf(fmaxf(size.x, size.y), size.z) : INFINITY;
        farthest = fmaxf(farthest, reach[s]);
    }
    const DistanceTriggerBounds *const triggers = bounds.Triggers();
    const DistanceTriangleBounds *const triangles = bounds.Triangles();
    bool open = false;
    if (bounds.anySlot != 0u) {
        for (std::uint32_t i = 0u; i < bounds.triggerCount; ++i) {
            open = open || triggers[i].slot < 0 ||
                    !SlotPassed(passed, static_cast<std::uint32_t>(
                                                triggers[i].slot));
        }
    }

    double best = 1e300;
    float bound = RoundedUp(cutoff);
    // (one loop for groups and triggers: the threads measure together)
    std::uint32_t group = 0u;
    for (std::uint32_t i = 0u; i < bounds.triggerCount; ++i) {
        for (; group < bounds.groupCount && bounds.Groups()[group].first == i; ++group) {
            const DistanceGroupBounds &around = bounds.Groups()[group];
            if (bounds.groupCount == 1u ||
                BoxGap(lower, upper, around.lower, around.upper) * Less -
                                farthest - around.room < bound) {
                ++group;
                break;
            }
            i += around.count;
        }
        if (i == bounds.triggerCount) break;
        const DistanceTriggerBounds &trigger = triggers[i];
        if (open && trigger.slot >= 0 &&
            SlotPassed(passed, static_cast<std::uint32_t>(trigger.slot))) {
            continue;
        }
        const float room = trigger.room;
        if (BoxGap(lower, upper, trigger.lower, trigger.upper) * Less -
                    farthest - room >= bound) {
            continue;
        }
        // The nearest shape's centre to the trigger's box, less its radius.
        float least = INFINITY;
        float most = INFINITY;
        for (std::uint32_t s = 0u; s < car.count; ++s) {
            const float gap = BoxGap(centers[s], centers[s],
                                     trigger.lower, trigger.upper);
            least = fminf(least, gap * Less - reach[s] - room);
            most = reach[s] == INFINITY
                    ? most : fminf(most, gap * More - reach[s] + room);
        }
        if (least >= bound) continue;
        const TriggerPlace place{evaluator.distanceTriggers[trigger.trigger],
                                 evaluator.distanceTriangles, {}};
        const auto firstTriangle = static_cast<std::uint32_t>(place.trigger[1]);
        double straight = 1e300;
        for (std::uint32_t s = 0u; s < car.count; ++s) {
            if (BoxGap(centers[s], centers[s], trigger.lower, trigger.upper) *
                                Less - reach[s] - room > most) {
                continue;
            }
            const GmVec3 &size =
                    shapes[car.sources[s]].localBounds.halfExtents;
            straight = fmin(straight,
                            place.BoxDistance(centers[s][0], centers[s][1],
                                              centers[s][2]) -
                                    fmax(fmax(size.x, size.y), size.z));
        }
        if (!(straight > 4.0)) {
            straight = 1e300;
            const std::uint32_t pairs = trigger.count * car.count;
            // (INFINITY: surely behind the triangle)
            const auto atLeast = [&](std::uint32_t pair) {
                const std::uint32_t s = pair / trigger.count;
                const DistanceTriangleBounds &triangle =
                        triangles[trigger.first + pair - s * trigger.count];
                const float *c = centers[s];
                const float height = triangle.normal[0] * c[0] +
                        triangle.normal[1] * c[1] +
                        triangle.normal[2] * c[2] - triangle.offset;
                if (upright && height < -room && reach[s] != INFINITY) {
                    return INFINITY;
                }
                return fmaxf(fabsf(height),
                             BoxGap(c, c, triangle.lower, triangle.upper)) *
                        Less - reach[s] - room;
            };
            std::uint32_t nearest = 0u;
            float nearestLeast = INFINITY;
            for (std::uint32_t pair = 0u; pair < pairs; ++pair) {
                const float distance = atLeast(pair);
                if (distance < nearestLeast) {
                    nearestLeast = distance;
                    nearest = pair;
                }
            }
            float pairBound = bound;
            std::uint32_t pair = nearestLeast < pairBound ? nearest : pairs;
            // (the threads each look for their next pair, then measure)
            for (std::uint32_t next = 0u; pair < pairs;) {
                const std::uint32_t s = pair / trigger.count;
                const std::uint32_t t =
                        firstTriangle + pair - s * trigger.count;
                const GmIso4 world = cuda::collision::detail::ShapeWorldPose(
                        car.sources[s], shapes, candidate, body);
                const GmVec3 &size =
                        shapes[car.sources[s]].localBounds.halfExtents;
                straight = fmin(straight, PosedShapeDistance(world, size, place, t));
                pairBound = fminf(pairBound, RoundedUp(straight));
                for (pair = pairs; next < pairs; ++next) {
                    if (next != nearest && atLeast(next) < pairBound) {
                        pair = next++;
                        break;
                    }
                }
            }
        }
        if (!(straight < fmin(cutoff, best))) continue;
        // (the way around walls is never shorter than straight)
        best = fmin(best,
                    evaluator.aroundWalls == nullptr
                            ? straight
                            : AroundDistance(
                                      evaluator, car, trigger.trigger, straight,
                                      {candidate.body.current.position.x,
                                       candidate.body.current.position.y,
                                       candidate.body.current.position.z},
                                      candidate.body.current.rotationQuat,
                                      carScale));
        bound = fminf(bound, RoundedUp(best));
    }
    return best;
}

// How near the Distance target's measure must be at this tick's contact
// checks to change anything: nearer than the candidate has been, and better
// than the incumbent. (A tie with the incumbent is won by fewer inputs.)
__device__ double DistanceCutoff(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const CudaCandidatePhysicsState &state,
        const DeviceSample &localBest, const DeviceSample &incumbent) {
    const ReplayRaceProgress &progress = state.race.progress;
    const double events =
            distance_target::EventsBeforeTarget(evaluator, progress);
    // (a tick that takes a checkpoint or finishes a lap is measured at its
    // end, except where a lap has no checkpoint that must be taken)
    if (events != 0.0 &&
        (progress.requiredCheckpointCount == 0u ||
         state.race.replayPlayMode ==
                 static_cast<std::uint32_t>(EChallengePlayMode::Shortcut))) {
        return 1e300;
    }
    // (as EvaluateState's score; scores there are 1.2e-4 apart)
    const double before = 1e12 + events * 1e6;
    double cutoff = 1e300;
    if (localBest.valid) cutoff = localBest.score - before;
    if (incumbent.valid) {
        cutoff = fmin(cutoff, incumbent.score - before + 1e-3);
    }
    return cutoff;
}

// Between which numbers DistanceAtCheck is, in single precision: for telling
// one check from another. least: or no less than `limit`, where that is
// lower. most INFINITY: not known (then least is -INFINITY), or no trigger face
// that the car surely looks at.
struct DistanceBetween {
    float least, most;
};
__device__ __noinline__ DistanceBetween DistanceRoughlyAtCheck(
        const CudaSearchEvaluatorConfiguration &evaluator,
        const DistanceBounds &bounds,
        const CudaPackedStaticConfigurationHeader *configuration,
        const CudaCheckpointSlots &passed,
        const CudaCandidatePhysicsState &candidate,
        float limit) {
    using namespace distance_target;
    namespace metric = ::forevervalidator::experimental::car_trigger_distance;
    constexpr float Less = 1.0f - 1e-5f;
    constexpr float More = 1.0f + 1e-5f;
    // (not INFINITY: MSVC spells it as a double too large for a float, which no constant may be)
    constexpr float Endless = std::numeric_limits<float>::infinity();
    constexpr DistanceBetween Unknown{-Endless, Endless};
    const CudaVehicleCollisionShape *shapes =
            cuda::tuning::Section<CudaVehicleCollisionShape>(
                    configuration, configuration->collisionShapes);
    const GmIso4 body = cuda::collision::detail::BodyPose(candidate.body);
    const ShapesOfCar car = CarShapes(evaluator, candidate.raceClips.car);
    const GmVec3 &carScale = candidate.raceClips.carScale;
    if (!(carScale.x > 0.0f && carScale.y > 0.0f && carScale.z > 0.0f)) return Unknown;
    float centers[CudaSearchMaximumDistanceShapes][3];
    float reach[CudaSearchMaximumDistanceShapes];
    float lower[3] = {INFINITY, INFINITY, INFINITY};
    float upper[3] = {-INFINITY, -INFINITY, -INFINITY};
    float farthest = 0.0f;
    for (std::uint32_t s = 0u; s < car.count; ++s) {
        const GmVec3 center = cuda::collision::detail::ShapeWorldPose(
                car.sources[s], shapes, candidate, body).translation;
        const GmVec3 &size = shapes[car.sources[s]].localBounds.halfExtents;
        if (!(size.x >= 1e-3f && size.y >= 1e-3f && size.z >= 1e-3f)) return Unknown;
        centers[s][0] = center.x;
        centers[s][1] = center.y;
        centers[s][2] = center.z;
        for (std::uint32_t k = 0u; k < 3u; ++k) {
            lower[k] = fminf(lower[k], centers[s][k]);
            upper[k] = fmaxf(upper[k], centers[s][k]);
        }
        reach[s] = fmaxf(fmaxf(size.x, size.y), size.z);
        farthest = fmaxf(farthest, reach[s]);
    }
    const DistanceTriggerBounds *const triggers = bounds.Triggers();
    const DistanceTriangleBounds *const triangles = bounds.Triangles();
    bool open = false;
    if (bounds.anySlot != 0u) {
        for (std::uint32_t i = 0u; i < bounds.triggerCount; ++i) {
            open = open || triggers[i].slot < 0 ||
                    !SlotPassed(passed, static_cast<std::uint32_t>(
                                                triggers[i].slot));
        }
    }
    DistanceBetween found{limit, INFINITY};
    std::uint32_t group = 0u;
    for (std::uint32_t i = 0u; i < bounds.triggerCount; ++i) {
        const float bound = fminf(limit, found.most);
        for (; group < bounds.groupCount && bounds.Groups()[group].first == i; ++group) {
            const DistanceGroupBounds &around = bounds.Groups()[group];
            if (bounds.groupCount == 1u ||
                BoxGap(lower, upper, around.lower, around.upper) * Less -
                                farthest - around.room < bound) {
                ++group;
                break;
            }
            i += around.count;
        }
        if (i == bounds.triggerCount) break;
        const DistanceTriggerBounds &trigger = triggers[i];
        if (open && trigger.slot >= 0 &&
            SlotPassed(passed, static_cast<std::uint32_t>(trigger.slot))) {
            continue;
        }
        const float room = trigger.room;
        if (BoxGap(lower, upper, trigger.lower, trigger.upper) * Less -
                    farthest - room >= bound) {
            continue;
        }
        // Far from it, the way to its box counts.
        DistanceBetween box{INFINITY, INFINITY};
        for (std::uint32_t s = 0u; s < car.count; ++s) {
            const float gap = BoxGap(centers[s], centers[s],
                                     trigger.lower, trigger.upper);
            box.least = fminf(box.least, gap * Less - reach[s] - room);
            box.most = fminf(box.most, gap * More - reach[s] + room);
        }
        if (box.least >= bound) continue;
        if (box.least > 4.0f) {
            found.least = fminf(found.least, box.least);
            found.most = fminf(found.most, box.most);
            continue;
        }
        const CudaSearchRoughTrigger &small = evaluator.distanceRoughTriggers[trigger.trigger];
        if (box.most >= 4.0f || small.isRough == 0u) return Unknown;
        const auto firstTriangle = static_cast<std::uint32_t>(
                evaluator.distanceTriggers[trigger.trigger][1]);
        const std::uint32_t pairs = trigger.count * car.count;
        const auto next = [&](std::uint32_t pair) {   // (the threads each look for their next pair, then measure)
            for (; pair < pairs; ++pair) {
                const std::uint32_t s = pair / trigger.count;
                const DistanceTriangleBounds &triangle =
                        triangles[trigger.first + pair - s * trigger.count];
                const float *c = centers[s];
                const float height = triangle.normal[0] * c[0] +
                        triangle.normal[1] * c[1] +
                        triangle.normal[2] * c[2] - triangle.offset;
                if (height < -room) continue;   // (surely behind it)
                if (fmaxf(fabsf(height), BoxGap(c, c, triangle.lower, triangle.upper)) *
                                Less - reach[s] - room < fminf(limit, found.most)) {
                    break;
                }
            }
            return pair;
        };
        for (std::uint32_t pair = next(0u); pair < pairs; pair = next(pair + 1u)) {
            const std::uint32_t s = pair / trigger.count;
            const GmIso4 world = cuda::collision::detail::ShapeWorldPose(
                    car.sources[s], shapes, candidate, body);
            const GmVec3 &size = shapes[car.sources[s]].localBounds.halfExtents;
            const auto axis = [](const GmVec3 &of) -> metric::RoughVec { return {of.x, of.y, of.z}; };
            const metric::RoughShape shape = metric::MakeRoughShape(
                    {world.translation.x - small.place[0], world.translation.y - small.place[1],
                     world.translation.z - small.place[2]},
                    axis(world.rotation.basisX), axis(world.rotation.basisY),
                    axis(world.rotation.basisZ), axis(size));
            const float *const corners = evaluator.distanceRoughTriangles[
                    firstTriangle + pair - s * trigger.count];
            const metric::RoughDistance about = metric::MeasureRoughly(
                    shape, {corners[0], corners[1], corners[2]},
                    {corners[3], corners[4], corners[5]}, {corners[6], corners[7], corners[8]});
            if (about.isBehind) continue;
            if (!(about.error < 1.0f)) return Unknown;
            found.least = fminf(found.least, about.metres - about.error);
            if (about.isInFront) found.most = fminf(found.most, about.metres + about.error);
        }
    }
    return found;
}

// While a car drives towards its target nearly every check is its nearest so
// far, and the exact distance of all but the last of these is never asked for
// again. So the search core keeps where the car was at the nearest one, tells
// the next ones from it in single precision, and measures it once, when the
// attempt's best is wanted. Checks that are too close to tell are measured
// then and there: the best is the same one, with the same bits.
struct DistancePlace {
    GmVec3 position;
    GmQuat rotationQuat;
    GmMat3 rotation;
    float wheels[4];

    __device__ __forceinline__ void Take(const CudaCandidatePhysicsState &from) {
        position = from.body.current.position;
        rotationQuat = from.body.current.rotationQuat;
        rotation = from.body.current.rotation;
        for (std::uint32_t w = 0u; w < 4u; ++w) wheels[w] = from.vehicle.wheels.values[w].currentPose.translation.y;
    }
    __device__ __forceinline__ void Put(CudaCandidatePhysicsState &to) const {
        to.body.current.position = position;
        to.body.current.rotationQuat = rotationQuat;
        to.body.current.rotation = rotation;
        for (std::uint32_t w = 0u; w < 4u; ++w) to.vehicle.wheels.values[w].currentPose.translation.y = wheels[w];
    }
};
struct DistanceLater {
    bool there = false;
    bool known = false;   // the exact one is 'value'
    float least = 0.0f, most = 0.0f;
    double value = 0.0;
    std::uint32_t evaluationTick = 0u;
    std::int64_t timeMs = 0;
    DistancePlace place;
};
struct DistancesLater {
    DistanceLater kept;   // the attempt's best so far, better than its best sample
    DistanceLater here;   // the present tick's nearest, better than all of them
};

// The Distance target's nearest at each of a tick's contact checks, with the
// slots taken before the tick (the kernel measures at the tick's end
// instead when the tick takes one).
struct DistanceCheckObserver {
    const CudaSearchEvaluatorConfiguration *evaluator = nullptr;   // null: none
    const CudaPackedStaticConfigurationHeader *configuration = nullptr;
    const CudaCheckpointSlots *passed = nullptr;
    double *nearest = nullptr;
    std::uint32_t *checks = nullptr;
    // (null: every check in double precision)
    const DistanceBounds *bounds = nullptr;
    // From this on a distance changes nothing (DistanceCutoff).
    double cutoff = 1e300;

    __device__ void operator()(const CudaCandidatePhysicsState &candidate) const {
        if (evaluator == nullptr) return;
        ++*checks;
        if (bounds == nullptr) {
            *nearest = fmin(*nearest, DistanceAtCheck(*evaluator, configuration, *passed, candidate));
        } else if (cutoff > -1e6) {
            const double distance = DistanceAtCheckWithin(
                    *evaluator, *bounds, configuration, *passed, candidate,
                    fmin(cutoff, *nearest));
            if (distance < cutoff) *nearest = fmin(*nearest, distance);
        }
    }

    // The exact distance of a check that waited for it. place: where the car
    // is now, and will be again.
    __device__ double Settle(CudaCandidatePhysicsState &candidate, const DistanceLater &one) const {
        if (one.known) return one.value;
        DistancePlace now;
        now.Take(candidate);
        one.place.Put(candidate);
        const double distance = DistanceAtCheckWithin(
                *evaluator, *bounds, configuration, *passed, candidate,
                static_cast<double>(one.most) + 1.0);
        now.Put(candidate);
        return distance;
    }
    // operator(), with what can wait left for later.
    __device__ __noinline__ void Look(CudaCandidatePhysicsState &candidate, DistancesLater &later) const {
        ++*checks;
        if (!(cutoff > -1e6)) return;
        const auto limit = [&]() {   // (as DistanceCutoff has it from a sample)
            if (!later.kept.there || !later.kept.known) return cutoff;
            const double before = 1e12 + distance_target::EventsBeforeTarget(*evaluator, candidate.race.progress) * 1e6;
            return fmin(cutoff, (before + later.kept.value) - before);
        };
        const double nearestYet = fmin(limit(), *nearest);
        float most = nearestYet > 1e30 ? INFINITY : RoundedUp(nearestYet);
        float least = nearestYet > 1e30 ? INFINITY : -RoundedUp(-nearestYet);
        const auto include = [&](const DistanceLater &one) {
            if (!one.there || one.known) return;
            most = fminf(most, one.most);
            least = fminf(least, one.least);
        };
        include(later.kept);
        include(later.here);
        const DistanceBetween found = DistanceRoughlyAtCheck(
                *evaluator, *bounds, configuration, *passed, candidate, most);
        if (found.least >= most) return;
        // (scores are 1.2e-4 apart)
        if (found.most + fabsf(found.most) * 1e-6f + 5e-4f < least) {
            later.here.there = true;
            later.here.known = false;
            later.here.least = found.least;
            later.here.most = found.most;
            later.here.place.Take(candidate);
            return;
        }
        if (later.here.there) {
            *nearest = fmin(*nearest, Settle(candidate, later.here));
            later.here.there = false;
        } else if (later.kept.there && !later.kept.known && !(*nearest < static_cast<double>(later.kept.least))) {
            later.kept.value = Settle(candidate, later.kept);
            later.kept.known = true;
        }
        const double most2 = limit();
        const double distance = DistanceAtCheckWithin(
                *evaluator, *bounds, configuration, *passed, candidate,
                fmin(most2, *nearest));
        if (distance < most2) *nearest = fmin(*nearest, distance);
    }
};

__device__ inline bool SameSlots(const CudaCheckpointSlots &a, const CudaCheckpointSlots &b) {
    for (std::size_t word = 0u; word < CudaCheckpointSlots::WordCount; ++word) {
        if (a.words[word] != b.words[word]) return false;
    }
    return true;
}

#if !defined(FOREVERVALIDATOR_CUDA_SCRIPT_KERNELS) && !defined(FOREVERVALIDATOR_CUDA_CORE_KERNEL)
__global__ void SeedCandidateBestSamplesKernel(
        DeviceSample *candidateBestSamples,
        const DeviceSample *incumbent) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        DeviceSample seed = *incumbent;
        seed.logicalOrder = 0u;
        seed.candidateSlot = InvalidCandidateSlot;
        candidateBestSamples[0] = seed;
    }
}

// Each candidate's share of the tally, and whether it improves on the
// incumbent the batch began with. The ones that do not cannot improve on a
// later one either: only the others, few or none, are gone through in order.
__global__ void TallySearchBatchKernel(
        const DeviceSample *samples,
        const std::uint32_t *mutationCounts,
        const DeviceCandidateStatus *statuses,
        const bool *activeCandidates,
        std::uint32_t candidateCount,
        bool maximize,
        bool scripted,
        bool ordered,
        MoreScriptedRows rows,
        DeviceBatchTally *tally) {
    const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= candidateCount) return;
    if (statuses[slot] != DeviceCandidateStatus::Success) {
        if (statuses[slot] == DeviceCandidateStatus::ScriptMemoryExceeded) {
            atomicMax(&tally->scriptMemoryExceeded, 1u);
        }
        atomicMax(&tally->lastFailedSlot, slot + 1u);
    }
    if (activeCandidates[slot]) {
        atomicAdd(&tally->evaluatedCandidateCount, 1u);
    }
    if (mutationCounts[slot] != 0u) {
        atomicAdd(&tally->totalMutationCount,
                  static_cast<unsigned long long>(mutationCounts[slot]));
    }
    const DeviceSample &candidate = samples[slot + 1u];
    if (!candidate.valid) return;
    const DeviceSample &incumbent = samples[0];
    const bool improves = ordered
            ? ordered_search_admission::Improves(
                      candidate, incumbent, maximize, scripted, rows.Of(candidate), rows.Of(incumbent))
            : scripted
            ? StrictlyDominates(candidate, incumbent, rows.Of(candidate), rows.Of(incumbent))
            : StrictlyBetter(candidate, incumbent, maximize);
    if (improves) {
        atomicAdd(&tally->improvingCount, 1u);
        atomicMax(&tally->firstImprovingFromEnd, candidateCount - slot);
        atomicMax(&tally->lastImprovingSlot, slot + 1u);
    }
}

// What the host needs of each attempt that was run ahead (SearchAhead), a
// word each: the bits, and above them its count of mutations.
constexpr std::uint32_t SlotFailed = 1u, SlotNeedsScriptMemory = 2u, SlotActive = 4u, SlotImproves = 8u, SlotBits = 4u;
__global__ void TellSearchSlotsKernel(
        const DeviceSample *samples, const std::uint32_t *mutationCounts, const DeviceCandidateStatus *statuses,
        const bool *activeCandidates, std::uint32_t candidateCount, bool maximize, bool scripted, MoreScriptedRows rows, std::uint32_t *facts) {
    const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= candidateCount) return;
    std::uint32_t fact = mutationCounts[slot] << SlotBits;
    if (statuses[slot] != DeviceCandidateStatus::Success) fact |= SlotFailed;
    if (statuses[slot] == DeviceCandidateStatus::ScriptMemoryExceeded) fact |= SlotNeedsScriptMemory;
    if (activeCandidates[slot]) fact |= SlotActive;
    const DeviceSample &candidate = samples[slot + 1u];
    if (candidate.valid && (scripted ? StrictlyDominates(candidate, samples[0], rows.Of(candidate), rows.Of(samples[0])) : StrictlyBetter(candidate, samples[0], maximize))) fact |= SlotImproves;
    facts[slot] = fact;
}

// (as StrictlyBetter, between two valid ones)
__device__ __forceinline__ bool ScoredBetter(
        double score, std::uint32_t eventCount,
        double thanScore, std::uint32_t thanEventCount, bool maximize) {
    if (score != thanScore) {
        return maximize ? score > thanScore : score < thanScore;
    }
    return eventCount < thanEventCount;
}

// A block of ChunkSize threads finds its chunk's best: of equals the first.
__global__ void FindChunkBestsKernel(
        const DeviceSample *samples,
        std::uint32_t candidateCount,
        const DeviceBatchTally *tally,
        bool maximize,
        ChunkBest *chunks) {
    __shared__ double scores[ChunkSize];
    __shared__ std::uint32_t events[ChunkSize];
    __shared__ std::uint32_t slots[ChunkSize];
    if (tally->improvingCount == 0u) return;
    const std::uint32_t lane = threadIdx.x;
    const std::uint32_t slot = blockIdx.x * ChunkSize + lane;
    const bool improves = slot < candidateCount &&
            StrictlyBetter(samples[slot + 1u], samples[0], maximize);
    slots[lane] = improves ? slot : InvalidCandidateSlot;
    if (improves) {
        scores[lane] = samples[slot + 1u].score;
        events[lane] = samples[slot + 1u].eventCount;
    }
    for (std::uint32_t step = 1u; step < ChunkSize; step *= 2u) {
        __syncthreads();
        const std::uint32_t other = lane + step;
        if (lane % (2u * step) == 0u &&
            slots[other] != InvalidCandidateSlot &&
            (slots[lane] == InvalidCandidateSlot ||
             ScoredBetter(scores[other], events[other],
                          scores[lane], events[lane], maximize))) {
            scores[lane] = scores[other];
            events[lane] = events[other];
            slots[lane] = slots[other];
        }
    }
    if (lane == 0u) {
        ChunkBest best{};
        best.slot = slots[0];
        if (best.slot != InvalidCandidateSlot) {
            best.score = scores[0];
            best.eventCount = events[0];
        }
        chunks[blockIdx.x] = best;
    }
}

// One block: the winner, and how often the best changes on the way through
// the batch. Only chunks with something better than the best so far are
// looked into, and those are few.
__global__ void SelectWinnerKernel(
        const DeviceSample *samples,
        std::uint32_t candidateCount,
        const ChunkBest *chunks,
        bool maximize,
        DeviceBatchTally *tally,
        DeviceSample *winner) {
    __shared__ double scores[ChunkSize];
    __shared__ std::uint32_t events[ChunkSize];
    __shared__ bool ahead[ChunkSize];
    __shared__ double bestScore;
    __shared__ std::uint32_t bestEvents;
    __shared__ std::uint32_t bestSlot;
    __shared__ std::uint32_t changes;
    __shared__ bool known;
    const std::uint32_t lane = threadIdx.x;
    if (tally->improvingCount == 0u) {
        if (lane == 0u) *winner = samples[0];
        return;
    }
    if (lane == 0u) {
        known = samples[0].valid;
        bestScore = samples[0].score;
        bestEvents = samples[0].eventCount;
        bestSlot = InvalidCandidateSlot;
        changes = 0u;
    }
    const std::uint32_t end = (tally->lastImprovingSlot - 1u) / ChunkSize + 1u;
    for (std::uint32_t group =
                 (candidateCount - tally->firstImprovingFromEnd) / ChunkSize;
         group < end; group += ChunkSize) {
        const std::uint32_t own = group + lane;
        ChunkBest chunk{};
        chunk.slot = InvalidCandidateSlot;
        if (own < end) chunk = chunks[own];
        std::uint32_t from = 0u;
        for (;;) {
            __syncthreads();
            ahead[lane] = lane >= from &&
                    chunk.slot != InvalidCandidateSlot &&
                    (!known || ScoredBetter(chunk.score, chunk.eventCount,
                                            bestScore, bestEvents, maximize));
            __syncthreads();
            std::uint32_t picked = from;
            while (picked < ChunkSize && !ahead[picked]) ++picked;
            __syncthreads();
            if (picked == ChunkSize) break;
            const std::uint32_t first = (group + picked) * ChunkSize;
            const std::uint32_t slot = first + lane;
            const bool there = slot < candidateCount && samples[slot + 1u].valid;
            ahead[lane] = there;
            if (there) {
                scores[lane] = samples[slot + 1u].score;
                events[lane] = samples[slot + 1u].eventCount;
            }
            __syncthreads();
            if (lane == 0u) {
                for (std::uint32_t index = 0u; index < ChunkSize; ++index) {
                    if (ahead[index] &&
                        (!known || ScoredBetter(scores[index], events[index],
                                                bestScore, bestEvents,
                                                maximize))) {
                        known = true;
                        bestScore = scores[index];
                        bestEvents = events[index];
                        bestSlot = first + index;
                        ++changes;
                    }
                }
            }
            from = picked + 1u;
        }
    }
    if (lane == 0u) {
        *winner = samples[bestSlot == InvalidCandidateSlot
                                  ? 0u : bestSlot + 1u];
        tally->improvements = changes;
    }
}

constexpr std::uint32_t DominanceChunk = 256u;
// One block looks for the next attempt that dominates the best so far, a
// chunk at a time (one thread took 0.44 us an attempt, 115 ms for 262,144).
__global__ void SelectScriptedWinnerKernel(
        const DeviceSample *samples,
        std::uint32_t candidateCount,
        MoreScriptedRows rows,
        DeviceBatchTally *tally,
        DeviceSample *winner) {
    __shared__ bool ahead[DominanceChunk];
    const std::uint32_t lane = threadIdx.x;
    if (tally->improvingCount == 0u) {
        if (lane == 0u) *winner = samples[0];
        return;
    }
    std::uint32_t best = 0u, changes = 0u;   // (the same in all threads)
    const std::uint32_t end = tally->lastImprovingSlot;
    for (std::uint32_t group =
                 candidateCount - tally->firstImprovingFromEnd;
         group < end; group += DominanceChunk) {
        const std::uint32_t own = group + lane;
        std::uint32_t from = 0u;
        for (;;) {
            __syncthreads();
            ahead[lane] = lane >= from && own < end &&
                    StrictlyDominates(samples[own + 1u], samples[best], rows.Of(samples[own + 1u]), rows.Of(samples[best]));
            __syncthreads();
            std::uint32_t picked = from;
            while (picked < DominanceChunk && !ahead[picked]) ++picked;
            if (picked == DominanceChunk) break;
            best = group + picked + 1u;
            ++changes;
            from = picked + 1u;
        }
    }
    __syncthreads();
    if (lane == 0u) {
        *winner = samples[best];
        tally->improvements = changes;
    }
}

// Score all lanes against the frozen reference but publish only the first
// real improvement. The caller must rejudge the suffix with the new reference.
__global__ void SelectOrderedWinnerKernel(
        const DeviceSample *samples, std::uint32_t candidateCount,
        const DeviceBatchTally *tally, DeviceSample *winner) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    *winner = samples[
            tally->improvingCount == 0u
                    ? 0u
                    : candidateCount - tally->firstImprovingFromEnd + 1u];
}

// The order of a batch's candidates (BaselineSnapshots::order): by the
// snapshots they begin at, and those that begin at the same one by how far
// aside of the baseline their own steering takes them soon after. The 32
// neighbours that run in step then stay near each other for longer and meet
// the same ground; it changes no result. Those without a change come last.
struct StartKeys {
    static constexpr std::uint32_t MostBins = 16384u;
    static constexpr std::uint32_t MostSteps = 256u;
    // So long after the start the steering is followed, in ms: a change made
    // earlier turns the car for longer, and counts by the time left.
    static constexpr float Followed = 1500.0f;

    BaselineSnapshots snapshots;
    std::uint32_t steps = 1u;   // of steering, for each snapshot
    std::uint32_t tickDurationMs = 0u;
    const DeviceControlState *boundaryControls = nullptr;
    const CudaSearchInputEvent *baselineInputs = nullptr;
    std::uint32_t baselineInputCount = 0u;

    // (the last bin: no change)
    __host__ __device__ std::uint32_t Bins() const {
        return snapshots.count * steps + 1u;
    }
    static std::uint32_t Steps(std::uint32_t snapshots) {
        std::uint32_t steps = 1u;
        while (FOREVERVALIDATOR_SEARCH_ORDERS_BY_STEERING != 0 &&
               steps < MostSteps && 2u * steps * snapshots < MostBins) {
            steps *= 2u;
        }
        return steps;
    }

    // The steering over that time, each moment's times what is left of it.
    template <typename Next>
    __device__ float Aside(float from, Next &&next) const {
        DeviceControlState controls = *boundaryControls;
        const float end = from + Followed;
        float at = from;
        float sum = 0.0f;
        const auto until = [&](float time) {
            if (!(time > at)) return;
            sum += ControlsFromState(controls).steering * (time - at) *
                    (end - 0.5f * (time + at));
            at = time;
        };
        CudaSearchInputEvent event{};
        while (next(&event)) {
            const float time = static_cast<float>(event.timeMs);
            if (time >= end) break;
            until(time);
            ApplyControlEvent(controls, event);
        }
        until(end);
        return sum;
    }

    __device__ std::uint32_t Key(std::uint32_t slot, bool active,
                                 CandidateInputCursor &inputs) const {
        if (!active) return snapshots.count * steps;
        const std::uint32_t snapshot = snapshots.At(slot);
        if (steps == 1u) return snapshot;
        const float from = static_cast<float>(
                snapshot * snapshots.interval * tickDurationMs);
        std::uint32_t index = 0u;
        const float baseline = Aside(from, [&](CudaSearchInputEvent *event) {
            if (index >= baselineInputCount) return false;
            *event = baselineInputs[index++];
            return true;
        });
        const float own = Aside(from, [&](CudaSearchInputEvent *event) {
            return inputs.Next(event);
        });
        // (finer for small differences: most are)
        const float most = Followed * Followed;
        const float share = fminf(fabsf(own - baseline) / most, 1.0f);
        const float half = 0.5f * static_cast<float>(steps);
        const float step = half +
                (own < baseline ? -sqrtf(share) : sqrtf(share)) *
                        (half - 1.0f);
        const std::uint32_t whole = step > 0.0f
                ? static_cast<std::uint32_t>(step) : 0u;
        return snapshot * steps + (whole < steps ? whole : steps - 1u);
    }
};

#include "simulation/backends/cuda/cuda_alike_candidates.cuh"

__global__ void CountStartsKernel(
        StartKeys starts,
        const bool *activeCandidates,
        std::uint32_t candidateCount,
        const CudaSearchInputEvent *candidateEvents,
        std::uint32_t eventCapacity,
        const std::int32_t *candidateInputValues,
        const std::uint32_t *compactInputOffsets,
        bool compactRandomSteeringPipeline,
        bool compactEditPipeline,
        bool sparseMutationPipeline,
        cuda::candidate_events::CoalescedEditStorage candidateEdits,
        sparse_events::Storage sparseCandidateEvents,
        const std::uint32_t *eventCounts,
        std::uint32_t *keys,
        std::uint32_t *counts,
        std::uint32_t firstSlot) {
    const std::uint32_t slot = firstSlot + blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= candidateCount) return;
    CandidateInputCursor inputs(
            starts.baselineInputs, starts.baselineInputCount,
            candidateEvents == nullptr
                    ? nullptr
                    : candidateEvents +
                              static_cast<std::uint64_t>(slot) * eventCapacity,
            candidateInputValues, compactInputOffsets,
            compactRandomSteeringPipeline, compactEditPipeline,
            sparseMutationPipeline, candidateEdits, sparseCandidateEvents,
            eventCounts[slot], slot, candidateCount);
    const std::uint32_t key =
            starts.Key(slot, activeCandidates[slot], inputs);
    keys[slot] = key;
    atomicAdd(counts + key, 1u);
}

// One block: how many are in front of each bin.
constexpr std::uint32_t SumBlockSize = 32u;
__global__ void SumStartsKernel(
        std::uint32_t *counts, std::uint32_t countCount) {
    __shared__ std::uint32_t sums[SumBlockSize];
    const std::uint32_t each = (countCount + SumBlockSize - 1u) / SumBlockSize;
    const std::uint32_t begin = threadIdx.x * each;
    const std::uint32_t end =
            begin + each < countCount ? begin + each : countCount;
    std::uint32_t sum = 0u;
    for (std::uint32_t index = begin; index < end; ++index) {
        sum += counts[index];
    }
    sums[threadIdx.x] = sum;
    __syncthreads();
    std::uint32_t before = 0u;
    for (std::uint32_t lane = 0u; lane < threadIdx.x; ++lane) {
        before += sums[lane];
    }
    for (std::uint32_t index = begin; index < end; ++index) {
        const std::uint32_t own = counts[index];
        counts[index] = before;
        before += own;
    }
}

__global__ void PlaceStartsKernel(
        const std::uint32_t *keys,
        std::uint32_t candidateCount,
        std::uint32_t *places,
        std::uint32_t *order,
        std::uint32_t firstSlot) {
    const std::uint32_t slot = firstSlot + blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= candidateCount) return;
    order[atomicAdd(places + keys[slot], 1u)] = slot;
}

__device__ __forceinline__ void GenerateSearchCandidate(
        const std::uint32_t slot,
        const std::uint32_t worker,
        const std::uint32_t workers,
        const std::uint32_t firstStep,
        const std::uint32_t endStep,
        const CudaSearchInputEvent *baselineInputs,
        std::uint32_t baselineInputCount,
        std::uint32_t immutableTailInputCount,
        const CudaSearchModifierConfiguration *modifiers,
        std::uint32_t modifierCount,
        const CudaSearchMutationSegment *segments,
        std::uint32_t segmentCount,
        std::uint32_t changedSegmentCount,
        const double *smoothWeights,
        const DeviceControlState *mutableBoundaryControls,
        std::uint32_t tickDurationMs,
        std::uint64_t firstCandidateId,
        std::uint32_t candidateCount,
        bool baseline,
        bool legacyMutationPipeline,
        bool baselineInputsCanonical,
        bool compactRandomSteeringPipeline,
        bool compactEditPipeline,
        bool sparseMutationPipeline,
        bool directDeletionPipeline,
        bool directExistingEventPipeline,
        std::uint32_t eventCapacity,
        const std::uint32_t *compactInputIndices,
        std::uint32_t compactInputCount,
        std::int32_t *candidateInputValues,
        DeviceSample *candidateBestSamples,
        std::uint32_t *randomStateWords,
        CudaSearchInputEvent *candidateEvents,
        CudaSearchInputEvent *temporaryEvents,
        CudaSearchInputEvent *passBaselineEvents,
        std::uint32_t *eligibleIndices,
        const std::uint32_t *sharedEligibleIndices,
        std::uint32_t sharedEligibleCount,
        cuda::candidate_events::CoalescedEditStorage candidateEdits,
        sparse_events::Storage sparseCandidateEvents,
        std::uint32_t *eventCounts,
        std::uint32_t *mutationCounts,
        DeviceCandidateStatus *statuses,
        bool *activeCandidates,
        std::uint32_t *startTicks,
        const std::uint32_t *cancellation) {
    // (what an earlier launch has begun: its counts are kept in the slot's)
    const bool goesOn = sparseMutationPipeline && firstStep != 0u;
    if (goesOn && statuses[slot] != DeviceCandidateStatus::Success) {
        return;
    }
    // (0 as long as the pipeline does not tell)
    startTicks[slot] = 0u;
    FirstChange firstChange;
    const std::uint64_t candidateId = firstCandidateId + slot;
    CudaSearchInputEvent *events =
            candidateEvents == nullptr
            ? nullptr
            : candidateEvents +
                      static_cast<std::uint64_t>(slot) * eventCapacity;
    CudaSearchInputEvent *temporary =
            temporaryEvents == nullptr
            ? nullptr
            : temporaryEvents +
                      static_cast<std::uint64_t>(slot) * eventCapacity;
    CudaSearchInputEvent *passBaseline =
            passBaselineEvents == nullptr
            ? nullptr
            : passBaselineEvents +
                      static_cast<std::uint64_t>(slot) * eventCapacity;
    std::uint32_t *eligible =
            eligibleIndices == nullptr
            ? nullptr
            : eligibleIndices +
                      static_cast<std::uint64_t>(sparseMutationPipeline ? worker : slot) * eventCapacity;
    DeviceMt19937 random(randomStateWords, worker, workers);
    std::uint32_t eventCount = baselineInputCount;
    sparse_events::Candidate sparseCandidate(
            baselineInputs, baselineInputCount,
            sparseCandidateEvents, slot,
            goesOn ? eventCounts[slot] : 0u,
            goesOn ? mutationCounts[slot] : 0u);
    const bool fusedSparseRandomInitialization =
            sparseMutationPipeline && !goesOn && !baseline &&
            segmentCount == 0u && modifierCount != 0u &&
            modifiers[0].kind ==
                    CudaSearchModifierKind::RandomSteering;
    if (sparseMutationPipeline && !goesOn &&
        !fusedSparseRandomInitialization) {
        sparseCandidate.Initialize();
    }
    if (compactRandomSteeringPipeline) {
        for (std::uint32_t index = 0u;
             index < compactInputCount; ++index) {
            candidateInputValues[
                    static_cast<std::uint64_t>(index) *
                            candidateCount +
                    slot] =
                    baselineInputs[compactInputIndices[index]].value;
        }
    } else if (events != nullptr) {
        for (std::uint32_t index = 0u;
             index < baselineInputCount; ++index) {
            events[index] = baselineInputs[index];
        }
    }
    if (compactEditPipeline &&
        (directDeletionPipeline ||
         directExistingEventPipeline)) {
        candidateEdits.counts[slot] = 0u;
        candidateEdits.erasedCounts[slot] = 0u;
    }
    statuses[slot] = DeviceCandidateStatus::Success;
    candidateBestSamples[slot + 1u] = {};
    if (*reinterpret_cast<volatile const std::uint32_t *>(
                cancellation) != 0u) {
        statuses[slot] = DeviceCandidateStatus::Cancelled;
        activeCandidates[slot] = false;
        eventCounts[slot] = eventCount;
        mutationCounts[slot] = 0u;
        return;
    }
    if ((compactRandomSteeringPipeline || compactEditPipeline ||
         sparseMutationPipeline) &&
        baseline) {
        eventCounts[slot] = baselineInputCount;
        mutationCounts[slot] = 0u;
        activeCandidates[slot] = true;
        return;
    }
    if (!baseline) {
        if (compactRandomSteeringPipeline) {
            for (std::uint32_t pass = 0u;
                 pass < modifierCount; ++pass) {
                const CudaSearchModifierConfiguration modifier =
                        modifiers[pass];
                random.Seed(
                        modifier.window.seed, candidateId, pass);
                for (std::uint32_t compactIndex = 0u;
                     compactIndex < compactInputCount;
                     ++compactIndex) {
                    const CudaSearchInputEvent &input =
                            baselineInputs[
                                    compactInputIndices[compactIndex]];
                    if (input.timeMs <
                                    modifier.window.minimumTimeMs ||
                        input.timeMs >
                                    modifier.window.maximumTimeMs) {
                        continue;
                    }
                    std::int32_t value =
                            random.UniformS32(
                                    -65536, 65536);
                    std::int32_t &compactValue =
                            candidateInputValues[
                                    static_cast<std::uint64_t>(
                                            compactIndex) *
                                            candidateCount +
                                    slot];
                    if (value == compactValue) {
                        value = value == 65536 ? -65536 : 65536;
                    }
                    compactValue = value;
                }
            }
            std::uint32_t mutationCount = 0u;
            for (std::uint32_t index = 0u;
                 index < compactInputCount; ++index) {
                if (candidateInputValues[
                            static_cast<std::uint64_t>(index) *
                                    candidateCount +
                            slot] !=
                    baselineInputs[compactInputIndices[index]].value) {
                    firstChange.At(baselineInputs[
                            compactInputIndices[index]].timeMs);
                    ++mutationCount;
                }
            }
            startTicks[slot] = firstChange.Tick(tickDurationMs);
            eventCounts[slot] = baselineInputCount;
            mutationCounts[slot] = mutationCount;
            activeCandidates[slot] = mutationCount != 0u;
            return;
        }
        if (sparseMutationPipeline) {
            const auto full = [&](std::uint32_t events) {
                statuses[slot] = DeviceCandidateStatus::CapacityExceeded;
                activeCandidates[slot] = false;
                eventCounts[slot] = events;
                mutationCounts[slot] = 0u;
            };
            const auto movesPlaces = [](const CudaSearchModifierConfiguration
                                                &modifier) {
                return (modifier.kind ==
                                CudaSearchModifierKind::ExistingEvent &&
                        modifier.timeParameterMs != 0) ||
                        modifier.kind ==
                                CudaSearchModifierKind::SmoothSteering ||
                        modifier.kind ==
                                CudaSearchModifierKind::InputInsertion ||
                        modifier.kind ==
                                CudaSearchModifierKind::InputDeletion;
            };
            // A step is a pass, in each of the segments that change.
            const std::uint32_t steps = modifierCount *
                    (segmentCount == 0u ? 1u : changedSegmentCount);
            const cuda_search_detail::SegmentSelection selection{
                    candidateId ^
                            (static_cast<std::uint64_t>(
                                     modifiers[0].window.seed)
                             << 32u),
                    segmentCount, changedSegmentCount};
            // Every event is at its baseline's place still.
            bool identityReferences = firstStep < modifierCount;
            for (std::uint32_t pass = 0u;
                 identityReferences && pass < firstStep; ++pass) {
                identityReferences = !movesPlaces(modifiers[pass]);
            }
            std::uint32_t step = firstStep;
            if (fusedSparseRandomInitialization) {
                const CudaSearchModifierConfiguration modifier =
                        modifiers[0];
                random.Seed(
                        modifier.window.seed, candidateId, 0u);
                sparseCandidate.BeginInitialize();
                for (std::uint32_t index = 0u;
                     index < baselineInputCount; ++index) {
                    CudaSearchInputEvent event =
                            baselineInputs[index];
                    if (event.timeMs <
                                    modifier.window.minimumTimeMs ||
                        event.timeMs >
                                    modifier.window.maximumTimeMs ||
                        event.action != 4u || !IsAnalog(event)) {
                        sparseCandidate.InitializeBaselineAt(index);
                        continue;
                    }
                    std::int32_t value =
                            random.UniformS32(-65536, 65536);
                    if (value == event.value) {
                        value = value == 65536 ? -65536 : 65536;
                    }
                    event.value = value;
                    if (!sparseCandidate.InitializeEditAt(
                                index, event)) {
                        full(baselineInputCount);
                        return;
                    }
                }
                step = 1u;
            }
            std::uint32_t segmentIndex = 0u;
            for (std::uint32_t begun = step;
                 step < steps && step < endStep; ++step) {
                const std::uint32_t pass = step % modifierCount;
                CudaSearchModifierConfiguration modifier = modifiers[pass];
                bool applies = true;
                if (segmentCount != 0u) {
                    if (pass == 0u || step == begun) {
                        segmentIndex = selection.Place(step / modifierCount);
                    }
                    const CudaSearchMutationSegment segment =
                            segments[segmentIndex];
                    modifier.window.minimumTimeMs =
                            max(modifier.window.minimumTimeMs,
                                segment.minimumTimeMs);
                    modifier.window.maximumTimeMs =
                            min(modifier.window.maximumTimeMs,
                                segment.maximumTimeMs);
                    applies = modifier.window.minimumTimeMs <=
                            modifier.window.maximumTimeMs;
                }
                if (applies) {
                    if (!ApplySparseModifier(
                                modifier, pass + segmentIndex * modifierCount,
                                candidateId, random, tickDurationMs,
                                *mutableBoundaryControls,
                                &sparseCandidate, eligible,
                                sharedEligibleIndices,
                                sharedEligibleCount,
                                identityReferences, smoothWeights)) {
                        full(sparseCandidate.Count());
                        return;
                    }
                    if (movesPlaces(modifier)) {
                        identityReferences = false;
                    }
                }
                if (segmentCount == 0u || pass + 1u != modifierCount) {
                    continue;
                }
                const std::int64_t end = segments[segmentIndex].maximumTimeMs;
                if (selection.Contains(segments, end + tickDurationMs)) {
                    continue;
                }
                CudaSearchInputEvent
                        restored[cuda_search_detail::MostRestoredControls];
                const std::uint32_t restoredCount =
                        cuda_search_detail::SegmentControlsToRestore(
                                baselineInputs, baselineInputCount,
                                [&](std::uint32_t index) {
                                    return sparseCandidate.EventAt(index);
                                },
                                sparseCandidate.Count(),
                                *mutableBoundaryControls, end, tickDurationMs,
                                restored);
                for (std::uint32_t index = 0u; index < restoredCount;
                     ++index) {
                    identityReferences = false;
                    restored[index].value =
                            cuda::candidate_events::SaturateValue(
                                    restored[index]);
                    if (!sparseCandidate.UpsertCanonical(restored[index])) {
                        full(sparseCandidate.Count());
                        return;
                    }
                }
            }
            if (endStep < steps) {
                eventCounts[slot] = sparseCandidate.Count();
                mutationCounts[slot] = sparseCandidate.EditCount();
                return;
            }
            eventCount = sparseCandidate.Count();
            std::uint32_t mutationCount =
                    SparseEffectiveChangeCount(
                            baselineInputs, baselineInputCount,
                            sparseCandidate, &firstChange);
            startTicks[slot] = firstChange.Tick(tickDurationMs);
            if (eventCount != baselineInputCount) {
                mutationCount += immutableTailInputCount;
            }
            eventCounts[slot] = eventCount;
            mutationCounts[slot] = mutationCount;
            activeCandidates[slot] = mutationCount != 0u;
            return;
        }
        if (directExistingEventPipeline) {
            const CudaSearchModifierConfiguration modifier =
                    modifiers[0];
            random.Seed(
                    modifier.window.seed, candidateId, 0u);
            const std::uint32_t eligibleCount =
                    CollectEligible(
                            baselineInputs, baselineInputCount,
                            eligible, modifier, true);
            if (eligibleCount == 0u) {
                eventCounts[slot] = baselineInputCount;
                mutationCounts[slot] = 0u;
                activeCandidates[slot] = false;
                return;
            }
            ShuffleIndices(eligible, eligibleCount, random);
            const std::uint32_t requested = random.UniformU32(
                    modifier.minimumCount, modifier.maximumCount);
            const std::uint32_t count =
                    requested < eligibleCount
                    ? requested : eligibleCount;
            cuda::candidate_events::EditWriter writer(
                    candidateEdits, slot);
            std::uint32_t mutationCount = 0u;
            for (std::uint32_t index = 0u;
                 index < count; ++index) {
                const std::uint32_t source = eligible[index];
                CudaSearchInputEvent event =
                        baselineInputs[source];
                static_cast<void>(random.UniformS64(0, 0));
                if (IsSteerAction(event.action)) {
                    if ((modifier.optionFlags & 1u) != 0u) {
                        event.value = random.UniformS32(
                                modifier.secondaryAnalogMinimum,
                                modifier.secondaryAnalogMaximum);
                    } else {
                        const std::int32_t delta =
                                random.UniformS32(
                                        modifier.analogMinimum,
                                        modifier.analogMaximum);
                        event.value = SaturateAnalog(
                                static_cast<std::int64_t>(
                                        event.value) +
                                delta);
                    }
                } else if (IsSwitch(event)) {
                    event.value = event.value != 0 ? 0 : 1;
                }
                if (SameEvent(
                            event, baselineInputs[source])) {
                    continue;
                }
                if (!writer.Insert(source, event) ||
                    !writer.Erase(source)) {
                    statuses[slot] =
                            DeviceCandidateStatus::CapacityExceeded;
                    activeCandidates[slot] = false;
                    eventCounts[slot] = baselineInputCount;
                    mutationCounts[slot] = 0u;
                    return;
                }
                ++mutationCount;
            }
            cuda::candidate_events::SortOutputEdits(
                    candidateEdits, slot);
            cuda::candidate_events::SortErasedSources(
                    candidateEdits, slot);
            eventCounts[slot] = baselineInputCount;
            mutationCounts[slot] = mutationCount;
            activeCandidates[slot] = mutationCount != 0u;
            return;
        }
        if (directDeletionPipeline) {
            const CudaSearchModifierConfiguration modifier =
                    modifiers[0];
            random.Seed(
                    modifier.window.seed, candidateId, 0u);
            cuda::candidate_events::EditWriter writer(
                    candidateEdits, slot);
            const auto deleteChannel =
                    [&](const CudaSearchChannel &channel,
                        std::uint32_t kind) {
                        if (channel.enabled == 0u) {
                            return true;
                        }
                        const std::uint32_t requested =
                                random.UniformU32(
                                        0u, channel.maximumCount);
                        if (requested == 0u) {
                            return true;
                        }
                        const std::uint32_t initialEligibleCount =
                                modifier_ops::CollectDeletionEligible(
                                        baselineInputs,
                                        baselineInputCount,
                                        eligible,
                                        modifier.window.minimumTimeMs,
                                        modifier.window.maximumTimeMs,
                                        kind, true);
                        std::uint32_t eligibleCount =
                                initialEligibleCount;
                        for (std::uint32_t removal = 0u;
                             removal < requested; ++removal) {
                            if (eligibleCount == 0u) {
                                break;
                            }
                            modifier_ops::SelectDeletionRank(
                                    eligible, &eligibleCount,
                                    random.UniformU32(
                                            0u,
                                            eligibleCount - 1u));
                        }
                        for (std::uint32_t selected = eligibleCount;
                             selected < initialEligibleCount;
                             ++selected) {
                            if (!writer.Erase(eligible[selected])) {
                                return false;
                            }
                        }
                        return true;
                    };
            if (!deleteChannel(modifier.steering, 0u) ||
                !deleteChannel(modifier.accelerate, 1u) ||
                !deleteChannel(modifier.brake, 2u)) {
                statuses[slot] =
                        DeviceCandidateStatus::CapacityExceeded;
                activeCandidates[slot] = false;
                eventCounts[slot] = baselineInputCount;
                mutationCounts[slot] = 0u;
                return;
            }
            cuda::candidate_events::SortErasedSources(
                    candidateEdits, slot);
            eventCount = baselineInputCount -
                    candidateEdits.erasedCounts[slot];
            cuda::candidate_events::CandidateCursor cursor({
                    {baselineInputs, baselineInputCount, 0},
                    candidateEdits,
                    slot,
                    eventCount});
            std::uint32_t mutationCount =
                    baselineInputCount - eventCount;
            for (std::uint32_t output = 0u;
                 output < eventCount; ++output) {
                CudaSearchInputEvent event{};
                if (!cursor.Next(&event) ||
                    !SameEvent(baselineInputs[output], event)) {
                    ++mutationCount;
                }
            }
            if (eventCount != baselineInputCount) {
                mutationCount += immutableTailInputCount;
            }
            eventCounts[slot] = eventCount;
            mutationCounts[slot] = mutationCount;
            activeCandidates[slot] = mutationCount != 0u;
            return;
        }
        bool normalized = baselineInputsCanonical;
        const cuda_search_detail::SegmentSelection selection{
                candidateId ^
                        (static_cast<std::uint64_t>(modifiers[0].window.seed)
                         << 32u),
                segmentCount, changedSegmentCount};
        for (std::uint32_t segmentIndex = 0u;
             segmentIndex < (segmentCount == 0u ? 1u : segmentCount);
             ++segmentIndex) {
            if (segmentCount != 0u && !selection.Selected(segmentIndex))
                continue;
            for (std::uint32_t pass = 0u; pass < modifierCount; ++pass) {
                CudaSearchModifierConfiguration modifier = modifiers[pass];
                if (segmentCount != 0u) {
                    const auto segment = segments[segmentIndex];
                    modifier.window.minimumTimeMs =
                            max(modifier.window.minimumTimeMs,
                                segment.minimumTimeMs);
                    modifier.window.maximumTimeMs =
                            min(modifier.window.maximumTimeMs,
                                segment.maximumTimeMs);
                    if (modifier.window.minimumTimeMs >
                        modifier.window.maximumTimeMs)
                        continue;
                }
                if (!ApplyModifier(modifier,
                                   pass + segmentIndex * modifierCount,
                                   candidateId, random, tickDurationMs, 0,
                                   *mutableBoundaryControls, baselineInputs,
                                   baselineInputCount, events, &eventCount,
                                   eventCapacity, temporary, passBaseline,
                                   eligible, smoothWeights,
                                   legacyMutationPipeline, &normalized)) {
                    statuses[slot] = DeviceCandidateStatus::CapacityExceeded;
                    activeCandidates[slot] = false;
                    eventCounts[slot] = eventCount;
                    mutationCounts[slot] = 0u;
                    return;
                }
            }
            if (segmentCount != 0u) {
                if (!normalized) {
                    eventCount = NormalizeEvents(
                            events, eventCount, temporary, baselineInputs,
                            baselineInputCount, 0, legacyMutationPipeline,
                            eventCapacity);
                    if (eventCount == UINT32_MAX) {
                        statuses[slot] =
                                DeviceCandidateStatus::CapacityExceeded;
                        activeCandidates[slot] = false;
                        eventCounts[slot] = eventCapacity;
                        mutationCounts[slot] = 0u;
                        return;
                    }
                }
                const std::int64_t end = segments[segmentIndex].maximumTimeMs;
                if (!selection.Contains(segments, end + tickDurationMs) &&
                    !cuda_search_detail::RestoreSegmentControls(
                            baselineInputs, baselineInputCount, events,
                            &eventCount, eventCapacity,
                            *mutableBoundaryControls, end, tickDurationMs)) {
                    statuses[slot] = DeviceCandidateStatus::CapacityExceeded;
                    activeCandidates[slot] = false;
                    eventCounts[slot] = eventCount;
                    mutationCounts[slot] = 0u;
                    return;
                }
                normalized = false;
            }
            if (legacyMutationPipeline || !normalized) {
                for (std::uint32_t index = 0u; index < baselineInputCount;
                     ++index) {
                    passBaseline[index] = baselineInputs[index];
                }
                eventCount =
                        NormalizeEvents(events, eventCount, temporary,
                                        passBaseline, baselineInputCount, 0,
                                        legacyMutationPipeline, eventCapacity);
                if (eventCount == UINT32_MAX) {
                    statuses[slot] = DeviceCandidateStatus::CapacityExceeded;
                    activeCandidates[slot] = false;
                    eventCounts[slot] = eventCapacity;
                    mutationCounts[slot] = 0u;
                    return;
                }
                normalized = true;
            }
        }
    }
    std::uint32_t mutationCount =
            baseline ? 0u
                     : EffectiveChangeCount(baselineInputs, baselineInputCount,
                                            events, eventCount, &firstChange);
    if (!baseline) {
        startTicks[slot] = firstChange.Tick(tickDurationMs);
    }
    if (!baseline && eventCount != baselineInputCount) {
        mutationCount += immutableTailInputCount;
    }
    eventCounts[slot] = eventCount;
    mutationCounts[slot] = mutationCount;
    const bool active = baseline || mutationCount != 0u;
    activeCandidates[slot] = active;
}

// Each worker makes one candidate after the other, so that the random numbers'
// state (624 words) is a worker's and not a candidate's: the GPU's cache has
// room for all of them.
__global__ void GenerateSearchCandidatesKernel(
        const std::uint32_t workers,
        const std::uint32_t firstSlot,   // (a launch makes one for each worker: a large batch in one would hold the card for long)
        const std::uint32_t endSlot,
        const std::uint32_t firstStep,   // (of the passes, of each segment that changes: many would hold the card for long too)
        const std::uint32_t endStep,
        const CudaSearchInputEvent *baselineInputs,
        std::uint32_t baselineInputCount,
        std::uint32_t immutableTailInputCount,
        const CudaSearchModifierConfiguration *modifiers,
        std::uint32_t modifierCount,
        const CudaSearchMutationSegment *segments,
        std::uint32_t segmentCount,
        std::uint32_t changedSegmentCount,
        const double *smoothWeights,
        const DeviceControlState *mutableBoundaryControls,
        std::uint32_t tickDurationMs,
        std::uint64_t firstCandidateId,
        std::uint32_t candidateCount,
        bool baseline,
        bool legacyMutationPipeline,
        bool baselineInputsCanonical,
        bool compactRandomSteeringPipeline,
        bool compactEditPipeline,
        bool sparseMutationPipeline,
        bool directDeletionPipeline,
        bool directExistingEventPipeline,
        std::uint32_t eventCapacity,
        const std::uint32_t *compactInputIndices,
        std::uint32_t compactInputCount,
        std::int32_t *candidateInputValues,
        DeviceSample *candidateBestSamples,
        std::uint32_t *randomStateWords,
        CudaSearchInputEvent *candidateEvents,
        CudaSearchInputEvent *temporaryEvents,
        CudaSearchInputEvent *passBaselineEvents,
        std::uint32_t *eligibleIndices,
        const std::uint32_t *sharedEligibleIndices,
        std::uint32_t sharedEligibleCount,
        cuda::candidate_events::CoalescedEditStorage candidateEdits,
        sparse_events::Storage sparseCandidateEvents,
        std::uint32_t *eventCounts,
        std::uint32_t *mutationCounts,
        DeviceCandidateStatus *statuses,
        bool *activeCandidates,
        std::uint32_t *startTicks,
        const std::uint32_t *cancellation) {
    const std::uint32_t worker = blockIdx.x * blockDim.x + threadIdx.x;
    if (worker >= workers) return;
    for (std::uint32_t slot = firstSlot + worker; slot < endSlot; slot += workers) {
        GenerateSearchCandidate(
                slot, worker, workers, firstStep, endStep, baselineInputs, baselineInputCount, immutableTailInputCount, modifiers, modifierCount, segments, segmentCount, changedSegmentCount, smoothWeights, mutableBoundaryControls, tickDurationMs, firstCandidateId, candidateCount, baseline, legacyMutationPipeline, baselineInputsCanonical, compactRandomSteeringPipeline, compactEditPipeline, sparseMutationPipeline, directDeletionPipeline, directExistingEventPipeline, eventCapacity, compactInputIndices, compactInputCount, candidateInputValues, candidateBestSamples, randomStateWords, candidateEvents, temporaryEvents, passBaselineEvents, eligibleIndices, sharedEligibleIndices, sharedEligibleCount, candidateEdits, sparseCandidateEvents, eventCounts, mutationCounts, statuses, activeCandidates, startTicks, cancellation);
    }
}

__global__ void EncodeSearchCandidateEditsKernel(
        const CudaSearchInputEvent *baselineInputs,
        std::uint32_t baselineInputCount,
        const CudaSearchInputEvent *candidateEvents,
        std::uint32_t eventCapacity,
        const std::uint32_t *eventCounts,
        std::uint32_t *sourceStates,
        cuda::candidate_events::CoalescedEditStorage candidateEdits,
        DeviceCandidateStatus *statuses,
        bool *activeCandidates,
        std::uint32_t candidateCount,
        std::uint32_t firstSlot) {
    const std::uint32_t slot =
            firstSlot + blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= candidateCount) {
        return;
    }
    candidateEdits.counts[slot] = 0u;
    candidateEdits.erasedCounts[slot] = 0u;
    if (statuses[slot] != DeviceCandidateStatus::Success) {
        return;
    }
    const CudaSearchInputEvent *events =
            candidateEvents +
            static_cast<std::uint64_t>(slot) * eventCapacity;
    std::uint32_t *states =
            sourceStates +
            static_cast<std::uint64_t>(slot) * eventCapacity;
    if (!EncodeCandidateEdits(
                baselineInputs, baselineInputCount,
                events, eventCounts[slot], states,
                candidateEdits, slot)) {
        statuses[slot] = DeviceCandidateStatus::CapacityExceeded;
        activeCandidates[slot] = false;
    }
}
#endif

// A candidate's tick loop between two launches of a sliced simulation (each
// launch runs every candidate on from where it stopped, for a limited time,
// so that no launch holds the GPU long: the display shares it). Word 0 says
// how far the candidate is (ResumeOver ...); the loop's values follow, its next tick
// first, word w of a slot at words[w * stride + slot] (neighbouring
// candidates' words side by side).
constexpr std::uint32_t ResumePaused = 0u;
constexpr std::uint32_t ResumeOver = 1u;
// (any other: not begun)
constexpr int ResumeNotBegunByte = 2;
template <bool Saving>
class ResumeRecord {
public:
    __device__ ResumeRecord(
            std::uint32_t *words, std::uint32_t stride, std::uint32_t slot,
            std::uint32_t next = 1u)
        : words_(words), stride_(stride), slot_(slot), next_(next) {}

    template <typename T>
    __device__ void Transfer(T &value) {
        static_assert(std::is_trivially_copyable_v<T>);
        unsigned char *bytes = reinterpret_cast<unsigned char *>(&value);
        constexpr std::uint32_t FullWords =
                static_cast<std::uint32_t>(sizeof(T) / 4u);
        for (std::uint32_t index = 0u; index < FullWords; ++index) {
            TransferBytes(bytes + 4u * index, 4u);
        }
        if constexpr (sizeof(T) % 4u != 0u) {
            TransferBytes(bytes + 4u * FullWords, sizeof(T) % 4u);
        }
    }

private:
    __device__ void TransferBytes(unsigned char *bytes, std::uint32_t count) {
        std::uint32_t &word =
                words_[static_cast<std::size_t>(next_++) * stride_ + slot_];
        if constexpr (Saving) {
            std::uint32_t value = 0u;
            memcpy(&value, bytes, count);
            word = value;
        } else {
            const std::uint32_t value = word;
            memcpy(bytes, &value, count);
        }
    }

    std::uint32_t *words_;
    std::uint32_t stride_;
    std::uint32_t slot_;
    std::uint32_t next_;
};

// The core's records (CoreArguments): word 0 of all of them first, then each record's words together, word w at [w]: the cars of a
// warp are neighbours on the map, and their records lie anywhere.
__device__ __forceinline__ std::uint32_t *CoreRecordAt(std::uint32_t *words, std::uint32_t lanes, std::uint32_t recordWords, std::uint32_t lane) {
    return words + lanes + static_cast<std::size_t>(lane) * recordWords;
}

using cuda::SliceTimer;

template <typename T>
constexpr std::uint32_t ResumeWords() {
    return static_cast<std::uint32_t>((sizeof(T) + 3u) / 4u);
}

// A candidate's state, all of it.
// Its stunts come last in the record, so that all else has its place without
// them too (the core's records).
template <typename Record>
__device__ void TransferSearchStunts(Record &, CudaCandidatePhysicsState &) {}

template <typename Record>
__device__ void TransferSearchStunts(
        Record &record, CudaSearchStuntState &state) {
    record.Transfer(state.stunts);
    record.Transfer(state.stuntEvents.count);
}

template <typename State>
constexpr std::uint32_t SearchStateResumeWords() {
    if constexpr (std::is_same_v<State, CudaSearchStuntState>) {
        return ResumeWords<CudaCandidatePhysicsState>() +
                ResumeWords<CudaStuntState>() + 1u;
    } else {
        return ResumeWords<State>();
    }
}

static_assert(std::is_trivially_copyable_v<CandidateInputCursor>);

// SimulateSearchCandidatesKernel's tick loop: the state, then the rest in
// this order (TransferSimulationLoop). Not what the scratch memory keeps from
// tick to tick: that only saves work, and another candidate has it by then.
template <typename State>
constexpr std::uint32_t SimulationResumeWords() {
    return 1u + SearchStateResumeWords<State>() +
            ResumeWords<CandidateInputCursor>() +
            ResumeWords<CudaSearchInputEvent>() +
            ResumeWords<DeviceControlState>() +
            ResumeWords<DeviceSample>() + ResumeWords<experimental::VelocityHold>() + 3u;
}

template <typename Record, typename State>
__device__ void TransferSimulationLoop(
        Record &record,
        std::uint32_t &tickIndex,
        State &state,
        CandidateInputCursor &inputCursor,
        CudaSearchInputEvent &nextEvent,
        bool &hasNextEvent,
        DeviceControlState &controlState,
        DeviceSample &localBest,
        std::uint32_t &evaluationIndex,
        bool &evaluatorReported,
        std::uint32_t &windowsMet,
        bool &targetDone,
        experimental::VelocityHold &velocityHold) {
    record.Transfer(tickIndex);
    record.Transfer(static_cast<CudaCandidatePhysicsState &>(state));
    record.Transfer(inputCursor);
    record.Transfer(nextEvent);
    record.Transfer(controlState);
    record.Transfer(localBest);
    record.Transfer(velocityHold);
    record.Transfer(evaluationIndex);
    // (with the conditions' windowed rules: the `once` ones met, bits 8 on)
    std::uint32_t flags =
            (hasNextEvent ? 1u : 0u) | (evaluatorReported ? 2u : 0u) | (targetDone ? 4u : 0u) |
            ((windowsMet & 0xffffu) << 8u);
    record.Transfer(flags);
    hasNextEvent = (flags & 1u) != 0u;
    evaluatorReported = (flags & 2u) != 0u;
    targetDone = (flags & 4u) != 0u;
    windowsMet = (flags >> 8u) & 0xffffu;
    TransferSearchStunts(record, state);
}

// CaptureSearchWinnerStateKernel's: its state is the captured one.
constexpr std::uint32_t CaptureResumeWords() {
    return 1u +
            ResumeWords<cuda::collision::CudaCollisionSearchScratch>() +
            ResumeWords<CandidateInputCursor>() +
            ResumeWords<CudaSearchInputEvent>() +
            ResumeWords<DeviceControlState>() + 2u;
}

template <typename Record>
__device__ void TransferCaptureLoop(
        Record &record,
        std::uint32_t &tickIndex,
        cuda::collision::CudaCollisionSearchScratch &scratch,
        CandidateInputCursor &inputCursor,
        CudaSearchInputEvent &nextEvent,
        bool &hasNextEvent,
        DeviceControlState &controlState) {
    record.Transfer(tickIndex);
    record.Transfer(scratch);
    record.Transfer(inputCursor);
    record.Transfer(nextEvent);
    record.Transfer(controlState);
    std::uint32_t flags = hasNextEvent ? 1u : 0u;
    record.Transfer(flags);
    hasNextEvent = flags != 0u;
}

// A candidate's state before it is made: from the branch, or for a resumed
// candidate from its record alone (not copying the branch's first).
template <typename State>
union SearchStateStorage {
    __device__ SearchStateStorage() {}
    State value;
};

// (what a map without scripts has no use for)
struct NoSearchStateStorage {};

// (into its place: a copy on the way is 4 KB more of every thread's stack, and the driver keeps a stack for all that the card can hold)
template <typename State, bool SimulateStunts>
__device__ void LoadSearchState(
        State &state,
        const CudaCandidateState *branchState) {
    static_cast<CudaCandidatePhysicsState &>(state) =
            static_cast<const CudaCandidatePhysicsState &>(*branchState);
    if constexpr (SimulateStunts) {
        state.stunts = branchState->stunts;
        state.stuntEvents = {branchState->stuntEvents.count};
    }
}

// Between the winner's state while it is driven and the captured one, which
// has the stunt events from the start.
__device__ CudaCaptureState LoadCaptureState(CudaCandidateState &captured) {
    return CudaCaptureState{
            static_cast<const CudaCandidatePhysicsState &>(captured),
            captured.vehiclePassthrough, captured.stunts,
            {captured.stuntEvents.count, captured.stuntEvents.values}};
}

__device__ void StoreCaptureState(
        const CudaCaptureState &state, CudaCandidateState &captured) {
    static_cast<CudaCandidatePhysicsState &>(captured) = state;
    captured.vehiclePassthrough = state.vehiclePassthrough;
    captured.stunts = state.stunts;
    captured.stuntEvents.count = state.stuntEvents.count;
}

// The present kernel runs for the core's rare ticks when all cars had their turn, in every so many-th round of turns or when one
// car in so many waits for it.
#if !defined(FOREVERVALIDATOR_CORE_COLD_ROUNDS)
#define FOREVERVALIDATOR_CORE_COLD_ROUNDS 3u
#endif
#if !defined(FOREVERVALIDATOR_CORE_COLD_SHARE)
#define FOREVERVALIDATOR_CORE_COLD_SHARE 16
#endif
// With the core, scratch memory for the present kernel is there for one in so many of the blocks that the GPU runs at once.
#if !defined(FOREVERVALIDATOR_CORE_SCRATCH_SHARE)
#define FOREVERVALIDATOR_CORE_SCRATCH_SHARE 4u
#endif
// How many cars a round of turns is for, in halves of what the card drives at once: those that are least far in the race (and
// a quarter of all at the least). 3: x1.09 on a RTX 5060 against rounds for all; 2: x1.08, 4: x1.05, 1: x0.97.
#if !defined(FOREVERVALIDATOR_CORE_ABREAST)
#define FOREVERVALIDATOR_CORE_ABREAST 3u
#endif
// How many it takes to a warp, at the most.
#if !defined(FOREVERVALIDATOR_CORE_COLD_CARS)
#define FOREVERVALIDATOR_CORE_COLD_CARS 4u
#endif

// The blocks of a batch's candidates, taken one after the other by the
// launch's blocks, of which the GPU runs all at once. The candidates that a
// slice's end stops are put into groups anew for the next one
// (GroupKey), whose first launch blocks go on with them; the others, and
// each that is done with its own, take the next. So every slice fills the
// GPU, whatever the batch's size; the candidates with the most ticks to run
// (those that begin first, see StartKeys) are over before the last are taken,
// which leaves few to run alone in the end; and the scratch memory and the
// records between two slices are one lane's of the GPU instead of one
// candidate's.
struct CandidatePool {
    // how many were taken
    std::uint32_t *taken = nullptr;
    // (0: no pool, each block of the launch has its own)
    std::uint32_t blocks = 0u;
    std::uint32_t resumeStride = 0u;
    // Whose record each worker goes on with (UINT32_MAX: none), and the lane
    // that each record is of.
    const std::uint32_t *order = nullptr;
    const std::uint32_t *lanes = nullptr;
    // For the next slice: the records, their lanes and keys (UINT32_MAX: no
    // record).
    std::uint32_t *nextWords = nullptr;
    std::uint32_t *nextLanes = nullptr;
    std::uint32_t *nextKeys = nullptr;
    std::uint32_t recordWords = 0u;   // not 0: the core's records (CoreRecordAt), resumeStride of them
    // Not null: only the candidates that the core kernel left to this one
    // (CoreArguments), how many and then which, and each lane's candidate.
    const std::uint32_t *cold = nullptr;
    const std::uint32_t *who = nullptr;
    // The core's round of turns (CoreArguments). Fewer than coldLeast wait for a later one, as long as the core has others to go on with.
    const std::uint32_t *coreTurns = nullptr, *coreGoesOn = nullptr, *coreRounds = nullptr;
    const std::uint32_t *coreWarps = nullptr;
    std::uint32_t coldLeast = 0u, coldCars = 0u;   // (coldCars: so many to a warp at the most)
};

// The order that groups of 32 are made in between two slices: cars that take
// the same number of steps in a tick, and are near each other. They meet the
// same ground, so that what one of the 32 has to do most others have too.
// It changes no result.
__device__ std::uint32_t GroupKey(const CudaCandidatePhysicsState &state) {
    const auto &body = state.body.current;
    const auto length = [](const GmVec3 &v) {
        return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    };
    const float steps = (length(body.linearSpeed) + length(body.angularSpeed)) *
            0.01f / state.body.parameters.maxStepDistance;
    // (also for one that is nowhere)
    std::uint32_t key = steps > 0.0f
            ? (steps < 14.0f ? static_cast<std::uint32_t>(steps) : 14u) : 0u;
    // in eighths of a metre, bit by bit in turn; places 2 km apart are one
    const auto place = [](float value) {
        const float eighths = value * 8.0f;
        return eighths > -1e9f && eighths < 1e9f
                ? static_cast<std::uint32_t>(
                          static_cast<std::int32_t>(eighths)) : 0u;
    };
    const std::uint32_t x = place(body.position.x);
    const std::uint32_t z = place(body.position.z);
    for (std::uint32_t bit = 14u; bit-- != 0u;) {
        key = key << 2u | (x >> bit & 1u) << 1u | (z >> bit & 1u);
    }
    return key;
}

#if !defined(FOREVERVALIDATOR_CUDA_SCRIPT_KERNELS)
// Every worker's record in the order of the keys, by counting those before
// it: at most so many together, so that a large GPU does not count for long.
constexpr std::uint32_t GroupTogether = 512u * 32u;
__global__ void GroupLanesKernel(
        const std::uint32_t *__restrict__ keys,
        std::uint32_t laneCount,
        std::uint32_t *__restrict__ order) {
    const std::uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= laneCount) return;
    const std::uint32_t key = keys[lane];
    if (key == UINT32_MAX) return;
    const std::uint32_t begin = lane / GroupTogether * GroupTogether;
    const std::uint32_t end = begin + GroupTogether < laneCount
            ? begin + GroupTogether : laneCount;
    std::uint32_t before = 0u;
    for (std::uint32_t other = begin; other < lane; ++other) {
        before += keys[other] <= key ? 1u : 0u;
    }
    for (std::uint32_t other = lane + 1u; other < end; ++other) {
        before += keys[other] < key ? 1u : 0u;
    }
    order[begin + before] = lane;
}
#endif

// Every candidate's experimental::TemporalHistory, each in `wordStride` words
// (none for programs that read only the current and previous tick), and
// behind it the lines that a Custom target has beyond the sample's own.
struct TemporalBuffers {
    std::uint64_t *words = nullptr;
    std::uint32_t wordStride = 0u;
    __device__ experimental::TemporalHistory *At(std::uint32_t slot) const {
        return words == nullptr ? nullptr
                : reinterpret_cast<experimental::TemporalHistory *>(words + static_cast<std::size_t>(slot) * wordStride);
    }
};

#if defined(CORE_SAYS_SAMPLES)
inline void SayCoreTick(const char *who, std::uint32_t slot, std::uint32_t tick, const CudaCandidatePhysicsState &s) {
    static const int wanted = std::getenv("FOREVERVALIDATOR_CORE_SLOT") ? std::atoi(std::getenv("FOREVERVALIDATOR_CORE_SLOT")) : -1;
    if (static_cast<int>(slot) != wanted) return;
    std::string line = "T " + std::to_string(tick);
    char text[64];
#define CORE_HOT(offset, member) { std::uint32_t v = 0u; std::memcpy(&v, &s.member, sizeof(s.member) < 4u ? sizeof(s.member) : 4u); std::snprintf(text, sizeof text, " %s=%08x", #member, v); line += text; }
#include "simulation/backends/cuda/core/cuda_core_words.inc"
    std::fprintf(stderr, "%s %s\n", line.c_str(), who);
}
#endif
#if FOREVERVALIDATOR_SEARCH_CORE
#include "simulation/backends/cuda/core/cuda_core_arguments.cuh"
#endif

template <
        typename State,
        bool SimulateStunts,
        CudaHandlingSpecialization Handling,
        bool EightOrderedEllipsoids,
        bool Scripted>
__global__ __launch_bounds__(
        SimulationBlockSize,
        SimulationKernelMinimumBlocksPerSm) void SimulateSearchCandidatesKernel(
        const void *__restrict__ sceneData,
        const void *__restrict__ configurationData,
        const CudaCandidateState *__restrict__ branchState,
        const DeviceControlState *__restrict__ mutableBoundaryControls,
        const CudaControlTick *__restrict__ baselineTicks,
        std::uint32_t timelineTickCount,
        const CudaSearchEvaluatorConfiguration *__restrict__ evaluator,
        const CudaSearchConditionInstruction *__restrict__ condition,
        std::uint32_t conditionInstructionCount,
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds,
        double currentTimeSeconds,
        std::uint32_t tickDurationMs,
        std::uint32_t prestartDurationMs,
        std::int64_t branchTimeMs,
        std::int64_t mutableFromTimeMs,
        std::int64_t evaluationStartTimeMs,
        std::uint32_t evaluationTickCount,
        std::uint64_t firstCandidateId,
        std::uint32_t candidateCount,
        bool baseline,
        std::uint32_t eventCapacity,
        DeviceSample *__restrict__ candidateBestSamples,
        CudaCandidatePhysicsState *__restrict__ finishCheckpointStates,
        std::uint32_t *__restrict__ finishCheckpointTicks,
        const CudaSearchInputEvent *__restrict__ baselineInputs,
        std::uint32_t baselineInputCount,
        const CudaSearchInputEvent *__restrict__ candidateEvents,
        const std::int32_t *__restrict__ candidateInputValues,
        const std::uint32_t *__restrict__ compactInputOffsets,
        std::uint32_t compactInputCount,
        bool compactRandomSteeringPipeline,
        bool compactEditPipeline,
        bool sparseMutationPipeline,
        cuda::candidate_events::CoalescedEditStorage candidateEdits,
        sparse_events::Storage sparseCandidateEvents,
        const std::uint32_t *__restrict__ eventCounts,
        DeviceCandidateStatus *__restrict__ statuses,
        const bool *__restrict__ activeCandidates,
        cuda::collision::CudaCollisionSearchTile *__restrict__
                collisionScratch,
        cuda::collision::CudaCollisionSearchTile *__restrict__
                shapeCollisionScratch,
        GmIso4 *__restrict__ shapeWorldScratch,
        GmBoxAligned *__restrict__ movingBoundsScratch,
        cuda::collision::CudaCollisionSurfaceHit *
                __restrict__ surfaceHitScratch,
        cuda::collision::CudaCollisionMeshRange *
                __restrict__ meshRangeScratch,
        std::uint32_t *__restrict__ meshCellScratch,
        std::uint16_t *__restrict__ responseOrderScratch,
        std::uint32_t scratchStride,
        std::uint32_t shapeCapacity,
        const std::uint32_t *__restrict__ cancellation,
        bool resumedLaunch,
        SliceLimits limits,
        std::uint32_t *__restrict__ running,
        std::uint32_t *__restrict__ resumeWords,
        CandidatePool pool,
        TemporalBuffers temporal,
        BaselineSnapshots snapshots,
        const DistanceBounds *__restrict__ distanceBounds,
        CudaRaceScriptLaunch scriptLaunch) {
    // (a launch may have more blocks than the card runs at once, two for each place on an RX 9070 XT: those that come later have the time that is
    // left and not a slice of their own: a tick of each car at the least, or none where the cars can wait in their records)
    const std::uint64_t started = limits.time == 0u ? 0u : pool.taken != nullptr ? LaunchStarted(running + SliceSlots) : SliceTimer();
    const bool sliced = resumedLaunch || limits.Any();
    // Runs one candidate, whole or within the slice's limits; whether it is
    // to go on in a later slice. The worker (this thread) has the scratch
    // memory, and the slot the candidate's inputs and results. `from` has the
    // record of the slice before; without a pool it is the lane's own.
    const std::uint32_t worker =
            blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ std::uint32_t block;
    // (the block goes on with candidates of the slice before)
    __shared__ std::uint32_t held;
    __shared__ std::uint32_t paused;
    // (a candidate of this block's ran in this launch)
    __shared__ std::uint32_t worked;
    std::uint64_t lastTick = 0u;   // how long the last tick that this worker drove took, by the slices' clock
    const auto simulate = [&](const std::uint32_t lane,
                              const std::uint32_t from) -> bool {
    const std::uint32_t slot =
#if FOREVERVALIDATOR_SEARCH_CORE
            pool.cold != nullptr ? pool.who[lane] :
#endif
            snapshots.count == 0u ? lane : snapshots.order[lane];
    if (!activeCandidates[slot]) {
        return false;
    }
    // a slice after the candidate's first resumes it where the one before
    // left it
    bool resumed = resumedLaunch;
    std::uint32_t coldUntil = UINT32_MAX;
    // (its records are the workers', from slice to slice)
    const bool pooled = pool.blocks != 0u && pool.cold == nullptr;
    if (pooled) {
        resumed = held != 0u;
    } else if (resumed) {
        const std::uint32_t progress = resumeWords[lane];
        if (progress == ResumeOver) return false;
#if FOREVERVALIDATOR_SEARCH_CORE
        if (pool.cold != nullptr) coldUntil = progress & ResumeColdUntil;
#endif
    }
    const bool recordsEnd = sliced && !pooled;
    worked = 1u;
    const std::uint64_t candidateId = firstCandidateId + slot;
    const CudaSearchInputEvent *events =
            candidateEvents == nullptr
            ? nullptr
            : candidateEvents +
                      static_cast<std::uint64_t>(slot) * eventCapacity;
    const std::uint32_t eventCount = eventCounts[slot];
    const auto ownInputs = [&]() {
        return CandidateInputCursor(
                baselineInputs, baselineInputCount, events,
                candidateInputValues, compactInputOffsets,
                compactRandomSteeringPipeline, compactEditPipeline,
                sparseMutationPipeline, candidateEdits,
                sparseCandidateEvents, eventCount, slot, candidateCount);
    };
    CandidateInputCursor inputCursor = ownInputs();
    CudaSearchInputEvent nextEvent{};
    bool hasNextEvent = !resumed &&
            eventCount != 0u && inputCursor.Next(&nextEvent);
    const CudaSearchEvaluatorConfiguration &configuredEvaluator =
            *evaluator;
    const DeviceSample incumbent = candidateBestSamples[0];
    const double lastImprovingTimeMs =
            LastImprovingTimeMs(configuredEvaluator, incumbent);
    if (!resumed &&
        (!ValidPackedInputs(sceneData, configurationData) ||
         branchState->schemaVersion != CudaCandidateState::SchemaVersion ||
         branchState->vehicle.wheels.count != cuda::facts::WheelCount(branchState->vehicle))) {
        statuses[slot] =
                DeviceCandidateStatus::UnsupportedPhysicsTransition;
        if (recordsEnd) {
            resumeWords[lane] = ResumeOver;
        }
        return false;
    }

    // (on the stack: in the lane's memory it took a third to two thirds of this kernel's speed on an RTX 5060, and the core's stack is
    // the larger one)
    SearchStateStorage<State> stateStorage;
    State &state = stateStorage.value;
    // (0: the branch itself)
    const std::uint32_t snapshot =
            resumed || snapshots.count == 0u ? 0u : snapshots.At(slot);
    if (!resumed && snapshot == 0u) {
        LoadSearchState<State, SimulateStunts>(state, branchState);
        state.candidateId = static_cast<std::uint32_t>(candidateId);
    }
    const auto emptyScratch = [&]() {
        cuda::collision::CudaCollisionSearchScratch scratch{
                0u,
                0u,
                0u,
                false,
                true,
                collisionScratch,
                shapeCollisionScratch,
                shapeWorldScratch,
                movingBoundsScratch,
                surfaceHitScratch,
                meshRangeScratch,
                meshCellScratch,
                worker,
                scratchStride,
                shapeCapacity};
        scratch.responseOrderStorage = responseOrderScratch;
        return scratch;
    };
    cuda::collision::CudaCollisionSearchScratch candidateScratch =
            emptyScratch();
    DeviceControlState controlState = *mutableBoundaryControls;
    bool evaluatorReported = false;
    const bool maximize = MaximizesScore(configuredEvaluator.kind, configuredEvaluator.optionFlags);
    DeviceSample localBest;
    std::uint32_t evaluationIndex = 0u;
    std::uint32_t tickIndex = 0u;
    // The conditions' windowed rules: the `once` ones met so far; and
    // whether the target has its result (the run then goes on only to judge
    // them), and the evaluation's last tick (past it, only them).
    std::uint32_t windowsMet = configuredEvaluator.conditionWindowsMetBefore;
    // (kept in its buffer from one slice to the next)
    experimental::TemporalHistory *history = temporal.At(slot);
    if (history != nullptr && !resumed) {
        if (snapshot != 0u) snapshots.CopyHistory(snapshot, temporal.wordStride / 2u, history);
        else history->Clear();
    }
    bool targetDone = false;
    experimental::VelocityHold velocityHold;
    const bool holdVelocity =
            configuredEvaluator.kind == CudaSearchEvaluatorKind::Velocity &&
            (configuredEvaluator.optionFlags & experimental::kVelocityHoldOptionFlag) != 0u;
    const std::int64_t evaluationEndTimeMs =
            evaluationStartTimeMs + static_cast<std::int64_t>(evaluationTickCount - 1u) * tickDurationMs;
    // Where the candidate's record is.
    const bool together = pool.recordWords != 0u;
    std::uint32_t *const recordAt = together ? CoreRecordAt(resumeWords, pool.resumeStride, pool.recordWords, lane) : resumeWords;
    const std::uint32_t recordStride = together ? 1u : pool.resumeStride, recordSlot = together ? 0u : from;
    if (resumed || snapshot != 0u) {
        ResumeRecord<false> record(
                resumed ? recordAt
                        : const_cast<std::uint32_t *>(snapshots.words) +
                                  static_cast<std::size_t>(snapshot) *
                                          snapshots.recordWords,
                resumed ? recordStride : 1u,
                resumed ? recordSlot : 0u);
        TransferSimulationLoop(
                record, tickIndex, state, inputCursor,
                nextEvent, hasNextEvent, controlState, localBest,
                evaluationIndex, evaluatorReported, windowsMet, targetDone, velocityHold);
    }
    if (!resumed && snapshot != 0u) {
        // What the record has of the baseline's own: the candidate and its
        // inputs so far (they move the car as the baseline's, but need not be
        // the same ones: what is held under them shows later).
        controlState = *mutableBoundaryControls;
        state.candidateId = static_cast<std::uint32_t>(candidateId);
        inputCursor = ownInputs();
        hasNextEvent = eventCount != 0u && inputCursor.Next(&nextEvent);
        const std::int64_t doneTime =
                branchTimeMs +
                static_cast<std::int64_t>(tickIndex) * tickDurationMs -
                mutableFromTimeMs;
        while (hasNextEvent && nextEvent.timeMs <= doneTime) {
            ApplyControlEvent(controlState, nextEvent, mutableFromTimeMs);
            hasNextEvent = inputCursor.Next(&nextEvent);
        }
        if (localBest.valid) {
            localBest.candidateId = candidateId;
            localBest.candidateSlot = slot;
            localBest.eventCount = eventCount;
            localBest.logicalOrder = 1u +
                    static_cast<std::uint64_t>(slot) * evaluationTickCount +
                    localBest.evaluationTick;
            localBest.mutation = !baseline;
        }
    }
    if (*reinterpret_cast<volatile const std::uint32_t *>(
                cancellation) != 0u) {
        statuses[slot] = DeviceCandidateStatus::Cancelled;
        candidateBestSamples[slot + 1u] = localBest;
        if (recordsEnd) resumeWords[lane] = ResumeOver;
        return false;
    }
    if (!resumed && finishCheckpointTicks != nullptr) {
        finishCheckpointTicks[slot] = FinishCheckpointInvalidTick;
    }
    if constexpr (Scripted) {
        if (!resumed) scriptLaunch.start = snapshots.ScriptsAt(snapshot, scriptLaunch.start);
    }
    auto scripts = cuda::race_scripts::OpenLaunch<Scripted>(
            state, configurationData, sceneData, scriptLaunch, slot, !resumed);
    // (over, unless this slice ends with it still running)
    if (recordsEnd) {
        resumeWords[lane] = ResumeOver;
    }
    bool paused = false;
    std::uint64_t tickBegan = 0u;
    for (std::uint32_t ran = 0u; tickIndex < timelineTickCount;
         ++tickIndex, ++ran) {
        if (limits.time != 0u) {
            const std::uint64_t now = SliceTimer();
            if (ran != 0u) lastTick = now - tickBegan;
            tickBegan = now;
        }
        if (sliced && ran != 0u &&
            (ran >= limits.ticks || tickIndex >= coldUntil ||
             (limits.time != 0u &&
              SliceIsOver(tickBegan, started, lastTick, limits.time)))) {
            paused = true;
            break;
        }
        if ((tickIndex & 63u) == 0u &&
            *reinterpret_cast<volatile const std::uint32_t *>(
                    cancellation) != 0u) {
            statuses[slot] = DeviceCandidateStatus::Cancelled;
            candidateBestSamples[slot + 1u] = localBest;
            return false;
        }
        const std::int64_t publicTime =
                branchTimeMs +
                static_cast<std::int64_t>(tickIndex + 1u) *
                        tickDurationMs;
        if (!targetDone && tickIndex != 0u &&
            static_cast<double>(publicTime - tickDurationMs) >=
                    lastImprovingTimeMs) {
            candidateBestSamples[slot + 1u] = DeviceSample{};
            return false;
        }
        const std::int64_t suffixTime =
                publicTime - mutableFromTimeMs;
        ReplayScriptInputs scriptInputs;
        while (hasNextEvent && nextEvent.timeMs <= suffixTime) {
            ApplyControlEvent(
                    controlState, nextEvent, mutableFromTimeMs);
            if constexpr (Scripted) {
                cuda::race_scripts::AddInput(
                        scriptInputs, nextEvent.action,
                        cuda_search_detail::IsActiveSwitch(nextEvent),
                        nextEvent.value);
            }
            hasNextEvent = inputCursor.Next(&nextEvent);
        }
        CudaControlTick tick = baselineTicks[tickIndex];
        tick.controls = ControlsFromState(controlState);
        if constexpr (SimulateStunts) {
            tick.stuntsInput =
                    StuntsFromState(controlState, prestartDurationMs);
        }
        if constexpr (!SimulateStunts) {
            // (with scripts, every tick: they are not driven again)
            if (finishCheckpointStates != nullptr &&
                (Scripted || tickIndex % FinishCheckpointInterval == 0u ||
                 (ran == 0u && (!resumed || coldUntil != UINT32_MAX))) &&
                !state.race.progress.raceCompleted) {
                finishCheckpointStates[slot] = state;
                finishCheckpointTicks[slot] = tickIndex;
                if constexpr (Scripted) scripts.Keep();
            }
        }
        const GmVec3 previousPosition = state.body.current.position;
        const GmVec3 previousVelocity = state.body.current.linearSpeed;
        if (configuredEvaluator.kind == CudaSearchEvaluatorKind::GateEntry) {
            KeepRotationForGates(state.body.current.rotationQuat, velocityHold);
        }
        // the values the programs read as this tick's previous one
        double previousValues[CudaSearchMaximumPreviousValues];
        ReadPreviousValues(configuredEvaluator, state, previousValues);
        const CheckpointProgressBefore checkpointBefore{
                state.race.progress.currentLapCheckpointCount,
                state.race.progress.totalCheckpointEventCount,
                state.race.progress.completedLapCount,
                state.race.progress.finishCount};
        if (const std::uint32_t awaited = AwaitedEvent(configuredEvaluator, state.race.progress.requiredCheckpointCount); awaited != 0u) {
            cuda::race::AwaitEvent(state.race, awaited);
        }
        ApplyControlPrefix(state, tick);
        if (!Scripted && !state.firstStep) {
            cuda::race_clips::PrepareStep(
                    state, tick,
                    static_cast<const
                            CudaPackedStaticConfigurationHeader *>(
                            configurationData),
                    candidateScratch.carKept.bodyConstants);
        }
        state.vehicle.mobil.absorbContactEnabled = true;
        state.vehicle.mobil.physicsUpdatesEnabled =
                (tick.actionFlags &
                 CudaControlActionSuppressVehicleForceCallbacks) ==
                0u;
        const auto respawned = [&]() {
            ++state.incrementalRespawnCount;
            if constexpr (SimulateStunts) {
                cuda::stunts::ApplyRespawnPenalty(state.stunts);
            }
        };
        if constexpr (Scripted) {
            for (std::uint32_t count = cuda::race_scripts::BeforePhysics(
                         scripts, tick, scriptInputs);
                 count != 0u; --count) {
                respawned();
            }
        }
        for (std::uint32_t respawn = 0u;
             !Scripted && respawn < tick.respawnAtCheckpointCount;
             ++respawn) {
            if (cuda::race_clips::Respawn(
                        state,
                        static_cast<const
                                CudaPackedStaticConfigurationHeader *>(
                                configurationData),
                        tick)) {
                respawned();
            }
        }
        // the Distance target: measured where the physics looks for contacts
        double checkDistance = 1e300;
        std::uint32_t checks = 0u;
        const CudaCheckpointSlots slotsBeforeStep = state.race.checkpointSlotsPassed;
        DistanceCheckObserver checkObserver;
        // (nothing below reads it on a tick that is not judged)
        if (configuredEvaluator.kind == CudaSearchEvaluatorKind::Distance &&
            !targetDone && publicTime >= evaluationStartTimeMs &&
            publicTime <= evaluationEndTimeMs) {
            checkObserver = {&configuredEvaluator,
                             cuda::race_scripts::CarConfiguration(
                                     configurationData, state, scripts),
                             &slotsBeforeStep, &checkDistance, &checks,
                             distanceBounds,
                             distanceBounds == nullptr || Scripted
                                     ? 1e300
                                     : DistanceCutoff(configuredEvaluator,
                                                      state, localBest,
                                                      incumbent)};
        }
        // (as the respawn's repair of body.temporary below)
        const bool programsReadTickStart = Scripted ||
                conditionInstructionCount != 0u ||
                configuredEvaluator.conditionWindowCount != 0u ||
                configuredEvaluator.kind == CudaSearchEvaluatorKind::Scripted ||
                history != nullptr;
        const cuda::physics::Status physicsStatus =
                cuda::physics::Step<
                        false,
                        true,
                        true,
                        true,
                        EightOrderedEllipsoids,
                        true,
                        SimulateStunts && !FOREVERVALIDATOR_GPU_SEARCH_UNSEEN,
                        Handling,
                        SimulateStunts>(
                        static_cast<const CudaPackedSceneHeader *>(
                                sceneData),
                        cuda::race_scripts::CarConfiguration(
                                configurationData, state, scripts),
                        state, candidateScratch, checkObserver, scripts,
                        programsReadTickStart);
        if (Scripted || tick.respawnAtCheckpointCount != 0u) {
            // (the tick before's for the programs, as the CPU reads it: the
            // respawn moved the car after it)
            state.body.temporary.position = previousPosition;
            state.body.temporary.linearSpeed = previousVelocity;
        }
        // (a tick that takes a checkpoint is measured at its end: which
        // triggers count changed within it)
        const double *atChecks = checks != 0u && SameSlots(slotsBeforeStep, state.race.checkpointSlotsPassed)
                ? &checkDistance : nullptr;
        if (physicsStatus != cuda::physics::Status::Success) {
            statuses[slot] =
                    DeviceCandidateStatus::UnsupportedPhysicsTransition;
            candidateBestSamples[slot + 1u] = localBest;
            return false;
        }
        if constexpr (SimulateStunts) {
            const cuda::stunts::Status stuntStatus =
                    cuda::stunts::Update(state, tick);
            if (stuntStatus != cuda::stunts::Status::Success) {
                statuses[slot] =
                        DeviceCandidateStatus::CapacityExceeded;
                candidateBestSamples[slot + 1u] = localBest;
                return false;
            }
        }
        if constexpr (Scripted) {
            for (std::uint32_t count = cuda::race_scripts::Stepped(scripts);
                 count != 0u; --count) {
                respawned();
            }
            if (scripts.Failed()) {
                statuses[slot] = scripts.unsupported
                        ? DeviceCandidateStatus::CapacityExceeded
                        : DeviceCandidateStatus::ScriptMemoryExceeded;
                candidateBestSamples[slot + 1u] = DeviceSample{};
                return false;
            }
        }
        cuda::race_scripts::FinishStep(
                configurationData, state, tick.timeMs, scripts);
        state.firstStep = false;
        ++state.controlCursor;
#if defined(CORE_SAYS_SAMPLES)
        SayCoreTick("old", slot, tickIndex, state);
#endif
        if constexpr (Scripted) {
            // This tick and all later ones count for nothing.
            if (state.race.progress.raceGivenUp) break;
        }
        std::int64_t stuntPoints = -1;
        if constexpr (SimulateStunts) {
            if (state.stunts.replayStuntsEnabled)
                stuntPoints = state.stunts.stuntsScore;
        }
        if (history) {
            AdvanceTemporalHistory(configuredEvaluator, condition, state, publicTime, tickDurationMs,
                    !targetDone && publicTime >= evaluationStartTimeMs && publicTime <= evaluationEndTimeMs,
                    previousValues, stuntPoints, *history);
        }
        if (configuredEvaluator.conditionWindowCount != 0u) {
            if (!ConditionWindowsTick(
                        configuredEvaluator, condition, state,
                        baseline ? 0u : candidateId + 1u,
                        lastImprovementTimeSeconds, lastRestartTimeSeconds,
                        currentTimeSeconds, publicTime, &windowsMet,
                        previousValues, stuntPoints, history)) {
                // (it can't meet them any more: no score)
                candidateBestSamples[slot + 1u] = DeviceSample{};
                return false;
            }
            if (targetDone || publicTime > evaluationEndTimeMs) {
                if (publicTime >= configuredEvaluator.conditionWindowsEndMs) break;
                if (state.race.progress.raceCompleted) break;
                continue;
            }
        }
        if (publicTime < evaluationStartTimeMs) {
            continue;
        }
        if (conditionInstructionCount != 0u &&
            !EvaluateCondition(
                    condition, conditionInstructionCount, state,
                    baseline ? 0u : candidateId + 1u,
                    lastImprovementTimeSeconds,
                    lastRestartTimeSeconds, currentTimeSeconds,
                    static_cast<double>(publicTime), previousValues, &configuredEvaluator,
                    stuntPoints, history)) {
            ++evaluationIndex;
            if (state.race.progress.raceCompleted) break;
            continue;
        }
        if (configuredEvaluator.kind ==
            CudaSearchEvaluatorKind::Scripted) {
            const bool hadWinner = localBest.valid;
            const double previousBestTimeMs = localBest.timeMs;
            if (UpdateScriptedSample(
                        configuredEvaluator, state,
                        baseline ? 0u : candidateId + 1u,
                        lastImprovementTimeSeconds,
                        lastRestartTimeSeconds, currentTimeSeconds,
                        static_cast<double>(publicTime), &localBest,
                        previousValues, stuntPoints, history)) {
                localBest.mutation = !baseline;
                localBest.candidateId = candidateId;
                localBest.candidateSlot = slot;
                // A later equal primary score (or secondary improvement)
                // must not move the primary's scoring pose to that tick.
                if (!hadWinner || localBest.timeMs != previousBestTimeMs)
                    localBest.evaluationTick = evaluationIndex;
                localBest.eventCount = eventCount;
                localBest.logicalOrder = 1u +
                        static_cast<std::uint64_t>(slot) *
                                evaluationTickCount + localBest.evaluationTick;
            }
            ++evaluationIndex;
            if (state.race.progress.raceCompleted) break;
            continue;
        }
        if (configuredEvaluator.kind ==
                    CudaSearchEvaluatorKind::Distance &&
            DistanceTargetReached(
                    configuredEvaluator, state, checkpointBefore)) {
            DeviceSample sample{};
            sample.score = static_cast<double>(publicTime);
            sample.timeMs = static_cast<double>(publicTime);
            sample.candidateId = candidateId;
            sample.candidateSlot = slot;
            sample.evaluationTick = evaluationIndex;
            sample.eventCount = eventCount;
            sample.logicalOrder =
                    1u +
                    static_cast<std::uint64_t>(slot) *
                            evaluationTickCount +
                    evaluationIndex;
            sample.mutation = !baseline;
            sample.valid = true;
            if (StrictlyBetter(sample, localBest, maximize)) {
                localBest = sample;
            }
            if (configuredEvaluator.conditionWindowCount != 0u &&
                publicTime < configuredEvaluator.conditionWindowsEndMs) {
                targetDone = true;
                if (state.race.progress.raceCompleted) break;
                continue;
            }
            candidateBestSamples[slot + 1u] = localBest;
            return false;
        }
        if (configuredEvaluator.kind ==
            CudaSearchEvaluatorKind::CheckpointEvent) {
            if (CheckpointEventAccepted(
                        configuredEvaluator, state, checkpointBefore)) {
                DeviceSample sample{};
                sample.score = static_cast<double>(publicTime);
                sample.timeMs = static_cast<double>(publicTime);
                sample.candidateId = candidateId;
                sample.candidateSlot = slot;
                sample.evaluationTick = evaluationIndex;
                sample.eventCount = eventCount;
                sample.logicalOrder =
                        1u +
                        static_cast<std::uint64_t>(slot) *
                                evaluationTickCount +
                        evaluationIndex;
                sample.mutation = !baseline;
                sample.valid = true;
                if (configuredEvaluator.conditionWindowCount != 0u &&
                    publicTime < configuredEvaluator.conditionWindowsEndMs) {
                    localBest = sample;
                    targetDone = true;
                    if (state.race.progress.raceCompleted) break;
                    continue;
                }
                candidateBestSamples[slot + 1u] = sample;
                return false;
            }
            ++evaluationIndex;
            if (state.race.progress.raceCompleted) break;
            continue;
        }
        std::uint32_t stuntsScore = 0u;
        if constexpr (SimulateStunts) {
            stuntsScore = state.stunts.stuntsScore;
        }
        DeviceSample sample =
                configuredEvaluator.kind == CudaSearchEvaluatorKind::GateEntry
                ? EvaluateGates(
                          configuredEvaluator, state, previousPosition, previousVelocity,
                          static_cast<double>(publicTime - tickDurationMs),
                          static_cast<double>(publicTime),
                          state.race.progress.raceCompleted, velocityHold,
                          &evaluatorReported)
                : EvaluateState(
                configuredEvaluator, state, previousPosition, previousVelocity,
                static_cast<double>(publicTime - tickDurationMs),
                static_cast<double>(publicTime),
                stuntsScore,
                &evaluatorReported,
                atChecks);
        if (holdVelocity && sample.valid) {
            sample.valid = velocityHold.Observe(
                    tickIndex, static_cast<std::uint32_t>(configuredEvaluator.values[7]),
                    configuredEvaluator.values[8], sample.score);
        }
        sample.candidateId = candidateId;
        sample.candidateSlot = slot;
        sample.evaluationTick = evaluationIndex;
        sample.eventCount = eventCount;
        sample.logicalOrder =
                1u +
                static_cast<std::uint64_t>(slot) *
                        evaluationTickCount +
                evaluationIndex;
        sample.mutation = !baseline;
        if (StrictlyBetter(sample, localBest, maximize)) {
            localBest = sample;
        }
        ++evaluationIndex;
        if (evaluatorReported &&
            (configuredEvaluator.kind ==
                     CudaSearchEvaluatorKind::GateEntry ||
             configuredEvaluator.kind ==
                     CudaSearchEvaluatorKind::VolumeEntry ||
             configuredEvaluator.kind ==
                     CudaSearchEvaluatorKind::CustomVolumeEntry ||
             configuredEvaluator.kind ==
                     CudaSearchEvaluatorKind::ConditionTimeEarliest ||
             configuredEvaluator.kind ==
                     CudaSearchEvaluatorKind::ConditionTimeLatest)) {
            if (configuredEvaluator.conditionWindowCount != 0u &&
                publicTime < configuredEvaluator.conditionWindowsEndMs) {
                targetDone = true;
                if (state.race.progress.raceCompleted) break;
                continue;
            }
            candidateBestSamples[slot + 1u] = localBest;
            return false;
        }
        if (configuredEvaluator.kind ==
            CudaSearchEvaluatorKind::FinishTime) {
            if (evaluatorReported) {
                if (configuredEvaluator.conditionWindowCount != 0u &&
                    publicTime < configuredEvaluator.conditionWindowsEndMs) {
                    targetDone = true;
                    if (state.race.progress.raceCompleted) break;
                    continue;
                }
                candidateBestSamples[slot + 1u] = localBest;
                return false;
            }
        }
        if (state.race.progress.raceCompleted) break;   // (its finish ends an attempt for every target)
    }
    if (paused) {
        ResumeRecord<true> record(
                pooled ? pool.nextWords : recordAt,
                pooled ? pool.resumeStride : recordStride,
                pooled ? worker : recordSlot);
        TransferSimulationLoop(
                record, tickIndex, state, inputCursor,
                nextEvent, hasNextEvent, controlState, localBest,
                evaluationIndex, evaluatorReported, windowsMet, targetDone, velocityHold);
        if (pooled) {
            pool.nextLanes[worker] = lane;
            pool.nextKeys[worker] = GroupKey(state);
        } else {
            resumeWords[lane] = ResumePaused;
        }
#if FOREVERVALIDATOR_SEARCH_CORE
        if (tickIndex < coldUntil && coldUntil != UINT32_MAX) {
            resumeWords[lane] = ResumeCold | coldUntil;
        }
#endif
        return true;
    }
    if (configuredEvaluator.conditionWindowCount != 0u &&
        !ConditionWindowsMet(configuredEvaluator, windowsMet)) {
        localBest = DeviceSample{};
    }
    candidateBestSamples[slot + 1u] = localBest;
    return false;
    };

    std::uint32_t coldCount = pool.cold != nullptr ? *pool.cold : 0u;
    if (pool.cold != nullptr) {
        if (coldCount == 0u || (pool.coreWarps != nullptr && *pool.coreTurns < *pool.coreWarps) ||
            (coldCount < pool.coldLeast && *pool.coreGoesOn != 0u && *pool.coreRounds % FOREVERVALIDATOR_CORE_COLD_ROUNDS != 0u)) return;
        // (few to a warp: such ticks have little in common. But where all wait, for the same respawn or finish of the replay, full warps, and
        // each block takes group after group while there is time: with one a round 100,000 cars waited 200 rounds.)
        const std::uint32_t few = min(pool.coldCars, blockDim.x);
        const std::uint32_t cars = coldCount > 4u * gridDim.x * few ? blockDim.x : few;
        pool.blocks = max(min(coldCount, gridDim.x), (coldCount - 1u) / cars + 1u);
    }
    for (bool first = true;; first = false) {
        if (threadIdx.x == 0u) {
            if (first) worked = 0u;
            if (first) held = 0u;
            if (pool.blocks == 0u) {
                block = first ? blockIdx.x : UINT32_MAX;
                if (!first && paused != 0u) *running = 1u;
            } else if (!first && paused != 0u && pool.cold == nullptr) {
                *running = 1u;
                block = UINT32_MAX;
            } else if (first && pool.order != nullptr &&
                       pool.order[worker] != UINT32_MAX) {
                block = blockIdx.x;
                held = 1u;
            } else {
                held = 0u;
                if (!first && paused != 0u) *running = 1u;   // (one that the core goes on with)
                // (others may be left that no block has taken. One that has
                // only seen candidates with nothing to run goes on)
                const bool over = (first ? pool.cold != nullptr : worked != 0u) && limits.time != 0u &&
                        SliceIsOver(SliceTimer(), started, lastTick, limits.time);
                block = *reinterpret_cast<volatile std::uint32_t *>(
                        pool.taken);
                if (block < pool.blocks) {
                    if (over) {
                        *running = 1u;
                    } else {
                        block = atomicAdd(pool.taken, 1u);
                    }
                }
                if (over || block >= pool.blocks) block = UINT32_MAX;
            }
            paused = 0u;
        }
        __syncthreads();
        if (block == UINT32_MAX) return;
        std::uint32_t lane = block * blockDim.x + threadIdx.x;
        std::uint32_t from = worker;
        if (pool.cold != nullptr) {
            lane = block + threadIdx.x * pool.blocks;
            lane = lane < coldCount ? pool.cold[1u + lane] : UINT32_MAX;
            from = lane;
        } else if (held != 0u) {
            from = pool.order[worker];
            lane = from != UINT32_MAX ? pool.lanes[from] : UINT32_MAX;
        }
        if (lane == UINT32_MAX ||
            (pool.cold == nullptr && lane >= candidateCount)) {
            // (none for this worker)
        } else if (simulate(lane, from)) {
            paused = 1u;
        }
        __syncthreads();
    }
}

template <
        typename State,
        bool SimulateStunts,
        bool EightOrderedEllipsoids,
        bool Scripted>
__global__ void RefineSearchFinishTimesKernel(
        const void *sceneData,
        const void *configurationData,
        const CudaCandidateState *branchState,
        const DeviceControlState *mutableBoundaryControls,
        const CudaControlTick *baselineTicks,
        std::uint32_t timelineTickCount,
        std::uint32_t tickDurationMs,
        std::uint32_t prestartDurationMs,
        std::int64_t branchTimeMs,
        std::int64_t mutableFromTimeMs,
        std::int64_t evaluationStartTimeMs,
        std::uint32_t eventCapacity,
        DeviceSample *candidateBestSamples,
        cuda::finish::Refinement *finishRefinements,
        CudaCandidatePhysicsState *finishCheckpointStates,
        std::uint32_t *finishCheckpointTicks,
        unsigned long long *finishBests,   // (EarlierFinishes)
        const CudaSearchInputEvent *baselineInputs,
        std::uint32_t baselineInputCount,
        const CudaSearchInputEvent *candidateEvents,
        const std::int32_t *candidateInputValues,
        const std::uint32_t *compactInputOffsets,
        std::uint32_t compactInputCount,
        bool compactRandomSteeringPipeline,
        bool compactEditPipeline,
        bool sparseMutationPipeline,
        cuda::candidate_events::CoalescedEditStorage candidateEdits,
        sparse_events::Storage sparseCandidateEvents,
        const std::uint32_t *eventCounts,
        DeviceCandidateStatus *statuses,
        const bool *activeCandidates,
        cuda::collision::CudaCollisionSearchTile *collisionScratch,
        cuda::collision::CudaCollisionSearchTile *shapeCollisionScratch,
        GmIso4 *shapeWorldScratch,
        GmBoxAligned *movingBoundsScratch,
        cuda::collision::CudaCollisionSurfaceHit *
                surfaceHitScratch,
        cuda::collision::CudaCollisionMeshRange *
                meshRangeScratch,
        std::uint32_t *meshCellScratch,
        std::uint16_t *responseOrderScratch,
        std::uint32_t scratchStride,
        std::uint32_t shapeCapacity,
        const std::uint32_t *cancellation,
        std::uint32_t candidateCount,
        std::uint32_t firstSlot,   // (a launch does so many of a large batch)
        std::uint32_t endSlot,
        std::uint32_t *taken,
        SliceLimits limits,
        bool resumed,   // (goes on with what the launch before has left)
        std::uint32_t *running,
        CudaRaceScriptLaunch scriptLaunch) {
    const std::uint32_t worker =
            blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint64_t started = limits.time != 0u ? SliceTimer() : 0u;
    std::uint32_t ran = 0u;   // (ticks and tries)
    const auto over = [&]() {
        return ran >= limits.ticks || (limits.time != 0u && SliceTimer() - started >= limits.time);
    };
    const std::uint64_t prestartNs =
            static_cast<std::uint64_t>(prestartDurationMs) *
            1000000u;
    const DeviceSample incumbent = candidateBestSamples[0];
    const std::uint64_t incumbentUpperNs =
            incumbent.preciseFinish
            ? prestartNs + static_cast<std::uint64_t>(incumbent.score)
            : ~std::uint64_t{0};
    // Whether the candidate finished, and not certainly after the incumbent.
    const auto refines = [&](std::uint32_t slot) {
        if (resumed) return finishRefinements[slot].left != cuda::finish::Refinement::Nothing;
        finishRefinements[slot].left = cuda::finish::Refinement::Nothing;
        DeviceSample &sample = candidateBestSamples[slot + 1u];
        if (!activeCandidates[slot] || !sample.valid ||
            statuses[slot] != DeviceCandidateStatus::Success || sample.preciseFinish) {   // (precise: the core has measured it)
            return false;
        }
        finishRefinements[slot] = {};
        if (incumbent.preciseFinish) {
            const double coarseLowerMs =
                    sample.timeMs -
                    static_cast<double>(prestartDurationMs) -
                    static_cast<double>(tickDurationMs);
            if (coarseLowerMs >= incumbent.timeMs) {
                sample = {};
                return false;
            }
        }
        const cuda::finish::EarlierFinishes earlier{finishBests, cuda::finish::EarlierFinishes::GroupOf(slot, candidateCount)};
        if ((sample.timeMs - static_cast<double>(tickDurationMs)) * 1000000.0 >= static_cast<double>(earlier.Bound())) {
            sample = {};
            return false;
        }
        return true;
    };
    const auto refine = [&](const std::uint32_t slot) {
    DeviceSample &sample = candidateBestSamples[slot + 1u];
    cuda::finish::Refinement &refinement =
            finishRefinements[slot];
    const CudaSearchInputEvent *events =
            candidateEvents == nullptr
            ? nullptr
            : candidateEvents +
                      static_cast<std::uint64_t>(slot) * eventCapacity;
    const std::uint32_t eventCount = eventCounts[slot];
    CandidateInputCursor inputCursor(
            baselineInputs, baselineInputCount, events,
            candidateInputValues, compactInputOffsets,
            compactRandomSteeringPipeline, compactEditPipeline,
            sparseMutationPipeline, candidateEdits,
            sparseCandidateEvents, eventCount, slot, candidateCount);
    CudaSearchInputEvent nextEvent{};
    bool hasNextEvent =
            eventCount != 0u && inputCursor.Next(&nextEvent);
    // (on the stack: in the lane's memory it took a third to two thirds of this kernel's speed on an RTX 5060, and the core's stack is
    // the larger one)
    SearchStateStorage<State> stateStorage;
    State &state = stateStorage.value;
    LoadSearchState<State, SimulateStunts>(state, branchState);
    state.candidateId =
            static_cast<std::uint32_t>(sample.candidateId);
    // (a finish search has the records' place for it: read by then)
    std::conditional_t<Scripted, cuda::finish::KeptCar, NoSearchStateStorage>
            ownKept;
    CudaCandidatePhysicsState &kept = [&]() -> CudaCandidatePhysicsState & {
        if constexpr (Scripted) return ownKept.car;
        else return finishCheckpointStates[slot];
    }();
    cuda::collision::CudaCollisionSearchScratch candidateScratch{
            0u,
            0u,
            0u,
            false,
            false,
            collisionScratch,
            shapeCollisionScratch,
            shapeWorldScratch,
            movingBoundsScratch,
            surfaceHitScratch,
            meshRangeScratch,
            meshCellScratch,
            worker,
            scratchStride,
            shapeCapacity};
    candidateScratch.responseOrderStorage =
            responseOrderScratch;
    DeviceControlState controlState = *mutableBoundaryControls;
    std::uint32_t firstTickIndex = 0u;
    auto scripts = cuda::race_scripts::OpenLaunch<Scripted>(
            static_cast<CudaCandidatePhysicsState &>(state),
            configurationData, sceneData, scriptLaunch, slot, false);
    bool atCheckpoint = false;
    if constexpr (!SimulateStunts) {
        const std::uint32_t firstEvaluationTick =
                evaluationStartTimeMs <= branchTimeMs
                ? 0u
                : static_cast<std::uint32_t>(
                          (evaluationStartTimeMs - branchTimeMs) /
                                  tickDurationMs -
                          1u);
        const std::uint32_t targetTickIndex =
                firstEvaluationTick + sample.evaluationTick;
        const std::uint32_t checkpointTick =
                finishCheckpointTicks == nullptr
                ? FinishCheckpointInvalidTick
                : finishCheckpointTicks[slot];
        if (finishCheckpointStates != nullptr &&
            checkpointTick != FinishCheckpointInvalidTick &&
            targetTickIndex >= checkpointTick) {
            state = finishCheckpointStates[slot];
            firstTickIndex = checkpointTick;
            atCheckpoint = true;
            const std::int64_t checkpointPublicTime =
                    branchTimeMs +
                    static_cast<std::int64_t>(firstTickIndex) *
                            tickDurationMs;
            const std::int64_t checkpointSuffixTime =
                    checkpointPublicTime - mutableFromTimeMs;
            while (hasNextEvent &&
                   nextEvent.timeMs <= checkpointSuffixTime) {
                ApplyControlEvent(
                        controlState, nextEvent, mutableFromTimeMs);
                hasNextEvent = inputCursor.Next(&nextEvent);
            }
        }
    }
    if constexpr (Scripted) {
        if (atCheckpoint) {
            scripts.TakeKept();
        } else {
            scripts = cuda::race_scripts::OpenLaunch<true>(
                    static_cast<CudaCandidatePhysicsState &>(state),
                    configurationData, sceneData, scriptLaunch, slot);
        }
    }
    // Whether that is all of this candidate.
    const auto answered = [&](cuda::physics::Status physicsStatus) {
        if constexpr (Scripted) {
            if (scripts.Failed()) {
                statuses[slot] = scripts.unsupported
                        ? DeviceCandidateStatus::CapacityExceeded
                        : DeviceCandidateStatus::ScriptMemoryExceeded;
                return true;
            }
        }
        if (physicsStatus != cuda::physics::Status::Success ||
            refinement.failed) {
            statuses[slot] =
                    DeviceCandidateStatus::UnsupportedPhysicsTransition;
            return true;
        }
        if (refinement.rejected) {
            sample = {};
            return true;
        }
        if (refinement.present) {
            if (refinement.estimate.lowerBoundNs < prestartNs ||
                refinement.estimate.upperBoundNs < prestartNs) {
                statuses[slot] =
                        DeviceCandidateStatus::
                                UnsupportedPhysicsTransition;
                return true;
            }
            sample.score = static_cast<double>(
                    refinement.estimate.upperBoundNs - prestartNs);
            sample.timeMs = sample.score / 1000000.0;
            sample.preciseFinish = true;
            return true;
        }
        return false;
    };
    const auto tried = [&]() {
        ++ran;
        return !Scripted && over();
    };
    const cuda::finish::EarlierFinishes earlier{finishBests, cuda::finish::EarlierFinishes::GroupOf(slot, candidateCount)};
    if constexpr (!Scripted) {
        if (refinement.left == cuda::finish::Refinement::Substep) {
            cuda::finish::RefineSubstep<
                    false, true, true, true,
                    EightOrderedEllipsoids, true>(
                    static_cast<const CudaPackedSceneHeader *>(sceneData),
                    cuda::race_scripts::CarConfiguration(configurationData, state, scripts),
                    kept, state, candidateScratch, refinement, 1u, incumbentUpperNs, scripts, earlier, tried);
            if (refinement.left != cuda::finish::Refinement::Nothing) *running = 1u;
            else answered(cuda::physics::Status::Success);
            return;
        }
    }
    refinement.left = cuda::finish::Refinement::Nothing;
    for (std::uint32_t tickIndex = firstTickIndex;
         tickIndex < timelineTickCount; ++tickIndex) {
        if ((tickIndex & 63u) == 0u &&
            *reinterpret_cast<volatile const std::uint32_t *>(
                    cancellation) != 0u) {
            statuses[slot] = DeviceCandidateStatus::Cancelled;
            return;
        }
        if constexpr (!Scripted && !SimulateStunts) {
            // (the tick with the finish has 24 tries to come: a launch does not begin it late)
            if (tickIndex != firstTickIndex && over()) {
                finishCheckpointStates[slot] = state;
                finishCheckpointTicks[slot] = tickIndex;
                refinement.left = cuda::finish::Refinement::Attempt;
                *running = 1u;
                return;
            }
        }
        const std::int64_t publicTime =
                branchTimeMs +
                static_cast<std::int64_t>(tickIndex + 1u) *
                        tickDurationMs;
        const std::int64_t suffixTime =
                publicTime - mutableFromTimeMs;
        ReplayScriptInputs scriptInputs;
        while (hasNextEvent && nextEvent.timeMs <= suffixTime) {
            ApplyControlEvent(
                    controlState, nextEvent, mutableFromTimeMs);
            if constexpr (Scripted) {
                cuda::race_scripts::AddInput(
                        scriptInputs, nextEvent.action,
                        cuda_search_detail::IsActiveSwitch(nextEvent),
                        nextEvent.value);
            }
            hasNextEvent = inputCursor.Next(&nextEvent);
        }
        CudaControlTick tick = baselineTicks[tickIndex];
        tick.controls = ControlsFromState(controlState);
        if constexpr (SimulateStunts) {
            tick.stuntsInput =
                    StuntsFromState(controlState, prestartDurationMs);
        }
        ApplyControlPrefix(state, tick);
        if (!Scripted && !state.firstStep) {
            cuda::race_clips::PrepareStep(
                    state, tick,
                    static_cast<const
                            CudaPackedStaticConfigurationHeader *>(
                            configurationData));
        }
        state.vehicle.mobil.absorbContactEnabled = true;
        state.vehicle.mobil.physicsUpdatesEnabled =
                (tick.actionFlags &
                 CudaControlActionSuppressVehicleForceCallbacks) == 0u;
        const auto respawned = [&]() {
            ++state.incrementalRespawnCount;
            if constexpr (SimulateStunts) {
                cuda::stunts::ApplyRespawnPenalty(state.stunts);
            }
        };
        if constexpr (Scripted) {
            for (std::uint32_t count = cuda::race_scripts::BeforePhysics(
                         scripts, tick, scriptInputs);
                 count != 0u; --count) {
                respawned();
            }
        }
        for (std::uint32_t respawn = 0u;
             !Scripted && respawn < tick.respawnAtCheckpointCount;
             ++respawn) {
            if (cuda::race_clips::Respawn(
                        state,
                        static_cast<const
                                CudaPackedStaticConfigurationHeader *>(
                                configurationData),
                        tick)) {
                respawned();
            }
        }
        const cuda::physics::Status physicsStatus =
                cuda::finish::StepAndRefine<
                        false, true, true, true,
                        EightOrderedEllipsoids, true>(
                        static_cast<const CudaPackedSceneHeader *>(
                                sceneData),
                        cuda::race_scripts::CarConfiguration(
                                configurationData, state, scripts),
                        state, tick, candidateScratch, refinement,
                        kept,
                        1u,
                        incumbentUpperNs, scripts,
                        earlier, tried);
        if (answered(physicsStatus)) return;
        if (refinement.left != cuda::finish::Refinement::Nothing) {
            *running = 1u;
            return;
        }
        ++ran;
        if constexpr (SimulateStunts) {
            const cuda::stunts::Status stuntStatus =
                    cuda::stunts::Update(state, tick);
            if (stuntStatus != cuda::stunts::Status::Success) {
                statuses[slot] =
                        DeviceCandidateStatus::CapacityExceeded;
                return;
            }
        }
        if constexpr (Scripted) {
            for (std::uint32_t count = cuda::race_scripts::Stepped(scripts);
                 count != 0u; --count) {
                respawned();
            }
            if (state.race.progress.raceCompleted) {
                cuda::finish::FinishAtTickStart(
                        tick, incumbentUpperNs, refinement);
            }
            if (answered(cuda::physics::Status::Success)) return;
        }
        cuda::race_scripts::FinishStep(
                configurationData, state, tick.timeMs, scripts);
        state.firstStep = false;
        ++state.controlCursor;
    }
    statuses[slot] =
            DeviceCandidateStatus::UnsupportedPhysicsTransition;
    };
    // Each thread takes the next that needs it, so that the warps are full.
    for (;;) {
        std::uint32_t slot;
        do {
            slot = firstSlot + atomicAdd(taken, 1u);
            if (slot >= endSlot) return;
        } while (!refines(slot));
        if (ran != 0u && over()) {
            if (finishRefinements[slot].left == cuda::finish::Refinement::Nothing) finishRefinements[slot].left = cuda::finish::Refinement::Attempt;
            *running = 1u;
            continue;
        }
        refine(slot);
    }
}

template <bool Scripted>
__global__ void CaptureSearchWinnerStateKernel(
        const void *sceneData,
        const void *configurationData,
        const CudaCandidateState *branchState,
        const DeviceControlState *mutableBoundaryControls,
        const CudaControlTick *baselineTicks,
        const DeviceSample *reducedBest,
        const cuda::finish::Refinement *finishRefinements,
        std::uint32_t tickDurationMs,
        std::uint32_t prestartDurationMs,
        std::int64_t branchTimeMs,
        std::int64_t mutableFromTimeMs,
        std::int64_t evaluationStartTimeMs,
        std::uint32_t eventCapacity,
        const CudaSearchInputEvent *baselineInputs,
        std::uint32_t baselineInputCount,
        const CudaSearchInputEvent *candidateEvents,
        const std::int32_t *candidateInputValues,
        const std::uint32_t *compactInputOffsets,
        std::uint32_t compactInputCount,
        bool compactRandomSteeringPipeline,
        bool compactEditPipeline,
        bool sparseMutationPipeline,
        cuda::candidate_events::CoalescedEditStorage candidateEdits,
        sparse_events::Storage sparseCandidateEvents,
        std::uint32_t candidateCount,
        const std::uint32_t *eventCounts,
        DeviceCandidateStatus *statuses,
        cuda::collision::CudaCollisionSearchTile *collisionScratch,
        cuda::collision::CudaCollisionSearchTile *shapeCollisionScratch,
        GmIso4 *shapeWorldScratch,
        GmBoxAligned *movingBoundsScratch,
        cuda::collision::CudaCollisionSurfaceHit *
                surfaceHitScratch,
        cuda::collision::CudaCollisionMeshRange *
                meshRangeScratch,
        std::uint32_t *meshCellScratch,
        std::uint16_t *responseOrderScratch,
        std::uint32_t scratchStride,
        std::uint32_t shapeCapacity,
        CudaCandidateState *capturedWinnerState,
        const CudaSearchConditionValue *scoringFields,
        std::uint32_t scoringFieldCount,
        CudaSearchScoringReading *scoringReadings,
        bool resumed,
        SliceLimits limits,
        std::uint32_t *running,
        std::uint32_t *resumeWords,
        CudaRaceScriptLaunch scriptLaunch) {
    const std::uint64_t started = limits.time != 0u ? SliceTimer() : 0u;
    if (blockIdx.x != 0u || threadIdx.x != 0u) {
        return;
    }
    const DeviceSample winner = *reducedBest;
    if (!winner.valid ||
        winner.candidateSlot == InvalidCandidateSlot) {
        return;
    }
    // the winner's run in slices as SimulateSearchCandidatesKernel's;
    // between two, its state is the captured one
    const bool sliced = resumed || limits.Any();
    if (resumed && resumeWords[0] != 0u) {
        return;
    }
    const std::uint32_t slot = winner.candidateSlot;
    const CudaSearchInputEvent *events =
            candidateEvents == nullptr
            ? nullptr
            : candidateEvents +
                      static_cast<std::uint64_t>(slot) * eventCapacity;
    const std::uint32_t eventCount = eventCounts[slot];
    CandidateInputCursor inputCursor(
            baselineInputs, baselineInputCount, events,
            candidateInputValues, compactInputOffsets,
            compactRandomSteeringPipeline, compactEditPipeline,
            sparseMutationPipeline, candidateEdits,
            sparseCandidateEvents, eventCount, slot, candidateCount);
    CudaSearchInputEvent nextEvent{};
    bool hasNextEvent = !resumed &&
            eventCount != 0u && inputCursor.Next(&nextEvent);
    const std::uint32_t evaluationStartTick =
            static_cast<std::uint32_t>(
                    (evaluationStartTimeMs -
                     (branchTimeMs + tickDurationMs)) /
                    tickDurationMs);
    const std::uint32_t targetTick =
            evaluationStartTick + winner.evaluationTick;

    cuda::collision::CudaCollisionSearchScratch candidateScratch{
            0u,
            0u,
            0u,
            false,
            true,
            collisionScratch,
            shapeCollisionScratch,
            shapeWorldScratch,
            movingBoundsScratch,
            surfaceHitScratch,
            meshRangeScratch,
            meshCellScratch,
            0u,
            scratchStride,
            shapeCapacity};
    candidateScratch.responseOrderStorage =
            responseOrderScratch;
    if (!resumed) {
        *capturedWinnerState = *branchState;
    }
    CudaCaptureState state = LoadCaptureState(*capturedWinnerState);
    state.candidateId =
            static_cast<std::uint32_t>(winner.candidateId);
    DeviceControlState controlState = *mutableBoundaryControls;
    std::uint32_t tickIndex = 0u;
    if (resumed) {
        ResumeRecord<false> record(resumeWords, 1u, 0u);
        TransferCaptureLoop(
                record, tickIndex, candidateScratch, inputCursor,
                nextEvent, hasNextEvent, controlState);
    }
    auto scripts = cuda::race_scripts::OpenLaunch<Scripted>(
            state, configurationData, sceneData, scriptLaunch, slot, !resumed);
    // (over, unless this slice ends before the winner's tick)
    if (sliced) {
        resumeWords[0] = 1u;
    }
    std::uint64_t tickBegan = started;
    for (std::uint32_t ran = 0u; tickIndex <= targetTick;
         ++tickIndex, ++ran) {
        const std::uint64_t now = limits.time != 0u ? SliceTimer() : 0u, lastTick = now - tickBegan;
        tickBegan = now;
        if (sliced && ran != 0u &&
            (ran >= limits.ticks ||
             (limits.time != 0u &&
              SliceIsOver(now, started, lastTick, limits.time)))) {
            StoreCaptureState(state, *capturedWinnerState);
            ResumeRecord<true> record(resumeWords, 1u, 0u);
            TransferCaptureLoop(
                    record, tickIndex, candidateScratch, inputCursor,
                    nextEvent, hasNextEvent, controlState);
            resumeWords[0] = 0u;
            *running = 1u;
            return;
        }
        const std::int64_t publicTime =
                branchTimeMs +
                static_cast<std::int64_t>(tickIndex + 1u) *
                        tickDurationMs;
        const std::int64_t suffixTime =
                publicTime - mutableFromTimeMs;
        ReplayScriptInputs scriptInputs;
        while (hasNextEvent && nextEvent.timeMs <= suffixTime) {
            ApplyControlEvent(
                    controlState, nextEvent, mutableFromTimeMs);
            if constexpr (Scripted) {
                cuda::race_scripts::AddInput(
                        scriptInputs, nextEvent.action,
                        cuda_search_detail::IsActiveSwitch(nextEvent),
                        nextEvent.value);
            }
            hasNextEvent = inputCursor.Next(&nextEvent);
        }
        CudaControlTick tick = baselineTicks[tickIndex];
        tick.controls = ControlsFromState(controlState);
        tick.stuntsInput =
                StuntsFromState(controlState, prestartDurationMs);
        ApplyControlPrefix(state, tick);
        if (!Scripted && !state.firstStep) {
            cuda::race_clips::PrepareStep(
                    state, tick,
                    static_cast<const
                            CudaPackedStaticConfigurationHeader *>(
                            configurationData));
        }
        state.vehicle.mobil.absorbContactEnabled = true;
        state.vehicle.mobil.physicsUpdatesEnabled =
                (tick.actionFlags &
                 CudaControlActionSuppressVehicleForceCallbacks) == 0u;
        const auto respawned = [&]() {
            ++state.incrementalRespawnCount;
            cuda::stunts::ApplyRespawnPenalty(state.stunts);
        };
        if constexpr (Scripted) {
            for (std::uint32_t count = cuda::race_scripts::BeforePhysics(
                         scripts, tick, scriptInputs);
                 count != 0u; --count) {
                respawned();
            }
        }
        for (std::uint32_t respawn = 0u;
             !Scripted && respawn < tick.respawnAtCheckpointCount;
             ++respawn) {
            if (cuda::race_clips::Respawn(
                        state,
                        static_cast<const
                                CudaPackedStaticConfigurationHeader *>(
                                configurationData),
                        tick)) {
                respawned();
            }
        }
        const cuda::physics::Status physicsStatus =
                cuda::physics::Step<false, false, true>(
                        static_cast<const CudaPackedSceneHeader *>(
                                sceneData),
                        cuda::race_scripts::CarConfiguration(
                                configurationData, state, scripts),
                        state, candidateScratch, {}, scripts);
        if (physicsStatus != cuda::physics::Status::Success) {
            statuses[slot] =
                    DeviceCandidateStatus::UnsupportedPhysicsTransition;
            return;
        }
        if (state.stuntsEnabled) {
            const cuda::stunts::Status stuntStatus =
                    cuda::stunts::Update(state, tick);
            if (stuntStatus != cuda::stunts::Status::Success) {
                statuses[slot] =
                        DeviceCandidateStatus::CapacityExceeded;
                return;
            }
        }
        if constexpr (Scripted) {
            for (std::uint32_t count = cuda::race_scripts::Stepped(scripts);
                 count != 0u; --count) {
                respawned();
            }
            if (scripts.Failed()) {
                statuses[slot] = scripts.unsupported
                        ? DeviceCandidateStatus::CapacityExceeded
                        : DeviceCandidateStatus::ScriptMemoryExceeded;
                return;
            }
        }
        cuda::race_scripts::FinishStep(
                configurationData, state, tick.timeMs, scripts);
        state.firstStep = false;
        ++state.controlCursor;
    }
    cuda::collision::detail::CaptureReplacementOverflow(
            candidateScratch,
            capturedWinnerState->collisionReplacementOverflow);
    if (finishRefinements != nullptr &&
        finishRefinements[slot].present) {
        const forevervalidator::FinishTimeEstimate &finishTime =
                finishRefinements[slot].estimate;
        state.finishTime.present = true;
        state.finishTime.value = {
                finishTime.lowerBoundNs,
                finishTime.upperBoundNs,
                finishTime.estimatedNs};
    }
    StoreCaptureState(state, *capturedWinnerState);
    for (std::uint32_t i = 0u; i < scoringFieldCount; ++i) {
        const auto source = scoringFields[i];
        // The API admits only current car fields, so no search-clock or
        // prior-tick arguments influence the captured value.
        const DeviceConditionValue value =
                ConditionSource(source, state, 0u, 0.0, 0.0, 0.0, 0.0);
        scoringReadings[i] = {source, value.x, value.y, value.z, value.vector};
    }
}

#if !defined(FOREVERVALIDATOR_CUDA_SCRIPT_KERNELS) && !defined(FOREVERVALIDATOR_CUDA_CORE_KERNEL)
__global__ void FinalizeSearchBatchKernel(
        const DeviceSample *reducedBest,
        const CudaCandidateState *capturedWinnerState,
        const DeviceSample *candidateBestSamples,
        const CudaSearchInputEvent *baselineInputs,
        std::uint32_t baselineInputCount,
        const CudaSearchInputEvent *candidateEvents,
        const std::int32_t *candidateInputValues,
        const std::uint32_t *compactInputOffsets,
        std::uint32_t compactInputCount,
        bool compactRandomSteeringPipeline,
        bool compactEditPipeline,
        bool sparseMutationPipeline,
        cuda::candidate_events::CoalescedEditStorage candidateEdits,
        sparse_events::Storage sparseCandidateEvents,
        const std::uint32_t *eventCounts,
        const std::uint32_t *mutationCounts,
        const DeviceCandidateStatus *statuses,
        const DeviceBatchTally *tally,
        std::uint32_t candidateCount,
        std::uint32_t slotCount,   // of the arrays: the batch, and what was run ahead of it
        std::uint32_t eventCapacity,
        std::uint32_t evaluationTickCount,
        bool baseline,
        bool orderedAdmission,
        bool captureBestState,
        DeviceSample *globalBestSample,
        CudaCandidateState *globalBestState,
        CudaSearchInputEvent *globalBestInputs,
        std::uint32_t *globalBestEventCount,
        std::uint32_t *globalBestMutationCount,
        DeviceBatchSummary *summary) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) {
        return;
    }
    DeviceBatchSummary result;
    const DeviceSample winner = *reducedBest;
    const bool orderedWinner = orderedAdmission && !baseline &&
            winner.valid && winner.candidateSlot < slotCount;
    result.admittedCandidateCount = orderedWinner ? winner.candidateSlot + 1u : candidateCount;
    if (tally->scriptMemoryExceeded != 0u) {
        result.status = CudaSearchStatus::ScriptMemoryExceeded;
    } else if (tally->lastFailedSlot != 0u) {
        switch (statuses[tally->lastFailedSlot - 1u]) {
        case DeviceCandidateStatus::Cancelled:
            result.status = CudaSearchStatus::Cancelled;
            break;
        case DeviceCandidateStatus::CapacityExceeded:
            result.status = CudaSearchStatus::CapacityExceeded;
            break;
        default:
            result.status = CudaSearchStatus::UnsupportedPhysicsTransition;
            break;
        }
    }
    result.evaluatedCandidateCount = tally->evaluatedCandidateCount;
    result.evaluatorCalls =
            static_cast<std::uint64_t>(tally->evaluatedCandidateCount) *
            evaluationTickCount;
    result.totalMutationCount = tally->totalMutationCount;

    if (orderedAdmission && !baseline) {
        result.mutationImprovementCount = orderedWinner ? 1u : 0u;
    } else if (!baseline) {
        result.mutationImprovementCount = tally->improvements;
    }

    if (winner.valid &&
        winner.candidateSlot < slotCount) {
        const std::uint32_t slot = winner.candidateSlot;
        const DeviceSample candidateBest =
                candidateBestSamples[slot + 1u];
        if (candidateBest.valid) {
            *globalBestSample = candidateBest;
            if (captureBestState) {
                *globalBestState = *capturedWinnerState;
            }
            *globalBestEventCount = eventCounts[slot];
            *globalBestMutationCount = mutationCounts[slot];
            const CudaSearchInputEvent *materializedInputs =
                    candidateEvents == nullptr
                    ? nullptr
                    : candidateEvents +
                              static_cast<std::uint64_t>(slot) *
                                      eventCapacity;
            CandidateInputCursor inputCursor(
                    baselineInputs, baselineInputCount,
                    materializedInputs, candidateInputValues,
                    compactInputOffsets,
                    compactRandomSteeringPipeline,
                    compactEditPipeline, sparseMutationPipeline,
                    candidateEdits, sparseCandidateEvents,
                    eventCounts[slot], slot, slotCount);
            for (std::uint32_t index = 0u;
                 index < eventCounts[slot]; ++index) {
                if (!inputCursor.Next(globalBestInputs + index)) {
                    result.status =
                            CudaSearchStatus::CapacityExceeded;
                    break;
                }
            }
            result.bestChanged = true;
        }
    }
    result.bestValid = globalBestSample->valid;
    result.bestMutation = globalBestSample->mutation;
    result.bestCandidateId = globalBestSample->candidateId;
    result.bestMutationCount = *globalBestMutationCount;
    result.globalEventCount = *globalBestEventCount;
    *summary = result;
}
#endif

}  // namespace

#if defined(FOREVERVALIDATOR_CUDA_SCRIPT_KERNELS) || defined(FOREVERVALIDATOR_CUDA_CORE_KERNEL)
namespace {
// (a file of kernels makes no sessions, and nothing is kept for one)
bool GiveUpIdleMemory() { return false; }
}  // namespace
#endif

#if defined(FOREVERVALIDATOR_CUDA_SCRIPT_KERNELS)

const void *CudaScriptSearchKernel(bool stunts, bool eightOrderedEllipsoids) {
    constexpr auto Handling = CudaHandlingSpecialization::Generic;
    if (stunts) {
        return eightOrderedEllipsoids
                ? reinterpret_cast<const void *>(
                          SimulateSearchCandidatesKernel<
                                  CudaSearchStuntState, true, Handling, true,
                                  true>)
                : reinterpret_cast<const void *>(
                          SimulateSearchCandidatesKernel<
                                  CudaSearchStuntState, true, Handling, false,
                                  true>);
    }
    return eightOrderedEllipsoids
            ? reinterpret_cast<const void *>(
                      SimulateSearchCandidatesKernel<
                              CudaCandidatePhysicsState, false, Handling, true,
                              true>)
            : reinterpret_cast<const void *>(
                      SimulateSearchCandidatesKernel<
                              CudaCandidatePhysicsState, false, Handling, false,
                              true>);
}

const void *CudaScriptFinishKernel(bool eightOrderedEllipsoids) {
    return eightOrderedEllipsoids
            ? reinterpret_cast<const void *>(
                      RefineSearchFinishTimesKernel<
                              CudaCandidatePhysicsState, false, true, true>)
            : reinterpret_cast<const void *>(
                      RefineSearchFinishTimesKernel<
                              CudaCandidatePhysicsState, false, false, true>);
}

const void *CudaScriptWinnerKernel() {
    return reinterpret_cast<const void *>(CaptureSearchWinnerStateKernel<true>);
}

#elif defined(FOREVERVALIDATOR_CUDA_CORE_KERNEL)

#include "simulation/backends/cuda/core/cuda_search_core.cuh"

#else

// Running ahead. One attempt's ticks follow one another, so a batch takes as
// long as its longest attempt even if the GPU is almost empty; a small batch
// therefore runs the attempts after it as well, as many as are worth it, and
// the next calls only choose their best among them. An attempt's result
// follows from its number and the baseline, and what does not improve on a
// best does not improve on a later one: a batch's answer is the same whether
// it was run ahead or not. (Only the reported times differ.)
#if !defined(FOREVERVALIDATOR_SEARCH_AHEAD)
#define FOREVERVALIDATOR_SEARCH_AHEAD 262144   // attempts in one run at most (0: never ahead)
#endif
struct SearchAhead {
    // Batches of one size, one after the other, before any is run ahead: a
    // caller that tries sizes out measures each for itself.
    static constexpr std::uint32_t SettledAfter = 8u;
#if defined(FOREVERVALIDATOR_SEARCH_AHEAD_MILLISECONDS)   // (the processor's stand-in, for which a second is nothing)
    static constexpr double LongestMilliseconds = FOREVERVALIDATOR_SEARCH_AHEAD_MILLISECONDS;
#else
    static constexpr double LongestMilliseconds = 1200.0;
#endif
    static constexpr double LeastGain = 1.08;

    // The run at hand: attempts first.. in slots 0..slots-1.
    std::uint64_t first = 0u;
    std::uint32_t slots = 0u;
    std::vector<std::uint32_t> facts;

    // The calls so far.
    std::uint64_t next = 0u;        // the attempt after the last batch
    std::uint64_t since = 0u;       // attempts since this session began, or the numbers jumped
    std::uint64_t stretch = 0u;     // how many followed one another before a jump (0: none jumped)
    std::uint32_t size = 0u;
    std::uint32_t alike = 0u;

    // What the runs of so many attempts gave.
    std::uint32_t lastSlots = 0u;
    double lastMilliseconds = 0.0;
    std::uint32_t mostSlots = Most();

    static std::uint32_t Most() {
        static const std::uint32_t most = [] {
            const char *const said = std::getenv("FOREVERVALIDATOR_SEARCH_AHEAD");
            return said != nullptr ? static_cast<std::uint32_t>(std::strtoul(said, nullptr, 10)) : std::uint32_t{FOREVERVALIDATOR_SEARCH_AHEAD};
        }();
        return most;
    }
    // The size that the last search came to stay at: the next session, if it
    // starts from a promoted best, need not wait again.
    bool goesOn = false;   // (such a session)
    static std::atomic<std::uint32_t> &Settled() {
        static std::atomic<std::uint32_t> settled{0u};
        return settled;
    }

    void Drop() { slots = 0u; }
    bool Holds(std::uint64_t from, std::uint32_t count) const {
        return slots != 0u && from >= first && from - first <= slots && count <= slots - (from - first);
    }
    void Called(std::uint64_t from, std::uint32_t count) {
        if (size != 0u && from != next) {
            stretch = since;
            since = 0u;
        }
        if (count != size) {
            if (size != 0u) Settled().store(0u, std::memory_order_relaxed);   // (sizes are tried out)
            size = count;
            alike = 0u;
            lastSlots = 0u;
            mostSlots = Most();
        }
        if (++alike >= SettledAfter) Settled().store(count, std::memory_order_relaxed);
        next = from + count;
        since += count;
    }
    // How many attempts to run for a batch, before Called.
    std::uint32_t Slots(std::uint64_t from, std::uint32_t count, std::uint64_t perBaseline) const {
        const bool follows = size == count && from == next;
        if (!follows || (alike < SettledAfter && !(goesOn && Settled().load(std::memory_order_relaxed) == count)) || mostSlots / 2u < count) return count;
        // What a promotion drops is never much more than what was gone through since the last.
        const std::uint32_t growth = lastMilliseconds < 0.125 * LongestMilliseconds ? 4u : 2u;
        std::uint64_t slots = std::min<std::uint64_t>(mostSlots, since * (growth - 1u));
        if (lastSlots != 0u) {
            const double room = lastMilliseconds > 0.0 ? LongestMilliseconds / lastMilliseconds : growth;
            slots = std::min<std::uint64_t>(slots, static_cast<std::uint64_t>(lastSlots * std::clamp(room, 1.0, double(growth))));
        }
        if (stretch > since) slots = std::min(slots, stretch - since);
        if (perBaseline != 0u) slots = std::min(slots, perBaseline - from % perBaseline);
        slots = std::min(slots, std::numeric_limits<std::uint64_t>::max() - from);
        return slots < 2u * std::uint64_t{count} ? count : static_cast<std::uint32_t>(slots / count * count);
    }
    void Ran(std::uint32_t count, std::uint32_t slotsRun, double milliseconds) {
        if (lastSlots != 0u && slotsRun > lastSlots && lastMilliseconds > 0.0) {
            const double gain = (slotsRun / milliseconds) / (lastSlots / lastMilliseconds);
            if (gain < LeastGain && slotsRun >= lastSlots / 2u * 3u) mostSlots = lastSlots;
        }
        if (milliseconds > LongestMilliseconds && slotsRun > count) {
            mostSlots = std::min(mostSlots, std::max(count, static_cast<std::uint32_t>(slotsRun * (LongestMilliseconds / milliseconds))));
        }
        lastSlots = slotsRun;
        lastMilliseconds = milliseconds;
    }
};

#if FOREVERVALIDATOR_SEARCH_CORE
namespace {
cudaError_t LaunchMapFill(const nearlist::FillArguments &a) {
    const auto names = &nearlist::FillNamesOf<nearlist::FewCandidates, 1u>, crowded = &nearlist::FillNamesOf<nearlist::MostCandidates, nearlist::CrowdedParts>;
    if (a.crowded < a.blocks) names<<<a.blocks, nearlist::FillThreads>>>(a);
    if (a.crowded != 0u) crowded<<<a.blocks * nearlist::CrowdedParts, nearlist::FillThreads>>>(a);
    nearlist::FillLists<<<(a.slotMask + 64u) / 64u, 64u>>>(a);
    nearlist::FillCells<<<a.blocks, nearlist::FillThreads>>>(a);
    return cudaGetLastError();
}
#if defined(__HIP_PLATFORM_AMD__)
// The kernels beside the core's own (hip_scratch_guard.h): those that order the cars, and those that fill the map table.
bool CarOrderMayRun() {
    using namespace cuda::carorder;
#define K(kernel) {"order of the cars", reinterpret_cast<const void *>(&kernel)}
    return hip_scratch::Safe({K(AgainKernel), K(BoxKernel), K(TicksKernel), K(LastKernel), K(CountKernel), K(SumKernel), K(MiddleKernel),
                              K(FirstsKernel), K(PlaceKernel), K(LeftKernel)}, nullptr);
#undef K
}
bool MapFillMayRun() {
    const auto names = &nearlist::FillNamesOf<nearlist::FewCandidates, 1u>, crowded = &nearlist::FillNamesOf<nearlist::MostCandidates, nearlist::CrowdedParts>;
#define K(kernel) {"map table", reinterpret_cast<const void *>(kernel)}
    return hip_scratch::Safe({K(names), K(crowded), K(&nearlist::FillLists), K(&nearlist::FillCells), K(&nearlist::FillForget)}, nullptr);
#undef K
}
#else
constexpr bool CarOrderMayRun() { return true; }
constexpr bool MapFillMayRun() { return true; }
#endif
cudaError_t LaunchMapForget(std::uint32_t *bricks, std::uint32_t count) {
    nearlist::FillForget<<<std::min((count - 1u) / nearlist::FillThreads + 1u, 1024u), nearlist::FillThreads>>>(bricks, count);
    return cudaGetLastError();
}
#include "simulation/backends/cuda/core/cuda_core_map.cuh"
}  // namespace
#endif

namespace {
bool GiveUpIdleMemory() {
#if FOREVERVALIDATOR_SEARCH_CORE && FOREVERVALIDATOR_CORE_MAP
    // (freed, not kept for the session that is being made)
    ReusedDeviceMemory *const reused = std::exchange(ReusedDeviceMemory::Current(), nullptr);
    const bool any = CoreMapUse::GiveUpIdle();
    ReusedDeviceMemory::Current() = reused;
    return any;
#else
    return false;
#endif
}
}  // namespace

struct CudaSearchExecutor::Impl {
    struct SimulationKernelMetrics {
        std::uint32_t registersPerThread = 0u;
        std::uint64_t localBytesPerThread = 0u;
        std::uint32_t activeBlocksPerMultiprocessor = 0u;
        double theoreticalOccupancy = 0.0;
    };

    CudaSearchExecutorConfiguration configuration;
    std::vector<CudaSearchInputEvent> immutableInputPrefix;
    std::vector<CudaSearchInputEvent> immutableInputTail;
    std::int64_t mutableFromTimeMs = 0;
    std::uint32_t timelineTickCount = 0u;
    std::uint32_t evaluationTickCount = 0u;
    std::uint32_t collisionShapeCount = 0u;
    std::uint64_t residentBytes = 0u;
    std::uint64_t winnerSelectionBytes = 0u;
    std::uint64_t bytesPerCandidate = 0u;
    std::uint64_t bytesPerSlot = 0u, bytesPerMade = 0u;   // (its parts: what every candidate needs, and those made at once)
    std::uint64_t initialUploadBytes = 0u;
    bool baselineEvaluated = false;
    bool baselineInputsCanonical = false;
    bool compactRandomSteeringPipeline = false;
    bool compactEditPipeline = false;
    bool sparseMutationPipeline = false;
    bool directDeletionPipeline = false;
    bool directExistingEventPipeline = false;
    bool materializesCandidateEvents = true;
    bool packedEditStorage = false;
    bool editStorageAliasesTemporary = false;
    bool needsTemporaryEvents = true;
    bool needsPassBaselineEvents = true;
    bool needsEligibleIndices = true;
    std::uint32_t compactInputCount = 0u;
    std::uint32_t sharedEligibleCount = 0u;
    std::uint32_t editCapacity = 0u;
    std::uint32_t sparseEditCapacity = 0u, madeAtOnce = sparse_events::MadeAtOnce;   // (sparse_events::Storage)
    bool narrowReferences = false;
    std::uint32_t eraseCapacity = 0u;
    std::size_t editStorageBytes = 0u;
    std::uint32_t multiprocessorCount = 0u;
    CudaHandlingSpecialization handlingSpecialization =
            CudaHandlingSpecialization::Generic;
    // Eight traversal-ordered ellipsoids (the StadiumCar) take the
    // collision path specialized for that layout; every other layout
    // dispatches each shape by its surface type.
    bool eightOrderedEllipsoids = false;
    SimulationKernelMetrics simulationKernelMetrics;

    DeviceAllocation<CudaCandidateState> branchState;
    DeviceAllocation<DeviceControlState> mutableBoundaryControls;
    DeviceAllocation<CudaControlTick> baselineTicks;
    DeviceAllocation<CudaSearchInputEvent> baselineInputs;
    DeviceAllocation<CudaSearchModifierConfiguration> modifiers;
    DeviceAllocation<CudaSearchMutationSegment> mutationSegments;
    DeviceAllocation<double> smoothWeights;
    DeviceAllocation<CudaSearchEvaluatorConfiguration> evaluator;
    DeviceAllocation<unsigned char> distanceBounds;
    DeviceAllocation<unsigned char> triggerTables;
    DeviceAllocation<unsigned char> aroundWallsTables;
    // The candidates' histories, for programs that read the latest ticks.
    DeviceAllocation<std::uint64_t> temporalHistories;
    std::uint32_t TemporalWords() const {
        return scripted_lines::Words(configuration.evaluator);
    }
    std::uint32_t MoreRowWords() const {
        return scripted_lines::RowWords * scripted_lines::More(configuration.evaluator.scriptedObjectiveCount);
    }
    cuda_search_detail::MoreScriptedRows MoreRows() const {
        if (MoreRowWords() == 0u) return {};
        return {temporalHistories.Get() + (TemporalWords() - MoreRowWords()), globalBestRows.Get(), TemporalStride()};
    }
    // (two for each candidate: the core keeps the one of its record too)
    std::uint32_t TemporalStride() const { return 2u * TemporalWords(); }
    TemporalBuffers TemporalView() const { return {temporalHistories.Get(), TemporalStride()}; }
    // The global best as it was before a batch, for running it again.
    DeviceAllocation<std::byte> globalBestBackup;
    DeviceAllocation<CudaSearchConditionInstruction> condition;
    bool conditionHealthy = true;
    DeviceAllocation<CudaCandidateState> capturedWinnerState;
    DeviceAllocation<CudaSearchConditionValue> scoringReadFields;
    DeviceAllocation<CudaSearchScoringReading> scoringReadings;
    DeviceAllocation<DeviceSample> candidateBestSamples;
    DeviceAllocation<cuda::finish::Refinement> finishRefinements;
    DeviceAllocation<CudaCandidatePhysicsState> finishCheckpointStates;
    DeviceAllocation<std::uint32_t> finishCheckpointTicks;
    DeviceAllocation<unsigned long long> finishBests;
    DeviceAllocation<std::uint32_t> finishesLeft;   // (whether a launch has left any)
    DeviceAllocation<std::uint32_t> randomStateWords;
    DeviceAllocation<CudaSearchInputEvent> candidateEvents;
    DeviceAllocation<std::uint32_t> compactInputIndices;
    DeviceAllocation<std::uint32_t> compactInputOffsets;
    DeviceAllocation<std::int32_t> candidateInputValues;
    DeviceAllocation<CudaSearchInputEvent> temporaryEvents;
    DeviceAllocation<CudaSearchInputEvent> passBaselineEvents;
    DeviceAllocation<std::uint32_t> eligibleIndices;
    DeviceAllocation<std::uint32_t> sharedEligibleIndices;
    DeviceAllocation<std::uint32_t> sparseReferences;
    DeviceAllocation<std::uint32_t> sparseSnapshotReferences;
    DeviceAllocation<CudaSearchInputEvent> sparseEdits;
    DeviceAllocation<CudaSearchInputEvent> sparseScratchEdits;
    DeviceAllocation<std::byte> editBacking;
    DeviceAllocation<std::uint32_t> eventCounts;
    DeviceAllocation<std::uint32_t> mutationCounts;
    DeviceAllocation<DeviceCandidateStatus> statuses;
    DeviceAllocation<bool> activeCandidates;
    DeviceAllocation<DeviceBatchTally> batchTally;
    // The ticks the candidates' first changes take effect, and the
    // baseline's snapshots they then begin at (BaselineSnapshots): recorded
    // once the ticks spared are worth it, 0 of them before.
    DeviceAllocation<std::uint32_t> startTicks;
    // AlikeCandidates' keys, drivers and table, and which candidates drive.
    DeviceAllocation<std::uint32_t> alikeWords;
    DeviceAllocation<bool> drivingCandidates;
    bool sharesResults = false;   // (in this batch)
    std::optional<SharedBeginnings> beginnings;   // (in this batch)
    DeviceAllocation<std::uint32_t> laneOrder;
    DeviceAllocation<std::uint32_t> startKeys;
    DeviceAllocation<std::uint32_t> startCounts;
    DeviceAllocation<std::uint32_t> snapshotWords;
    DeviceAllocation<std::uint64_t> snapshotHistories;   // (TemporalWords() for each)
    DeviceAllocation<std::uint32_t> snapshotRunning;
    DeviceAllocation<std::uint32_t> snapshotScripts;   // (BaselineSnapshots::scripts)
    std::uint32_t snapshotCount = 0u;
    // Recorded, or tried: not again for this baseline.
    bool snapshotsTried = false;
    // By the batch that runs (whose around-walls corners may be missing).
    bool snapshotsFromThisBatch = false;
    std::uint32_t snapshotInterval = 0u;
    std::uint32_t processorRecords = 0u;   // the first so many came from the processor (TakeBaselineStates)
    std::uint32_t lastStartTick = 0u;
    // How many candidates have scratch memory at once (ScratchLanes), and
    // CandidatePool's count and lists: the lanes twice, the order, the keys.
    std::uint32_t scratchLanes = 0u;
    // What the caller reserved. The memory may hold more attempts
    // (configuration.maximumBatchSize): those run ahead.
    std::uint32_t askedBatchSize = 0u;
    SearchAhead ahead;
    DeviceAllocation<std::uint32_t> aheadFacts;
    // The global best as the last batch gave it, if it did.
    std::optional<CudaSearchBest> knownBest;
    DeviceAllocation<std::uint32_t> poolTaken;
    LaunchMarks inputLaunches;
    DeviceAllocation<std::uint32_t> poolLanes;
    DeviceAllocation<DeviceSample> reducedBest;
    DeviceAllocation<ChunkBest> chunkBests;
    DeviceAllocation<cuda::collision::CudaCollisionSearchTile>
            collisionScratch;
    DeviceAllocation<cuda::collision::CudaCollisionSearchTile>
            shapeCollisionScratch;
    DeviceAllocation<GmIso4> shapeWorldScratch;
    DeviceAllocation<GmBoxAligned> movingBoundsScratch;
    DeviceAllocation<cuda::collision::CudaCollisionSurfaceHit>
            surfaceHitScratch;
    DeviceAllocation<cuda::collision::CudaCollisionMeshRange>
            meshRangeScratch;
    DeviceAllocation<std::uint32_t> meshCellScratch;
    DeviceAllocation<std::uint16_t> responseOrderScratch;
    // Sliced launches (launchMilliseconds, launchTicksForTesting): each
    // candidate's tick loop between two slices, and the winner capture's.
    DeviceAllocation<std::uint32_t> simulationResume;
#if FOREVERVALIDATOR_SEARCH_CORE
    // The core kernel (core/cuda_search_core.cuh), where the session is one
    // for it: the scene as its contact search wants it, the triangles near
    // each block's cars, and the candidates it leaves to the present kernel.
    bool usesCore = false;
    std::uint32_t coreScratchShare = FOREVERVALIDATOR_CORE_SCRATCH_SHARE;   // (ShareScratch)
    std::unique_ptr<CudaPackedStaticConfigurationHeader> coreLater;   // of a session that had no memory for the core
    std::chrono::steady_clock::time_point coreTriedAt;
    bool coreWaited = false;         // (Mend: it waited for that memory already)
    bool batchBuffersLost = false;   // (ResizeBatchCapacity, inPlace)
    bool gearedDrive = false;   // every car's (force model 6)
    SimulationKernelMetrics coreKernelMetrics, coreTableMetrics;   // (the second: the kernel that asks the map table)
    std::uint32_t coreStep = 1u;   // warps of its blocks (core/step.cuh)
    bool coreSmallBlocks = false;   // (before Volta a block has 48 KB of shared memory at the most)
    std::size_t CoreSharedBytes(std::uint32_t warps) const { return coreStep > 1u ? nearlist::SharedBytesOf(warps, coreSmallBlocks) : 0u; }
    // So many attempts left or less are driven in blocks of one warp (0: never; only where the core's blocks have more): the meetings of
    // a block cost more than they give when the card's warps are not all busy.
    std::uint32_t CoreAloneBelow() const {
        static const char *const said = std::getenv("FOREVERVALIDATOR_CORE_ALONE_BELOW");
        return said != nullptr ? static_cast<std::uint32_t>(std::strtoul(said, nullptr, 10)) : CoreBlocks(UINT32_MAX) * coreStep * CoreBlockSize / 4u;   // (Tesla T4, measured: from 20,480 attempts on in step is better, at 4,096 it depends on the search)
    }
    // Warps of neighbours, as the lists want them, on the map table's way too (to measure).
    static bool CoreByPlace() { static const bool said = std::getenv("FOREVERVALIDATOR_CORE_BY_PLACE") != nullptr; return said; }
    std::unique_ptr<CoreConstants> coreConstants, tableConstants;   // (the second: of the core that asks the map table)
    float coreSubsteps = 0.0f;   // how many substeps a tick has for each m/s of the car's two speeds
    std::uint64_t coreId = 0u;
    nearlist::Scene coreScene{};
    DeviceAllocation<nearlist::Node> coreNodes;
    DeviceAllocation<std::uint32_t> coreOrder;
    DeviceAllocation<nearlist::Ground> coreGround;
#if FOREVERVALIDATOR_CORE_MAP
    // What the map table is made from, until the first launch has asked for one (CoreMapUse), and the one that it got.
    struct CoreMapSource { std::shared_ptr<const CoreScene> made; CoreMapUse::Key key; };
    std::unique_ptr<CoreMapSource> coreMapSource;
    CoreMapUse coreMap;
    std::uint32_t coreLaunches = 0u;   // of the batch at hand
    // Lists or table, by what the launches have driven in their time (core/core_way.h): a slot of each slice, and what the batch had driven when the last one was over.
    std::shared_ptr<cuda::CoreWay> coreWay;
    PinnedWords coreDriven;
    struct CoreSlice { bool byTable = false, first = false; };
    std::array<CoreSlice, SlicedLaunch::kSlots> coreSlices{};
    std::uint32_t coreDrivenBefore = 0u;
    // Which way is expected to win (RX 9070 XT: the table 1.17 times the lists on a plain Stadium map, 1.55 at its finish, 1.13 for a distance; 0.52 on a very large map).
#if defined(__HIP_PLATFORM_AMD__)
    static constexpr bool TableLikely = true;
#else
    static constexpr bool TableLikely = false;
#endif
    // (for tests, which want the table from the first launch on)
    static bool AlwaysByTable() { static const bool always = std::getenv("FOREVERVALIDATOR_CORE_MAP_ALWAYS") != nullptr || std::getenv("FOREVERVALIDATOR_CORE_MAP_LEAST") != nullptr; return always; }
    void CoreSliceOver(std::uint32_t slot, bool whole, double milliseconds) {
        if (coreWay == nullptr) return;
        const std::uint32_t before = coreSlices[slot].first ? 0u : coreDrivenBefore, now = coreDriven.Get()[slot];
        coreDrivenBefore = now;
        coreWay->Over(coreSlices[slot].byTable, whole, now > before ? now - before : 0u, milliseconds);
    }
#endif
    DeviceAllocation<nearlist::Drive> coreDrives;   // (with race clips only)
    DeviceAllocation<nearlist::Kind> coreKinds;     // (with race clips that change the car's shapes)
    DeviceAllocation<nearlist::MoverBox> coreMovers;   // (with blocks that move)
    float moverReach = 0.0f;
    std::uint32_t moverBoxes = 0u, moverFirstMs = 0u, moverStepMs = 1u, moverRows = 0u;
    // Near them the present kernel drives. How a car goes on from there is what is fastest on the map at hand, which the batches measure:
    // it stays there to its end, it comes back when it has driven some ticks, or all of the batch is the present kernel's from the start.
    struct MoverWay {
        enum Way : std::uint32_t { Stays, Present, ComesBack, Ways };
        double milliseconds[Ways] = {-1.0, -1.0, -1.0};   // (of a batch of slots, as each was when last tried)
        std::uint32_t triedAt[Ways]{}, slots = 0u, batches = 0u;
        bool resized = false;
        Way way = Stays;
        std::chrono::steady_clock::time_point began;
        double Fastest() const {
            double least = -1.0;
            for (const double one : milliseconds) if (one >= 0.0 && (least < 0.0 || one < least)) least = one;
            return least;
        }
        void Begin(std::uint32_t slotCount) {
            // (Batches grow, and larger ones run ahead between smaller ones: what is known goes with them.)
            resized = slots != 0u && slotCount != slots;
            if (resized) for (double &one : milliseconds) if (Known(one)) one *= static_cast<double>(slotCount) / slots;
            slots = slotCount;
            std::uint32_t next = 0u;
            while (next < Ways && milliseconds[next] >= 0.0) ++next;
            if (next == Ways) {   // (now and then one of the others again: the search has gone on)
                next = 0u;
                for (std::uint32_t one = 1u; one < Ways; ++one) if (milliseconds[one] < milliseconds[next]) next = one;
                const double least = milliseconds[next];
                for (std::uint32_t one = 0u; one < Ways; ++one) if (one != next && Known(milliseconds[one]) && slotCount / 8u >= triedAt[one] && milliseconds[one] < 4.0 * least) { next = one; break; }
                if (++batches % 48u == 0u) {
                    const std::uint32_t other = (next + 1u + batches / 48u % 2u) % Ways;
                    if (milliseconds[other] < 2.0 * milliseconds[next]) next = other;
                }
            }
            way = static_cast<Way>(next);
            began = std::chrono::steady_clock::now();
        }
        double Elapsed() const { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count(); }
        // near, driven: the ticks that this batch left to the present kernel and those that it did not.
        void End(std::uint32_t near, std::uint32_t driven) {
            const double took = Elapsed();
            if (resized && Known(milliseconds[way]) && milliseconds[way] > 0.0) {   // (a larger batch takes less than so many times as long: the others' would too)
                const double less = took / milliseconds[way];
                for (std::uint32_t one = 0u; one < Ways; ++one) if (one != way && Known(milliseconds[one])) milliseconds[one] *= less;
            }
            milliseconds[way] = took;
            triedAt[way] = std::max(triedAt[way], slots);
            if (way != Stays) return;
            // Where hardly a car comes near them the other ways have nothing to win.
            const auto pointless = [this](Way other, bool so) { if (so) milliseconds[other] = Never; else if (milliseconds[other] == Never) milliseconds[other] = -1.0; };
            pointless(Present, near < (static_cast<std::uint64_t>(near) + driven) / 20u);
            pointless(ComesBack, near == 0u);
        }
        static constexpr double Never = 1.0e30;
        static bool Known(double one) { return one >= 0.0 && one != Never; }
        // The ticks that a car leaves to the present kernel at once. (Coming back may take many launches: not for much longer than the others took.)
        std::uint32_t Ticks(std::uint32_t timeline) const {
            if (const std::uint32_t said = Said(); said != 0u) return said;
            if (way == Present || timeline < 2u) return timeline;
            const double least = Fastest();
            return way == Stays || (least >= 0.0 && Elapsed() > 1.25 * least + 5.0) ? timeline - 1u : std::min(16u, timeline - 1u);
        }
        static std::uint32_t Said() { static const char *const said = std::getenv("FOREVERVALIDATOR_CORE_MOVER_TICKS"); return said != nullptr ? std::max(1u, static_cast<std::uint32_t>(std::strtoul(said, nullptr, 10))) : 0u; }
    } moverWay;
    std::uint32_t coreBodies = 0u;
    DeviceAllocation<nearlist::Back> coreNear;
    DeviceAllocation<std::uint32_t> coreCold;
    DeviceAllocation<std::uint32_t> coreRecords;   // CoreArguments::resumeWords, and behind them who
    DeviceAllocation<std::uint32_t> carOrder;      // CoreArguments::order, and what its making needs

    std::uint32_t CoreBlocks(std::uint32_t blocks) const {
        return std::min(blocks, std::max(1u,
                coreKernelMetrics.activeBlocksPerMultiprocessor * multiprocessorCount));
    }
    std::uint32_t CoreTableBlocks(std::uint32_t blocks) const { return std::min(blocks, std::max(1u, coreTableMetrics.activeBlocksPerMultiprocessor * multiprocessorCount)); }
    // The cars that the core kernel has at hand for such a batch: all of it, up to a number that no card is short of (ShareCars).
    std::uint32_t coreCars = FOREVERVALIDATOR_CORE_CARS;
    std::uint32_t CoreLanes(std::size_t candidates) const {
        return static_cast<std::uint32_t>(std::min<std::size_t>(candidates + CoreBlockSize - 1u, coreCars) / CoreBlockSize * CoreBlockSize);
    }
    std::uint32_t CoreLanes() const { return CoreLanes(configuration.maximumBatchSize); }
    // The warps that a launch for so many has (coreNear: some 300 KB each).
    std::size_t CoreWarps(std::size_t candidates) const {
        const std::uint32_t warps = CoreLanes(candidates) / CoreBlockSize;
        return std::max(static_cast<std::size_t>(CoreBlocks(warps)) * coreStep, static_cast<std::size_t>(CoreTableBlocks(warps)));
    }
    bool AllocateCoreCars(std::size_t candidates, DeviceAllocation<std::uint32_t> &cold, DeviceAllocation<std::uint32_t> &records, DeviceAllocation<std::uint32_t> &order, DeviceAllocation<nearlist::Back> &backs) const {
        const std::size_t lanes = CoreLanes(candidates);
        // (as many as before: their memory stays)
        if (CoreWarps(candidates) != coreNear.Count() && !backs.Allocate(CoreWarps(candidates))) return false;
        return cold.Allocate(lanes + 10u + CoreWhys) && records.Allocate(lanes * (CoreRecordWords() + 2u)) && order.Allocate(lanes + cuda::carorder::ScratchWords + lanes / CoreBlockSize);
    }
    // Fewer cars at hand where theirs would take more than an eighth of the memory that may be taken, but never fewer than the card
    // drives at once: a car's record is five times what an attempt needs besides, and the attempts that wait for a place cost little.
    void ShareCars() {
        static const char *const said = std::getenv("FOREVERVALIDATOR_CORE_CARS");
        coreCars = FOREVERVALIDATOR_CORE_CARS;
        const std::uint32_t atOnce = std::max(CoreBlocks(UINT32_MAX) * coreStep, CoreTableBlocks(UINT32_MAX)) * CoreBlockSize;
        const std::size_t room = MemoryRoom();
        while (coreCars / 2u >= atOnce && std::uint64_t{coreCars} * (CoreRecordWords() + 4u) * sizeof(std::uint32_t) > room / 8u) coreCars /= 2u;
        if (said != nullptr) coreCars = std::max(static_cast<std::uint32_t>(std::strtoul(said, nullptr, 10)), CoreBlockSize) / CoreBlockSize * CoreBlockSize;   // (to measure)
    }
    // (with stunts, twice: as the record was saved, and as they are)
    std::size_t CoreRecordWords() const {
        return ((SimulatesStunts() ? CoreStuntsNow + CoreStuntWords : SimulationResumeWords<CudaCandidatePhysicsState>()) + 7u) / 8u * 8u;
    }

    // Whether the search is one that the core kernel can run, and what that
    // needs. Not having the memory is no failure: the present kernel runs it.
    bool coreHasClips = false;
    bool coreWide = false, coreRich = false, coreClips = false, coreScripted = false, coreJudged = false, coreFinishes = false;   // the core with conditions and programs, and for cars other than Stadium's (cuda_search_core_wide.cu)
    const void *CoreKernel() const { return coreScripted ? CudaCoreScriptSearchKernel() : coreClips ? CudaCoreClipsSearchKernel() : coreJudged ? CudaCoreJudgedSearchKernel() : coreRich ? CudaCoreWideSearchKernel() : coreWide ? CudaCoreCarsSearchKernel() : coreFinishes ? CudaCoreFinishSearchKernel() : CudaCoreSearchKernel(); }
    const void *CoreTableKernel() const { return coreClips ? CudaCoreClipsTableSearchKernel() : coreWide ? CudaCoreCarsTableSearchKernel() : coreFinishes ? CudaCoreFinishTableSearchKernel() : CudaCoreTableSearchKernel(); }
    static bool MeasuresFinishes() {
        static const bool measures = std::getenv("FOREVERVALIDATOR_CORE_MEASURES") == nullptr || std::atoi(std::getenv("FOREVERVALIDATOR_CORE_MEASURES")) != 0;
        return measures;
    }
    void PrepareCore(const CudaPackedStaticConfigurationHeader &packed, const cudaDeviceProp &properties) {
        const auto &programs = configuration.evaluator;
        const auto refuse = [](const char *why) {
            if (std::getenv("FOREVERVALIDATOR_CORE_SAYS") != nullptr) std::fprintf(stderr, "no search core: %s\n", why);
        };
        if (std::getenv("FOREVERVALIDATOR_NO_SEARCH_CORE") != nullptr) return;
        if (!Sliced() || FOREVERVALIDATOR_SEARCH_POOL == 0) return refuse("no slices");
        if (Scripted()) {
            if (SimulatesStunts()) return refuse("scripts and stunts");
            if (packed.scripts.handlesContacts != 0u) return refuse("scripts that handle contacts");
            if (packed.scripts.changesBlocks != 0u) return refuse("scripts that change blocks");
            if (packed.scripts.shapeCount != 0u) return refuse("scripts that change the car's size");
        }
        coreScripted = Scripted();
        const bool judged = SimulatesStunts() || (configuration.condition && configuration.condition->plainInstructionCount != 0u) || programs.conditionWindowCount != 0u ||
                programs.kind == CudaSearchEvaluatorKind::Scripted || programs.kind == CudaSearchEvaluatorKind::GateEntry || TemporalWords() != 0u;
        coreRich = judged || packed.raceClips.setupCount != 0u || packed.raceClips.gravityVaries != 0u || packed.blockClock != CudaBlockClock::Still;
        coreWide = coreRich || !eightOrderedEllipsoids || !gearedDrive;
        const bool clips = packed.raceClips.setupCount != 0u || packed.raceClips.gravityVaries != 0u;   // (they have tables of their own, not in the constants)
        coreHasClips = clips;
        CudaPackedSceneHeader head{};
        if (cudaMemcpy(&head, configuration.deviceScene, sizeof head, cudaMemcpyDeviceToHost) != cudaSuccess) return refuse("copying");
        const bool movers = head.movers.count != 0u;   // (only the wide core knows them)
        if (movers && coreScripted) return refuse("moving blocks and scripts");
        coreRich = coreRich || movers;
        coreWide = coreWide || movers;
        std::vector<std::uint64_t> car((packed.totalSize + 7u) / 8u);
        if (cudaMemcpy(car.data(), configuration.deviceStaticConfiguration, packed.totalSize, cudaMemcpyDeviceToHost) != cudaSuccess) return refuse("copying");
        std::size_t kept = packed.totalSize;
        CoreConfiguration(car, kept, configuration.deviceStaticConfiguration);
        const std::shared_ptr<const CoreScene> made = CoreScene::Of(head, [&](std::vector<std::uint64_t> &words) { return cudaMemcpy(words.data(), configuration.deviceScene, head.totalSize, cudaMemcpyDeviceToHost) == cudaSuccess; });
        if (made == nullptr) return refuse("copying");
        const std::vector<std::uint64_t> &scene = made->scene;
        const nearlist::Built &built = made->built;
        coreWide = coreWide || made->skewed;
        // (all but the water's grid has to have room in the constants; the wide core reads that one where it is)
        if (!clips && packed.forceFields.offset + packed.forceFields.count * sizeof(CudaForceField) > CoreConstants::Room) return refuse("a large configuration");
        coreWide = coreWide || kept > CoreConstants::Room;
        // Conditions and programs on what the plain core drives: it has a kernel for them. (Not if they read the tick before: it does not write back all that they may ask for.)
        coreJudged = coreRich && !coreScripted && !SimulatesStunts() && !clips && !movers && packed.blockClock == CudaBlockClock::Still && eightOrderedEllipsoids && gearedDrive && !made->skewed && kept <= CoreConstants::Room &&
                programs.previousValueCount == 0u && std::getenv("FOREVERVALIDATOR_NO_JUDGED_CORE") == nullptr && CudaCoreJudgedSearchKernel() != nullptr;
        if (coreJudged) coreRich = coreWide = false;
        // Finish times on what the plain core drives: its kernels that measure them.
        coreFinishes = programs.kind == CudaSearchEvaluatorKind::FinishTime && !coreScripted && !coreWide && !coreJudged && MeasuresFinishes() && CudaCoreFinishSearchKernel() != nullptr && CudaCoreFinishTableSearchKernel() != nullptr;
        // (The wheels' own material, which a script may write, plays no part: only a contact that the car does not absorb asks for it, and
        // the core takes such a car's searches not at all, nor scripts that handle contacts.)
        coreConstants = std::make_unique<CoreConstants>();
        std::memcpy(coreConstants->configuration, car.data(), std::min(kept, CoreConstants::Room));
        nearlist::AnyShapes *const any = coreWide ? &coreConstants->any : nullptr;
        if (!nearlist::MakeCar(car.data(), coreConstants->car, any)) return refuse("the car");
        // The cars that race clips put in its place, if they do not look the same to the contacts. (The lists are made for the largest.)
        std::vector<nearlist::Kind> kinds;
        // How far from its place a car reaches, for the blocks that move: its wheels may hang lower than they rest.
        moverReach = 0.0f;
        const auto farthest = [&](const nearlist::Car &its) {
            float squares = 0.0f;
            for (int a = 0; a < 3; ++a) { const float far = std::max(std::fabs(its.low[a]), std::fabs(its.high[a])); squares += far * far; }
            moverReach = std::max(moverReach, std::sqrt(squares) + 2.0f * its.wheelHalf + 2.0f);
        };
        farthest(coreConstants->car);
        for (std::uint32_t setup = 0u; setup < packed.raceClips.setupCount; ++setup) {
            kinds.emplace_back();
            std::memset(static_cast<void *>(&kinds.back()), 0, sizeof(nearlist::Kind));
            nearlist::Car &its = kinds.back().car, &usual = coreConstants->car;
            if (!nearlist::MakeCar(reinterpret_cast<const CudaPackedStaticConfigurationHeader *>(car.data()) + setup, its, &kinds.back().any)) return refuse("a car of the clips");
            farthest(its);
            usual.reach = std::max(usual.reach, its.reach); usual.flatness = std::max(usual.flatness, its.flatness);
            usual.plain |= its.plain & 0xff00u;   // (whether any of them has spheres)
        }
        if (std::all_of(kinds.begin(), kinds.end(), [&](const nearlist::Kind &one) { return std::memcmp(&one, &kinds[0], sizeof one) == 0; }) || kinds.size() > 65535u) {
            if (kinds.size() > 65535u) return refuse("clips with too many cars");
            kinds.clear();
        }
        coreSubsteps = 0.01f / configuration.branchState.body.parameters.maxStepDistance;
        coreConstants->answer = nearlist::MakeAnswer(car.data(), configuration.branchState);
        coreConstants->drive = nearlist::MakeDrive(car.data(), configuration.branchState, any);
        std::vector<nearlist::Drive> drives;
        if (clips) drives = nearlist::MakeClipDrives(car.data(), configuration.branchState, any, coreBodies);
        if (clips && !coreScripted) FillClipCars(*coreConstants, car.data(), drives, coreBodies);
        if (coreConstants->clipCars.table != 0u) drives.clear();
        coreClips = coreConstants->clipCars.table != 0u && !judged && !movers;
        coreConstants->any.configuration = configuration.deviceStaticConfiguration;
        static std::atomic<std::uint64_t> searches{0u};
        coreId = ++searches;
        std::string ignored;
        if (CoreKernel() == nullptr || !CarOrderMayRun()) return refuse("no safe size of the scratch memory on this card");
        coreSmallBlocks = properties.major < 7;
        if (!built.good || !LoadSimulationKernelMetrics(CoreKernel(), properties, &coreKernelMetrics, &ignored, &coreStep)) return refuse(built.good ? "the kernel" : built.why);
#if !defined(__HIP_PLATFORM_AMD__)
        coreStack = coreKernelMetrics.localBytesPerThread;
        cardThreads = static_cast<std::uint64_t>(properties.multiProcessorCount) * properties.maxThreadsPerMultiProcessor;
        std::size_t unused = 0u, all = 0u;
        if (cudaGetDevice(&coreDevice) == cudaSuccess && cudaMemGetInfo(&unused, &all) == cudaSuccess &&
            !GpuStacksLeaveRoom(coreStack, StackTaken(coreDevice).load(), simulationKernelMetrics.localBytesPerThread, cardThreads, unused)) return refuse("its stack leaves too little memory");
#endif
#if FOREVERVALIDATOR_CORE_MAP
        // (clips whose cars all have the same shapes; and no surface turned by what is no rotation: the table's rooms know nothing of these.
        // Not on cards before the RTX 30: their warps go in step, eight a block (step.cuh), which the table's kernel does not)
        const bool tabled = properties.major >= 8 && !coreScripted && !coreJudged && (!coreWide || (coreClips && kinds.empty()) || !coreRich) && !made->skewed && std::getenv("FOREVERVALIDATOR_NO_CORE_MAP") == nullptr && CoreTableKernel() != nullptr && MapFillMayRun() &&
                LoadSimulationKernelMetrics(CoreTableKernel(), properties, &coreTableMetrics, &ignored);
        if (tabled) { tableConstants = std::make_unique<CoreConstants>(*coreConstants); nearlist::TableCar(tableConstants->car); }
        if (std::getenv("FOREVERVALIDATOR_CORE_SAYS") != nullptr) std::fprintf(stderr, "core: %s%s%s%s, %zu sets of shapes, spheres %x, %d of eight shapes, table %d\n", coreWide ? "wide" : coreJudged ? "plain judged" : coreFinishes ? "plain finish" : "plain", coreRich ? " rich" : "", coreClips ? " clips" : "", made->skewed ? " skewed" : "", kinds.size(), coreConstants->car.plain >> 8u, 4 + nearlist::ShapeThere(coreConstants->car, 4u) + nearlist::ShapeThere(coreConstants->car, 5u) + nearlist::ShapeThere(coreConstants->car, 6u) + nearlist::ShapeThere(coreConstants->car, 7u), tabled ? 1 : 0);
#endif
        coreScene = nearlist::SceneOf(nullptr, nullptr, nullptr, built.root, scene.data(), configuration.deviceScene);
        const nearlist::MoverRows rows = nearlist::RowsOfMovers(scene.data(), built, configuration.branchState.raceClips.blockClockMs, configuration.tickDurationMs, movers ? static_cast<std::uint32_t>(configuration.baselineTicks.size()) + 1u : 0u);
        moverBoxes = static_cast<std::uint32_t>(built.movers.size()); moverFirstMs = rows.firstMs; moverStepMs = rows.stepMs; moverRows = rows.count;
        const std::size_t surfaces = built.ground.size() * 4u / sizeof(nearlist::Ground);
        ShareCars();
        if (!coreNodes.Allocate(built.nodes.size()) || !coreOrder.Allocate(built.order.size()) || !coreGround.Allocate(surfaces) || !coreDrives.Allocate(drives.size()) || !coreKinds.Allocate(kinds.size()) || !coreMovers.Allocate(rows.boxes.size()) ||
            (!rows.boxes.empty() && cudaMemcpy(coreMovers.Get(), rows.boxes.data(), coreMovers.Bytes(), cudaMemcpyHostToDevice) != cudaSuccess) ||
            !AllocateCoreCars(configuration.maximumBatchSize, coreCold, coreRecords, carOrder, coreNear) ||
            cudaMemcpy(coreNodes.Get(), built.nodes.data(), coreNodes.Bytes(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(coreOrder.Get(), built.order.data(), coreOrder.Bytes(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(coreGround.Get(), built.ground.data(), coreGround.Bytes(), cudaMemcpyHostToDevice) != cudaSuccess ||
            (!kinds.empty() && cudaMemcpy(coreKinds.Get(), kinds.data(), coreKinds.Bytes(), cudaMemcpyHostToDevice) != cudaSuccess) ||
            (!drives.empty() && cudaMemcpy(coreDrives.Get(), drives.data(), coreDrives.Bytes(), cudaMemcpyHostToDevice) != cudaSuccess)) {
            static_cast<void>(cudaGetLastError());
            coreNodes.Reset(); coreOrder.Reset(); coreGround.Reset(); coreDrives.Reset(); coreKinds.Reset(); coreMovers.Reset(); coreNear.Reset(); coreCold.Reset(); coreRecords.Reset(); carOrder.Reset();
            // (once more when there is more of it: Mend)
            if (coreLater == nullptr) coreLater = std::make_unique<CudaPackedStaticConfigurationHeader>(packed);
            coreTriedAt = std::chrono::steady_clock::now();
            return refuse("memory");
        }
        usesCore = true;
        coreLater.reset();
        ShareScratch();
#if FOREVERVALIDATOR_CORE_MAP
        if (!tabled) return;
        CoreMapUse::Key key;
        if (cudaGetDevice(&key.device) != cudaSuccess) return;
        std::memcpy(key.scene, made->hash, sizeof key.scene);
        std::uint64_t its[2] = {};
        MixCore(its, &coreConstants->car, sizeof coreConstants->car);
        key.car = its[0] ^ its[1];
        coreMapSource.reset(new CoreMapSource{made, key});
        if (AlwaysByTable() || !coreDriven.Allocate(SlicedLaunch::kSlots)) return;
        coreWay = cuda::CoreWay::Of({{static_cast<std::uint64_t>(key.device) << 8u | (coreWide ? 1u : 0u) | (coreClips ? 2u : 0u) | (coreRich ? 4u : 0u) | (coreFinishes ? 8u : 0u), key.scene[0], key.scene[1], key.car,
                                      static_cast<std::uint64_t>(configuration.branchTimeMs) << 32u | static_cast<std::uint32_t>(timelineTickCount), CoreLanes()}}, TableLikely);
#endif
    }
#if FOREVERVALIDATOR_CORE_MAP
    // Where the baseline goes: from its snapshots, if there are any.
    std::vector<GmVec3> BaselinePath() const {
        std::vector<GmVec3> path{configuration.branchState.body.current.position};
        for (std::uint32_t record = 1u; record < snapshotCount; ++record) {
            GmVec3 at{};
            if (cudaMemcpy(&at, snapshotWords.Get() + record * std::size_t{SimulationRecordWords()} + 2u + offsetof(CudaCandidatePhysicsState, body.current.position) / 4u, sizeof at, cudaMemcpyDeviceToHost) != cudaSuccess) break;
            path.push_back(at);
        }
        return path;
    }
    // The table is made or taken over before a batch, when the session's own memory is all there: before the first slice is measured, whose launch it would lengthen otherwise.
    template <typename Cancelled>
    void MakeCoreMap(const Cancelled &cancelled) {
        if (coreMapSource != nullptr && coreMap.Get() == nullptr && (coreWay == nullptr || coreWay->WantsTable())) {
            const CoreMapSource *const source = coreMapSource.get();
            const auto began = std::chrono::steady_clock::now();
            const std::vector<GmVec3> path = BaselinePath();
            coreMap.Take(source->key, path, [&](CoreMap &map) { return map.Make(source->made->scene.data(), source->made->built, coreConstants->car, path); });
            if (coreMap.Get() != nullptr && !coreMap.Get()->Fill(path, cancelled)) coreMap.Give(true);
            if (std::getenv("FOREVERVALIDATOR_CORE_SAYS") != nullptr) {
                std::fprintf(stderr, "map table: %s after %.1f ms, a run of %zu places, %u blocks\n", coreMap.Get() != nullptr ? "there" : "none", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count(), path.size(), coreMap.Get() != nullptr ? coreMap.Get()->Blocks() : 0u);
            }
            if (coreWay == nullptr) coreMapSource.reset();   // (asked for once)
            else if (coreMap.Get() == nullptr) coreWay->Without();
        }
    }
    // The table for a launch, with the blocks that cars have asked for.
    void PrepareCoreMap(nearlist::MapTable &to) {
        if (coreMap.Get() == nullptr) return;
        if (!coreMap.Get()->Fill()) { coreMap.Give(true); static_cast<void>(cudaGetLastError()); return; }
        to = coreMap.Get()->Table();
    }
#endif
#endif
    DeviceAllocation<std::uint32_t> captureResume;
    // The scripts of the candidates and at the branch, for a map with any.
    DeviceAllocation<std::uint32_t> scriptWords;
    DeviceAllocation<std::uint32_t> scriptStart;
    std::uint32_t scriptMemoryWords = 0u;
    // A script may use 256 KB of stack, and hardly one uses 1.
    std::uint32_t scriptStackWords = 1024u;
    CudaCandidateScripts globalBestScripts;

    // Of the map table's fillings (of 256 blocks at the most, four kernels one after the other), as far as this session has seen.
    double LongestFilling() const {
#if FOREVERVALIDATOR_SEARCH_CORE && FOREVERVALIDATOR_CORE_MAP
        if (coreMap.Get() != nullptr) return coreMap.Get()->LongestFilling();
#endif
        return 0.0;
    }
    bool Scripted() const { return configuration.scripts.has_value(); }

    CudaRaceScriptPlaces ScriptPlaces() const {
        return PlaceCudaRaceScripts(
                *configuration.scripts, scriptMemoryWords,
                // (the core goes back to where its turn began, and has small memories twice anyway: ScriptsAtHand)
                (FOREVERVALIDATOR_SEARCH_CORE != 0 && scriptMemoryWords > 1024u) ||
                configuration.evaluator.kind ==
                        CudaSearchEvaluatorKind::FinishTime, scriptStackWords);
    }
    CudaRaceScriptLaunch ScriptLaunch() const {
        CudaRaceScriptLaunch launch;
        if (!Scripted()) return launch;
        launch.places = ScriptPlaces();
        launch.words = scriptWords.Get();
        launch.start = scriptStart.Get();
        return launch;
    }
    // What the session would hold without anything run ahead.
    std::uint64_t AskedBytes() const {
        const std::uint64_t more = BatchBytes(configuration.maximumBatchSize) - BatchBytes(askedBatchSize);
        return more < residentBytes ? residentBytes - more : residentBytes;
    }
    // The words of the scripts for so many candidates.
    std::size_t ScriptWords(std::size_t candidates) const {
        return Scripted() ? candidates * ScriptPlaces().words : 0u;
    }
    // a slice's running word (SlicedLaunch), and the host's copy
    DeviceAllocation<std::uint32_t> sliceRunning;
    PinnedWords sliceRunningHost;
    // SliceTimer's units in a millisecond, and SlicedLaunch's scales of the
    // simulation's and the capture's time limits
    double timerTicksPerMillisecond = 1.0e6;
    double simulationTimeScale = 1.0;
    double baselineTimeScale = 1.0;   // (the baseline alone: its launches say nothing of a full batch's)
    double presentTimeScale = 1.0;   // (MoverWay::Present's)
    double captureTimeScale = 1.0;
    MappedCancellation cancellation;
    DeviceAllocation<DeviceSample> globalBestSample;
    DeviceAllocation<std::uint64_t> globalBestRows;   // (MoreRowWords)
    DeviceAllocation<CudaCandidateState> globalBestState;
    DeviceAllocation<CudaSearchInputEvent> globalBestInputs;
    DeviceAllocation<std::uint32_t> globalBestEventCount;
    DeviceAllocation<std::uint32_t> globalBestMutationCount;
    DeviceAllocation<DeviceBatchSummary> summary;

    void UpdateResidentBytes() {
        residentBytes = 0u;
#if defined(CORE_SAYS_SAMPLES)
        const bool says = std::getenv("FOREVERVALIDATOR_CORE_MEMORY") != nullptr;
        if (says) std::fprintf(stderr, "MEMORY of %u attempts, %u inputs each, %u lanes with scratch\n", static_cast<unsigned>(configuration.maximumBatchSize), static_cast<unsigned>(configuration.maximumEventCount), scratchLanes);
#define ADD_BYTES(member) (residentBytes += member.HeldBytes(), says && member.HeldBytes() != 0u ? std::fprintf(stderr, "MEMORY %zu " #member "\n", static_cast<std::size_t>(member.HeldBytes())) : 0)
#else
#define ADD_BYTES(member) residentBytes += member.HeldBytes()
#endif
        ADD_BYTES(branchState);
        ADD_BYTES(mutableBoundaryControls);
        ADD_BYTES(baselineTicks);
        ADD_BYTES(baselineInputs);
        ADD_BYTES(modifiers);
        ADD_BYTES(mutationSegments);
        ADD_BYTES(smoothWeights);
        ADD_BYTES(evaluator);
        ADD_BYTES(distanceBounds);
        ADD_BYTES(triggerTables);
        ADD_BYTES(aroundWallsTables);
        ADD_BYTES(temporalHistories);
        ADD_BYTES(condition);
        ADD_BYTES(capturedWinnerState);
        ADD_BYTES(scoringReadFields);
        ADD_BYTES(scoringReadings);
        ADD_BYTES(candidateBestSamples);
        ADD_BYTES(finishRefinements);
        ADD_BYTES(finishCheckpointStates);
        ADD_BYTES(finishCheckpointTicks);
        ADD_BYTES(finishBests);
        ADD_BYTES(finishesLeft);
        ADD_BYTES(randomStateWords);
        ADD_BYTES(candidateEvents);
        ADD_BYTES(compactInputIndices);
        ADD_BYTES(compactInputOffsets);
        ADD_BYTES(candidateInputValues);
        ADD_BYTES(temporaryEvents);
        ADD_BYTES(passBaselineEvents);
        ADD_BYTES(eligibleIndices);
        ADD_BYTES(sharedEligibleIndices);
        ADD_BYTES(sparseReferences);
        ADD_BYTES(sparseSnapshotReferences);
        ADD_BYTES(sparseEdits);
        ADD_BYTES(sparseScratchEdits);
        ADD_BYTES(editBacking);
        ADD_BYTES(eventCounts);
        ADD_BYTES(mutationCounts);
        ADD_BYTES(statuses);
        ADD_BYTES(activeCandidates);
        ADD_BYTES(batchTally);
        ADD_BYTES(startTicks);
        ADD_BYTES(alikeWords);
        ADD_BYTES(drivingCandidates);
        ADD_BYTES(laneOrder);
        ADD_BYTES(startKeys);
        ADD_BYTES(startCounts);
        ADD_BYTES(snapshotWords);
        ADD_BYTES(snapshotHistories);
        ADD_BYTES(snapshotRunning);
        ADD_BYTES(snapshotScripts);
        ADD_BYTES(poolTaken);
        ADD_BYTES(aheadFacts);
        ADD_BYTES(poolLanes);
        ADD_BYTES(reducedBest);
        ADD_BYTES(chunkBests);
        ADD_BYTES(collisionScratch);
        ADD_BYTES(shapeCollisionScratch);
        ADD_BYTES(shapeWorldScratch);
        ADD_BYTES(movingBoundsScratch);
        ADD_BYTES(surfaceHitScratch);
        ADD_BYTES(meshRangeScratch);
        ADD_BYTES(meshCellScratch);
        ADD_BYTES(responseOrderScratch);
        ADD_BYTES(simulationResume);
#if FOREVERVALIDATOR_SEARCH_CORE
        ADD_BYTES(coreNodes);
        ADD_BYTES(coreOrder);
        ADD_BYTES(coreGround);
        ADD_BYTES(coreDrives);
        ADD_BYTES(coreKinds);
        ADD_BYTES(coreMovers);
        ADD_BYTES(coreNear);
        ADD_BYTES(coreCold);
        ADD_BYTES(coreRecords);
        ADD_BYTES(carOrder);
#endif
        ADD_BYTES(captureResume);
        ADD_BYTES(scriptWords);
        ADD_BYTES(scriptStart);
        ADD_BYTES(sliceRunning);
        ADD_BYTES(cancellation);
        ADD_BYTES(globalBestSample);
        ADD_BYTES(globalBestRows);
        ADD_BYTES(globalBestState);
        ADD_BYTES(globalBestInputs);
        ADD_BYTES(globalBestEventCount);
        ADD_BYTES(globalBestMutationCount);
        ADD_BYTES(summary);
#undef ADD_BYTES
        winnerSelectionBytes =
                candidateBestSamples.Bytes() +
                reducedBest.Bytes() +
                chunkBests.Bytes();
        const std::size_t perCandidate =
                candidateBestSamples.Bytes() + finishRefinements.Bytes() +
                finishCheckpointStates.Bytes() +
                finishCheckpointTicks.Bytes() + randomStateWords.Bytes() +
                candidateEvents.Bytes() + candidateInputValues.Bytes() +
                temporaryEvents.Bytes() + passBaselineEvents.Bytes() +
                eligibleIndices.Bytes() + sparseReferences.Bytes() +
                sparseSnapshotReferences.Bytes() + sparseEdits.Bytes() +
                sparseScratchEdits.Bytes() + editBacking.Bytes() +
                eventCounts.Bytes() + mutationCounts.Bytes() +
                statuses.Bytes() + activeCandidates.Bytes() +
                startTicks.Bytes() + alikeWords.Bytes() + drivingCandidates.Bytes() + laneOrder.Bytes() + startKeys.Bytes() +
                scriptWords.Bytes() +
                temporalHistories.Bytes();
        bytesPerCandidate = perCandidate / configuration.maximumBatchSize + 1u;
        const std::size_t making = randomStateWords.Bytes() + sparseSnapshotReferences.Bytes() + sparseScratchEdits.Bytes() + (sparseMutationPipeline ? eligibleIndices.Bytes() : 0u);
        bytesPerMade = making / GenerationWorkers(configuration.maximumBatchSize) + 1u;
        bytesPerSlot = (perCandidate - making) / configuration.maximumBatchSize + 1u;
    }

    // The scratch memory of one lane; a lane alone holds a whole tile's.
    static std::uint64_t LaneBytes(std::uint32_t shapes) {
        using namespace cuda::collision;
        const std::uint64_t tiled =
                static_cast<std::uint64_t>(sizeof(CudaCollisionSearchTile)) *
                (CollisionCapacity + ShapeCollisionCapacity);
        return (tiled + CudaCollisionSearchTileWidth - 1u) /
                        CudaCollisionSearchTileWidth +
                static_cast<std::uint64_t>(shapes) *
                        (sizeof(GmIso4) + sizeof(GmBoxAligned)) +
                static_cast<std::uint64_t>(SurfaceHitCapacity) *
                        (sizeof(CudaCollisionSurfaceHit) +
                         sizeof(CudaCollisionMeshRange)) +
                static_cast<std::uint64_t>(NearCellStorageWords) *
                        sizeof(std::uint32_t) +
                static_cast<std::uint64_t>(CollisionCapacity) *
                        sizeof(std::uint16_t);
    }

    static std::size_t AlignStorage(
            std::size_t offset,
            std::size_t alignment) {
        return (offset + alignment - 1u) &
                ~(alignment - 1u);
    }

    static std::size_t EditStorageSize(
            std::uint32_t candidateStride,
            std::uint32_t outputCapacity,
            std::uint32_t suppressedCapacity,
            bool packed) {
        const std::size_t outputs =
                static_cast<std::size_t>(candidateStride) *
                outputCapacity;
        const std::size_t suppressed =
                static_cast<std::size_t>(candidateStride) *
                suppressedCapacity;
        std::size_t offset = 0u;
        const auto add = [&](std::size_t count,
                             std::size_t size,
                             std::size_t alignment) {
            offset = AlignStorage(offset, alignment);
            offset += count * size;
        };
        add(candidateStride, sizeof(std::uint32_t),
            alignof(std::uint32_t));
        add(candidateStride, sizeof(std::uint32_t),
            alignof(std::uint32_t));
        add(outputs, sizeof(std::uint32_t),
            alignof(std::uint32_t));
        add(outputs, sizeof(std::int32_t),
            alignof(std::int32_t));
        if (packed) {
            add(outputs, sizeof(std::uint8_t),
                alignof(std::uint8_t));
        } else {
            add(outputs, sizeof(std::uint32_t),
                alignof(std::uint32_t));
            add(outputs, sizeof(std::uint32_t),
                alignof(std::uint32_t));
        }
        add(outputs, sizeof(std::int32_t),
            alignof(std::int32_t));
        add(suppressed,
            packed ? sizeof(std::uint16_t)
                   : sizeof(std::uint32_t),
            packed ? alignof(std::uint16_t)
                   : alignof(std::uint32_t));
        return offset;
    }

    cuda::candidate_events::CoalescedEditStorage CandidateEdits(
            std::uint32_t candidateStride) const {
        if (!compactEditPipeline) {
            return {};
        }
        std::byte *base = editStorageAliasesTemporary
                ? reinterpret_cast<std::byte *>(
                          temporaryEvents.Get())
                : editBacking.Get();
        std::size_t offset = 0u;
        const auto take = [&](std::size_t count,
                              std::size_t size,
                              std::size_t alignment) {
            offset = AlignStorage(offset, alignment);
            std::byte *result = base + offset;
            offset += count * size;
            return result;
        };
        const std::size_t outputs =
                static_cast<std::size_t>(candidateStride) *
                editCapacity;
        const std::size_t suppressed =
                static_cast<std::size_t>(candidateStride) *
                eraseCapacity;
        cuda::candidate_events::CoalescedEditStorage storage;
        storage.counts = reinterpret_cast<std::uint32_t *>(
                take(candidateStride, sizeof(std::uint32_t),
                     alignof(std::uint32_t)));
        storage.erasedCounts =
                reinterpret_cast<std::uint32_t *>(
                        take(candidateStride,
                             sizeof(std::uint32_t),
                             alignof(std::uint32_t)));
        if (packedEditStorage) {
            storage.packedOutputActions =
                    reinterpret_cast<std::uint32_t *>(
                            take(outputs, sizeof(std::uint32_t),
                                 alignof(std::uint32_t)));
        } else {
            storage.outputIndices =
                    reinterpret_cast<std::uint32_t *>(
                            take(outputs, sizeof(std::uint32_t),
                                 alignof(std::uint32_t)));
        }
        storage.times = reinterpret_cast<std::int32_t *>(
                take(outputs, sizeof(std::int32_t),
                     alignof(std::int32_t)));
        if (packedEditStorage) {
            storage.packedValueKinds =
                    reinterpret_cast<std::uint8_t *>(
                            take(outputs, sizeof(std::uint8_t),
                                 alignof(std::uint8_t)));
        } else {
            storage.actions =
                    reinterpret_cast<std::uint32_t *>(
                            take(outputs, sizeof(std::uint32_t),
                                 alignof(std::uint32_t)));
            storage.valueKinds =
                    reinterpret_cast<std::uint32_t *>(
                            take(outputs, sizeof(std::uint32_t),
                                 alignof(std::uint32_t)));
        }
        storage.values = reinterpret_cast<std::int32_t *>(
                take(outputs, sizeof(std::int32_t),
                     alignof(std::int32_t)));
        if (packedEditStorage) {
            storage.packedErasedSourceIndices =
                    reinterpret_cast<std::uint16_t *>(
                            take(suppressed,
                                 sizeof(std::uint16_t),
                                 alignof(std::uint16_t)));
        } else {
            storage.erasedSourceIndices =
                    reinterpret_cast<std::uint32_t *>(
                            take(suppressed,
                                 sizeof(std::uint32_t),
                                 alignof(std::uint32_t)));
        }
        storage.candidateStride = candidateStride;
        storage.editCapacity = editCapacity;
        storage.eraseCapacity = eraseCapacity;
        return storage;
    }

    sparse_events::Storage SparseCandidateEvents(
            std::uint32_t candidateStride) const {
        if (!sparseMutationPipeline) {
            return {};
        }
        return {
                sparseReferences.Get(),
                sparseSnapshotReferences.Get(),
                sparseEdits.Get(),
                sparseScratchEdits.Get(),
                candidateStride,
                static_cast<std::uint32_t>(
                        configuration.maximumEventCount),
                sparseEditCapacity, madeAtOnce, narrowReferences, listsTogether};
    }

    // The candidates' states carry stunts (CudaSearchStuntState).
    bool SimulatesStunts() const {
        if (!configuration.branchState.stuntsEnabled) return false;
        // (the map's scripts may read them too)
        return ReadsStuntPoints(configuration.evaluator, configuration.condition) ||
                (Scripted() && configuration.evaluator.kind != CudaSearchEvaluatorKind::FinishTime);
    }

    bool Sliced() const {
        return configuration.launchMilliseconds > 0.0 ||
                configuration.launchTicksForTesting != 0u;
    }

    // The simulation's blocks the GPU runs at once.
    std::uint32_t ResidentBlocks() const {
        return std::max<std::uint32_t>(
                1u, simulationKernelMetrics.activeBlocksPerMultiprocessor *
                            multiprocessorCount);
    }

    // The memory that may be taken now (gpu_memory_budget.h's reserve left alone); no limit where the card does not say.
    static std::size_t MemoryRoom() {
        std::size_t available = 0u, total = 0u;
        if (cudaMemGetInfo(&available, &total) != cudaSuccess) return SIZE_MAX;
        available = CardFreeMemory(available);
        if (const ReusedDeviceMemory *const reused = ReusedDeviceMemory::Current()) available = std::min(available + reused->Bytes(), total);
        const std::size_t kept = static_cast<std::size_t>(GpuMemoryKeptFree(total, available + GpuSearchMemoryHeld()));
        return available > kept ? available - kept : 0u;
    }

    // The candidates of a batch that need scratch memory at once: a launch
    // has no more blocks than the GPU runs at once (CandidatePool).
    std::uint32_t ScratchLanes(std::uint32_t candidates) const {
        if (FOREVERVALIDATOR_SEARCH_POOL == 0) return candidates;
        // (whole blocks: the last one, too, takes blocks full of candidates)
        const std::uint64_t blocks = (static_cast<std::uint64_t>(candidates) +
                                      SimulationBlockSize - 1u) /
                SimulationBlockSize;
        std::uint32_t most = ResidentBlocks();
#if FOREVERVALIDATOR_SEARCH_CORE
        // (the core has no use for it, and leaves few ticks to the present kernel. It is by far the most of a session's memory: 1.6 GB on a RTX 5060)
        if (usesCore) most = std::max(1u, most / coreScratchShare);
#endif
        return static_cast<std::uint32_t>(
                std::min<std::uint64_t>(blocks, most) *
                SimulationBlockSize);
    }

#if FOREVERVALIDATOR_SEARCH_CORE
    // Near blocks that move, cars by the thousand wait for the present kernel: warps full of them.
    std::uint32_t ColdCars() const {
        static const char *const said = std::getenv("FOREVERVALIDATOR_CORE_COLD_CARS");
        if (said != nullptr) return std::max(1u, static_cast<std::uint32_t>(std::strtoul(said, nullptr, 10)));
        return moverBoxes != 0u ? SimulationBlockSize : FOREVERVALIDATOR_CORE_COLD_CARS;
    }
#if !defined(__HIP_PLATFORM_AMD__)
    // The largest stack that a launch of this process made the card's driver take (gpu_memory_budget.h), and the threads that the card can hold.
    static std::atomic<std::uint64_t> &StackTaken(int device) {
        static std::array<std::atomic<std::uint64_t>, 64u> taken{};
        return taken[static_cast<std::size_t>(device) % taken.size()];
    }
    std::uint64_t coreStack = 0u, cardThreads = 0u;
    int coreDevice = 0;
    // The core's stack is larger than that of the kernel that drives the baseline: it is taken before that, by a launch without cars, so that
    // the first batch is sized by what is left. Where the card has no room for it the session goes on without the core. (False: nor for that.)
    bool TakeCoreStack() {
        if (!usesCore || coreStack <= StackTaken(coreDevice).load()) return true;
        CoreArguments a{};
        a.evaluator = evaluator.Get();
        a.candidateBestSamples = candidateBestSamples.Get();
        cudaError_t error = cudaMemset(coreCold.Get(), 0, 8u * sizeof(std::uint32_t));
        a.goesOn = coreCold.Get(); a.cold = a.goesOn + 1u; a.turns = a.goesOn + 2u; a.running = a.goesOn + 4u;
        std::tuple<CoreArguments> arguments(a);
        if (error == cudaSuccess) error = LaunchRuntimeKernelImpl(CoreKernel(), 1u, coreStep * CoreBlockSize, arguments, std::index_sequence_for<CoreArguments>{}, CoreSharedBytes(coreStep));
        if (error == cudaSuccess) error = cudaDeviceSynchronize();
        if (error == cudaSuccess) {
            StackTaken(coreDevice) = coreStack;
            return true;
        }
        static_cast<void>(cudaGetLastError());
        if (std::getenv("FOREVERVALIDATOR_CORE_SAYS") != nullptr) std::fprintf(stderr, "no search core: its stack (%s)\n", cudaGetErrorString(error));
        usesCore = false;
        coreNodes.Reset(); coreOrder.Reset(); coreGround.Reset(); coreDrives.Reset(); coreKinds.Reset(); coreMovers.Reset(); coreNear.Reset(); coreCold.Reset(); coreRecords.Reset(); carOrder.Reset();
        return ScratchLanes(configuration.maximumBatchSize) == scratchLanes || ResizeBatchCapacity(configuration.maximumBatchSize, nullptr, true);
    }
#endif
    // The present kernel's part of the GPU while the core does nearly all: less where it would take more than an eighth of the memory
    // that may be taken (460 MB of a RTX 5060, as much as 100,000 attempts). With blocks that move whole batches may be its own (MoverWay):
    // all of the GPU, or as much as a third of the memory allows.
    void ShareScratch() {
        coreScratchShare = moverBoxes != 0u ? 1u : FOREVERVALIDATOR_CORE_SCRATCH_SHARE;
        const std::size_t most = MemoryRoom() / (moverBoxes != 0u ? 3u : 8u);
        while (coreScratchShare < 256u && std::uint64_t{ResidentBlocks() / coreScratchShare} * SimulationBlockSize * LaneBytes(collisionShapeCount) > most) coreScratchShare *= 2u;
    }
#endif

    // What a session that ran short of memory lacks, once there is more: whether it can run. (Without the core a batch of whole races took
    // 38 s in place of 0.4: worth up to 2 s of waiting for what others may only take for a moment, once.)
    bool Mend(const std::function<bool()> &cancellationRequested) {
        if (batchBuffersLost && !ResizeBatchCapacity(configuration.maximumBatchSize, nullptr)) return false;
#if FOREVERVALIDATOR_SEARCH_CORE
        if (coreLater != nullptr && (!coreWaited || std::chrono::steady_clock::now() - coreTriedAt >= std::chrono::seconds(2))) {
            const CudaPackedStaticConfigurationHeader packed = *coreLater;
            int device = 0;
            cudaDeviceProp properties{};
            for (std::uint32_t tries = coreWaited ? 1u : 9u; tries != 0u && !usesCore; --tries) {
                if (cudaGetDevice(&device) == cudaSuccess && cudaGetDeviceProperties(&properties, device) == cudaSuccess) PrepareCore(packed, properties);
                if (usesCore || tries == 1u || (cancellationRequested && cancellationRequested())) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
            coreWaited = !usesCore;
            coreTriedAt = std::chrono::steady_clock::now();
            if (usesCore) {
                ahead.Drop();
                UpdateResidentBytes();
            }
        }
#endif
        return true;
    }

    // How many times the GPU's fill of blocks a launch of so many is.
    std::uint64_t Rounds(std::uint32_t blocks) const {
        return (blocks + ResidentBlocks() - 1u) / ResidentBlocks();
    }

    // A slice's limits for a launch of this many blocks: the launch time
    // shared by the rounds of blocks the GPU runs one after the other.
    SliceLimits Limits(std::uint32_t blocks) const {
        SliceLimits limits;
        if (configuration.launchTicksForTesting != 0u) {
            limits.ticks = configuration.launchTicksForTesting;
            return limits;
        }
        const std::uint64_t rounds = Rounds(blocks);
        limits.time = std::max<std::uint64_t>(
                1u,
                static_cast<std::uint64_t>(
                        configuration.launchMilliseconds *
                        timerTicksPerMillisecond /
                        static_cast<double>(rounds)));
        return limits;
    }

    SliceLimits SimulationLimits(std::uint32_t blocks, [[maybe_unused]] bool pooled) const {
#if FOREVERVALIDATOR_SEARCH_CORE
        // (the core kernel's launch is never more than the GPU's fill)
        if (usesCore && pooled) return Limits(1u);
#endif
        return Limits(blocks);
    }

    // The words of simulationResume for this many lanes: the records that a
    // slice reads, and those it writes.
    std::size_t SimulationResumeSlots(std::size_t lanes) const {
        if (!Sliced()) {
            return 0u;
        }
#if FOREVERVALIDATOR_SEARCH_CORE
        if (usesCore && moverBoxes == 0u) lanes = 1u;   // (the baseline's; the others' are coreRecords, but those of MoverWay::Present)
#endif
        return 2u * lanes * SimulationRecordWords();
    }

    template <
            CudaHandlingSpecialization Handling,
            bool EightOrderedEllipsoids>
    const void *SimulationKernel() const {
        if constexpr (Handling == CudaHandlingSpecialization::Generic) {
            if (Scripted()) {
                return CudaScriptSearchKernel(SimulatesStunts(),
                                              EightOrderedEllipsoids);
            }
        }
        if (SimulatesStunts()) {
            return reinterpret_cast<const void *>(
                    SimulateSearchCandidatesKernel<
                            CudaSearchStuntState,
                            true,
                            Handling,
                            EightOrderedEllipsoids,
                            false>);
        }
        return reinterpret_cast<const void *>(
                SimulateSearchCandidatesKernel<
                        CudaCandidatePhysicsState,
                        false,
                        Handling,
                        EightOrderedEllipsoids,
                        false>);
    }

    template <CudaHandlingSpecialization Handling>
    const void *SimulationKernelForShapes() const {
        return eightOrderedEllipsoids
                ? SimulationKernel<Handling, true>()
                : SimulationKernel<Handling, false>();
    }

    const void *SelectedSimulationKernel() const {
        return handlingSpecialization ==
                        CudaHandlingSpecialization::GearedDriveWater
                ? SimulationKernelForShapes<
                          CudaHandlingSpecialization::GearedDriveWater>()
                : SimulationKernelForShapes<
                          CudaHandlingSpecialization::Generic>();
    }

    bool LoadSimulationKernelMetrics(
            const void *kernel,
            const cudaDeviceProp &properties,
            SimulationKernelMetrics *metrics,
            std::string *diagnostic,
            std::uint32_t *warpsOfBlock = nullptr) {
        cudaFuncAttributes attributes{};
        cudaError_t error =
                cudaFuncGetAttributes(&attributes, kernel);
        if (error != cudaSuccess) {
            if (diagnostic != nullptr) {
                *diagnostic = CudaFailure(
                        "querying CUDA simulation kernel attributes",
                        error);
            }
            return false;
        }
        std::uint32_t blockSize = SimulationBlockSize;
        std::size_t sharedBytes = 0u;
        // (the core kernel: which of its versions the card runs is the
        // driver's choice, and its blocks are as large as its bounds say;
        // where they are not told, it is one warp)
        if (warpsOfBlock != nullptr) {
            const auto most = static_cast<std::uint32_t>(attributes.maxThreadsPerBlock);
            *warpsOfBlock = most <= 16u * CoreBlockSize ? std::max(1u, most / CoreBlockSize) : 1u;
#if defined(__HIPCC__)
            *warpsOfBlock = 1u;
#endif
            blockSize = *warpsOfBlock * CoreBlockSize;
            if (*warpsOfBlock > 1u) {
                sharedBytes = nearlist::SharedBytesOf(*warpsOfBlock, properties.major < 7);
                error = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sharedBytes));
            }
        }
        int activeBlocks = 0;
        if (error == cudaSuccess) error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &activeBlocks, kernel, blockSize, sharedBytes);
        if (error == cudaSuccess && activeBlocks == 0 && warpsOfBlock != nullptr) error = cudaErrorInvalidValue;   // (a multiprocessor has no room for a block)
        if (error != cudaSuccess) {
            if (diagnostic != nullptr) {
                *diagnostic = CudaFailure(
                        "querying CUDA simulation occupancy", error);
            }
            return false;
        }
        metrics->registersPerThread =
                static_cast<std::uint32_t>(attributes.numRegs);
        metrics->localBytesPerThread =
                static_cast<std::uint64_t>(
                        attributes.localSizeBytes);
        metrics->activeBlocksPerMultiprocessor =
                static_cast<std::uint32_t>(activeBlocks);
        metrics->theoreticalOccupancy =
                properties.maxThreadsPerMultiProcessor == 0
                ? 0.0
                : static_cast<double>(
                          activeBlocks * blockSize) /
                          properties.maxThreadsPerMultiProcessor;
        if (diagnostic != nullptr) {
            diagnostic->clear();
        }
        return true;
    }

#if defined(__HIP_PLATFORM_AMD__)
    // Every kernel this search can launch (hip_scratch_guard.h).
    bool KernelsMayRun(std::string *diagnostic) const {
        const void *finish = Scripted()
                ? CudaScriptFinishKernel(eightOrderedEllipsoids)
                : eightOrderedEllipsoids
                ? reinterpret_cast<const void *>(
                          RefineSearchFinishTimesKernel<
                                  CudaCandidatePhysicsState, false, true, false>)
                : reinterpret_cast<const void *>(
                          RefineSearchFinishTimesKernel<
                                  CudaCandidatePhysicsState, false, false, false>);
        const void *winner = Scripted()
                ? CudaScriptWinnerKernel()
                : reinterpret_cast<const void *>(
                          CaptureSearchWinnerStateKernel<false>);
#define K(kernel) reinterpret_cast<const void *>(kernel)
        return hip_scratch::Safe(
                {{"simulation", SelectedSimulationKernel()},
                 {"finish refinement", finish},
                 {"winner capture", winner},
                 {"seed", K(SeedCandidateBestSamplesKernel)},
                 {"mutation", K(GenerateSearchCandidatesKernel)},
                 {"edit encoding", K(EncodeSearchCandidateEditsKernel)},
                 {"batch counts", K(TallySearchBatchKernel)},
                 {"chunk bests", K(FindChunkBestsKernel)},
                 {"winner", K(SelectWinnerKernel)},
                 {"attempts run ahead", K(TellSearchSlotsKernel)},
                 {"controls", K(ReadCandidateControlsKernel)},
                 {"equal attempts", K(JoinAlikeCandidatesKernel)},
                 {"equal attempts' drivers", K(SettleAlikeCandidatesKernel)},
                 {"equal attempts' results", K(ShareCandidateResultsKernel)},
                 {"groups of attempts", K(GroupLanesKernel)},
                 {"places of attempts", K(PlaceLanesKernel)},
                 {"beginnings read", K(ReadBeginningsKernel)},
                 {"beginnings met", K(MeetInBeginningsKernel)},
                 {"beginnings left", K(LeaveBeginningsKernel)},
                 {"beginnings proved", K(ProveBeginningsKernel)},
                 {"forks sorted within", K(SortForksWithinKernel)},
                 {"forks sorted apart", K(SortForksApartKernel)},
                 {"forks placed", K(PlaceForksKernel)},
                 {"starts counted", K(CountStartsKernel)},
                 {"starts summed", K(SumStartsKernel)},
                 {"starts placed", K(PlaceStartsKernel)},
                 {"ordered winner", K(SelectOrderedWinnerKernel)},
                 {"scripted winner", K(SelectScriptedWinnerKernel)},
                 {"summary", K(FinalizeSearchBatchKernel)}},
                diagnostic);
#undef K
    }
#endif

    bool LoadSimulationKernelMetrics(std::string *diagnostic) {
#if defined(__HIP_PLATFORM_AMD__)
        if (!KernelsMayRun(diagnostic)) {
            return false;
        }
#endif
        int device = 0;
        cudaDeviceProp properties{};
        cudaError_t error = cudaGetDevice(&device);
        if (error == cudaSuccess) {
            error = cudaGetDeviceProperties(&properties, device);
        }
        if (error != cudaSuccess) {
            if (diagnostic != nullptr) {
                *diagnostic = CudaFailure(
                        "querying CUDA device properties", error);
            }
            return false;
        }
        multiprocessorCount =
                static_cast<std::uint32_t>(
                        properties.multiProcessorCount);
        timerTicksPerMillisecond = cuda::SliceTimerTicksPerMillisecond(device);
        if (timerTicksPerMillisecond <= 0.0) {
            if (diagnostic != nullptr) {
                *diagnostic = "querying the HIP wall clock's rate failed";
            }
            return false;
        }
        return LoadSimulationKernelMetrics(
                SelectedSimulationKernel(),
                properties,
                &simulationKernelMetrics,
                diagnostic);
    }

    bool ReserveBatchCapacity(
            std::uint32_t candidateCount,
            std::string *diagnostic) {
        if (candidateCount > configuration.maximumBatchSize) {
            // (what runs ahead gives its memory back first)
            if (configuration.maximumBatchSize > askedBatchSize) static_cast<void>(ResizeBatchCapacity(askedBatchSize, nullptr));
            bool grown = ResizeBatchCapacity(candidateCount, diagnostic);
#if FOREVERVALIDATOR_CORE_MAP
            if (!grown && coreMap.Get() != nullptr) {
                // (the attempts come before the table of the map)
                coreMap.Give(true);
                grown = ResizeBatchCapacity(candidateCount, diagnostic);
            }
#endif
            if (!grown && !batchBuffersLost) grown = ResizeBatchCapacity(candidateCount, diagnostic, true);
            if (!grown) return false;
        } else if (diagnostic != nullptr) {
            diagnostic->clear();
        }
        askedBatchSize = std::max(askedBatchSize, candidateCount);
        return true;
    }

    // Device memory for so many attempts, about.
    std::uint64_t BatchBytes(std::uint32_t candidateCount) const {
        std::uint64_t bytes = std::uint64_t{candidateCount} * bytesPerSlot + std::uint64_t{GenerationWorkers(candidateCount)} * bytesPerMade + std::uint64_t{ScratchLanes(candidateCount)} * LaneBytes(collisionShapeCount);
#if FOREVERVALIDATOR_SEARCH_CORE
        if (usesCore) bytes += CoreLanes(candidateCount) * (CoreRecordWords() + 4u) * sizeof(std::uint32_t) + CoreWarps(candidateCount) * sizeof(nearlist::Back);
#endif
        return bytes;
    }

    // The most attempts, up to as many, that the session has or gets memory
    // for without taking more than half of what the card has free: another
    // session, or another program, finds as much as this one took.
    std::uint32_t ReserveAhead(std::uint32_t candidateCount, std::uint32_t wanted) {
        if (wanted <= configuration.maximumBatchSize) return wanted;
        std::size_t available = 0u, total = 0u;
        if (cudaMemGetInfo(&available, &total) != cudaSuccess) return candidateCount;
        const std::uint64_t held = BatchBytes(configuration.maximumBatchSize), unused = CardFreeMemory(available), room = (unused + held) / 2u;
        // (and it stays free what an allocation has to leave, and beside it the kernel's own stacks: a caller that looks at the free memory
        // before each batch must not take the batch for too large)
        const std::uint64_t lanes = std::min<std::uint64_t>(candidateCount, std::uint64_t{simulationKernelMetrics.activeBlocksPerMultiprocessor} * SimulationBlockSize * multiprocessorCount);
        const std::uint64_t kept = GpuMemoryKeptFree(total, unused + GpuSearchMemoryHeld()) + lanes * simulationKernelMetrics.localBytesPerThread / 20u * 23u + (std::uint64_t{64} << 20);
        const auto fits = [&](std::uint32_t attempts) {
            const std::uint64_t bytes = BatchBytes(attempts), more = bytes > held ? (bytes - held) / 20u * 23u : 0u;
            return bytes <= room && more + kept <= unused;
        };
        while (wanted > configuration.maximumBatchSize && !fits(wanted)) wanted = wanted / 2u / candidateCount * candidateCount;
        if (wanted < candidateCount) return candidateCount;
        if (wanted <= configuration.maximumBatchSize || ResizeBatchCapacity(wanted, nullptr)) return wanted;
        ahead.mostSlots = configuration.maximumBatchSize;
        return configuration.maximumBatchSize / candidateCount * candidateCount;
    }

    // inPlace: where the new buffers do not fit beside the old ones, those go first (nothing in them outlasts a batch), and come again when the
    // new ones do not fit then either.
    bool ResizeBatchCapacity(
            std::uint32_t candidateCount,
            std::string *diagnostic,
            bool inPlace = false) {
        ahead.Drop();
        const std::uint64_t eventSlots64 =
                static_cast<std::uint64_t>(candidateCount) *
                configuration.maximumEventCount;
        const std::uint64_t compactValueSlots64 =
                static_cast<std::uint64_t>(candidateCount) *
                compactInputCount;
        const std::uint64_t winnerSlots64 =
                1u + static_cast<std::uint64_t>(candidateCount);
        const std::uint32_t lanesWanted = ScratchLanes(candidateCount);
        // (as many as before: their memory stays)
        const bool newLanes = lanesWanted != scratchLanes;
        const std::uint32_t lanes = newLanes ? lanesWanted : 0u;
        const std::uint64_t collisionSlots64 =
                static_cast<std::uint64_t>(lanes) *
                cuda::collision::CollisionCapacity;
        const std::uint64_t shapeCollisionSlots64 =
                static_cast<std::uint64_t>(lanes) *
                cuda::collision::ShapeCollisionCapacity;
        const std::uint64_t collisionTileStride64 =
                (static_cast<std::uint64_t>(lanes) +
                 cuda::collision::CudaCollisionSearchTileWidth - 1u) /
                cuda::collision::CudaCollisionSearchTileWidth;
        const std::uint64_t collisionTileSlots64 =
                collisionTileStride64 *
                cuda::collision::CollisionCapacity;
        const std::uint64_t shapeCollisionTileSlots64 =
                collisionTileStride64 *
                cuda::collision::ShapeCollisionCapacity;
        const std::uint64_t shapeQuerySlots64 =
                static_cast<std::uint64_t>(lanes) *
                collisionShapeCount;
        const std::uint64_t surfaceHitSlots64 =
                static_cast<std::uint64_t>(lanes) *
                cuda::collision::SurfaceHitCapacity;
        const std::uint64_t meshRangeSlots64 =
                surfaceHitSlots64;
        const std::uint64_t meshCellSlots64 =
                static_cast<std::uint64_t>(lanes) *
                cuda::collision::NearCellStorageWords;
        if (eventSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            compactValueSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            winnerSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            collisionSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            shapeCollisionSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            collisionTileSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            shapeCollisionTileSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            shapeQuerySlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            surfaceHitSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            meshRangeSlots64 >
                    std::numeric_limits<std::size_t>::max() ||
            meshCellSlots64 >
                    std::numeric_limits<std::size_t>::max()) {
            if (diagnostic != nullptr) {
                *diagnostic =
                        "CUDA search calibration buffer dimensions overflow";
            }
            return false;
        }

        const std::size_t candidates = candidateCount;
        const std::size_t eventSlots =
                static_cast<std::size_t>(eventSlots64);
        const std::size_t scratchSlots = static_cast<std::size_t>(GenerationWorkers(candidateCount)) * configuration.maximumEventCount;
        const std::size_t compactValueSlots =
                static_cast<std::size_t>(compactValueSlots64);
        const std::size_t winnerSlots =
                static_cast<std::size_t>(winnerSlots64);
        const std::size_t collisionSlots =
                static_cast<std::size_t>(collisionSlots64);
        const std::size_t collisionTileSlots =
                static_cast<std::size_t>(collisionTileSlots64);
        const std::size_t shapeCollisionTileSlots =
                static_cast<std::size_t>(
                        shapeCollisionTileSlots64);
        const std::size_t shapeQuerySlots =
                static_cast<std::size_t>(shapeQuerySlots64);
        const std::size_t surfaceHitSlots =
                static_cast<std::size_t>(surfaceHitSlots64);
        const std::size_t meshRangeSlots =
                static_cast<std::size_t>(meshRangeSlots64);
        const std::size_t meshCellSlots =
                static_cast<std::size_t>(meshCellSlots64);
        DeviceAllocation<DeviceSample> nextCandidateBestSamples;
        DeviceAllocation<cuda::finish::Refinement>
                nextFinishRefinements;
        DeviceAllocation<CudaCandidatePhysicsState>
                nextFinishCheckpointStates;
        DeviceAllocation<std::uint32_t> nextFinishCheckpointTicks;
        DeviceAllocation<std::uint32_t> nextRandomStateWords;
        DeviceAllocation<CudaSearchInputEvent> nextCandidateEvents;
        DeviceAllocation<std::int32_t> nextCandidateInputValues;
        DeviceAllocation<CudaSearchInputEvent> nextTemporaryEvents;
        DeviceAllocation<CudaSearchInputEvent> nextPassBaselineEvents;
        DeviceAllocation<std::uint32_t> nextEligibleIndices;
        DeviceAllocation<std::uint32_t> nextSparseReferences;
        DeviceAllocation<std::uint32_t> nextSparseSnapshotReferences;
        DeviceAllocation<CudaSearchInputEvent> nextSparseEdits;
        DeviceAllocation<CudaSearchInputEvent> nextSparseScratchEdits;
        DeviceAllocation<std::byte> nextEditBacking;
        const std::size_t nextEditStorageBytes =
                compactEditPipeline
                ? EditStorageSize(
                          candidateCount, editCapacity,
                          eraseCapacity, packedEditStorage)
                : 0u;
        DeviceAllocation<std::uint32_t> nextEventCounts;
        DeviceAllocation<std::uint32_t> nextMutationCounts;
        DeviceAllocation<DeviceCandidateStatus> nextStatuses;
        DeviceAllocation<bool> nextActiveCandidates;
        DeviceAllocation<std::uint32_t> nextStartTicks, nextAlikeWords;
        DeviceAllocation<bool> nextDrivingCandidates;
        DeviceAllocation<std::uint32_t> nextLaneOrder;
        DeviceAllocation<std::uint32_t> nextStartKeys;
        DeviceAllocation<ChunkBest> nextChunkBests;
        DeviceAllocation<cuda::collision::CudaCollisionSearchTile>
                nextCollisionScratch;
        DeviceAllocation<cuda::collision::CudaCollisionSearchTile>
                nextShapeCollisionScratch;
        DeviceAllocation<GmIso4> nextShapeWorldScratch;
        DeviceAllocation<GmBoxAligned> nextMovingBoundsScratch;
        DeviceAllocation<cuda::collision::CudaCollisionSurfaceHit>
                nextSurfaceHitScratch;
        DeviceAllocation<cuda::collision::CudaCollisionMeshRange>
                nextMeshRangeScratch;
        DeviceAllocation<std::uint32_t> nextMeshCellScratch;
        DeviceAllocation<std::uint16_t> nextResponseOrderScratch;
        DeviceAllocation<std::uint32_t> nextSimulationResume;
        DeviceAllocation<std::uint32_t> nextPoolLanes, nextAheadFacts;
#if FOREVERVALIDATOR_SEARCH_CORE
        DeviceAllocation<std::uint32_t> nextCoreCold, nextCoreRecords, nextCarOrder;
        DeviceAllocation<nearlist::Back> nextCoreNear;
#endif
        DeviceAllocation<std::uint32_t> nextScriptWords;
        DeviceAllocation<std::uint64_t> nextTemporalHistories;
        const auto refused = [&]() -> bool {
            return !nextCandidateBestSamples.Allocate(winnerSlots) ||
            !nextFinishRefinements.Allocate(
                    configuration.evaluator.kind ==
                                    CudaSearchEvaluatorKind::FinishTime
                            ? candidates
                            : 0u) ||
            !nextFinishCheckpointStates.Allocate(
                    configuration.evaluator.kind ==
                                    CudaSearchEvaluatorKind::FinishTime
                            ? candidates
                            : 0u) ||
            !nextFinishCheckpointTicks.Allocate(
                    configuration.evaluator.kind ==
                                    CudaSearchEvaluatorKind::FinishTime
                            ? candidates
                            : 0u) ||
            !nextRandomStateWords.Allocate(static_cast<std::size_t>(GenerationWorkers(static_cast<std::uint32_t>(candidates))) * 624u) ||
            !nextCandidateEvents.Allocate(
                    materializesCandidateEvents ? eventSlots : 0u) ||
            !nextCandidateInputValues.Allocate(
                    compactRandomSteeringPipeline
                            ? compactValueSlots
                            : 0u) ||
            !nextTemporaryEvents.Allocate(
                    needsTemporaryEvents ? eventSlots : 0u) ||
            !nextPassBaselineEvents.Allocate(
                    needsPassBaselineEvents ? eventSlots : 0u) ||
            !nextEligibleIndices.Allocate(
                    !needsEligibleIndices ? 0u : sparseMutationPipeline ? scratchSlots : eventSlots) ||
            !nextSparseReferences.Allocate(
                    sparseMutationPipeline ? sparse_events::ReferenceWords(eventSlots, narrowReferences) : 0u) ||
            !nextSparseSnapshotReferences.Allocate(
                    sparseMutationPipeline ? sparse_events::ReferenceWords(scratchSlots, narrowReferences) : 0u) ||
            !nextSparseEdits.Allocate(
                    sparseMutationPipeline ? candidates * sparseEditCapacity : 0u) ||
            !nextSparseScratchEdits.Allocate(
                    sparseMutationPipeline ? static_cast<std::size_t>(GenerationWorkers(candidateCount)) * sparseEditCapacity : 0u) ||
            !nextEditBacking.Allocate(
                    editStorageAliasesTemporary
                            ? 0u : nextEditStorageBytes) ||
            !nextEventCounts.Allocate(candidates) ||
            !nextMutationCounts.Allocate(candidates) ||
            !nextStatuses.Allocate(candidates) ||
            !nextActiveCandidates.Allocate(candidates) ||
            !nextStartTicks.Allocate(candidates) ||
            !nextAlikeWords.Allocate(AlikeWords(candidates)) ||
            !nextDrivingCandidates.Allocate(candidates) ||
            !nextLaneOrder.Allocate(candidates) ||
            !nextStartKeys.Allocate(candidates) ||
            !nextCollisionScratch.Allocate(collisionTileSlots) ||
            !nextShapeCollisionScratch.Allocate(
                    shapeCollisionTileSlots) ||
            !nextShapeWorldScratch.Allocate(shapeQuerySlots) ||
            !nextMovingBoundsScratch.Allocate(shapeQuerySlots) ||
            !nextSurfaceHitScratch.Allocate(surfaceHitSlots) ||
            !nextMeshRangeScratch.Allocate(meshRangeSlots) ||
            !nextMeshCellScratch.Allocate(meshCellSlots) ||
            !nextResponseOrderScratch.Allocate(collisionSlots) ||
#if FOREVERVALIDATOR_SEARCH_CORE
            (usesCore && !AllocateCoreCars(candidates, nextCoreCold, nextCoreRecords, nextCarOrder, nextCoreNear)) ||
#endif
            !nextAheadFacts.Allocate(candidateCount > askedBatchSize ? candidates : 0u) ||
            !nextScriptWords.Allocate(ScriptWords(candidates)) ||
            !nextPoolLanes.Allocate(4u * static_cast<std::size_t>(lanes)) ||
            !nextSimulationResume.Allocate(
                    newLanes ? SimulationResumeSlots(lanesWanted) : 0u) ||
            !nextTemporalHistories.Allocate(candidates * TemporalStride()) ||
            !nextChunkBests.Allocate((candidates - 1u) / ChunkSize + 1u);
        };
        bool isShort = refused();
        if (isShort && inPlace) {
            const auto drop = [&] {
                nextCandidateBestSamples.Reset(); nextFinishRefinements.Reset(); nextFinishCheckpointStates.Reset(); nextFinishCheckpointTicks.Reset();
                nextRandomStateWords.Reset(); nextCandidateEvents.Reset(); nextCandidateInputValues.Reset(); nextTemporaryEvents.Reset();
                nextPassBaselineEvents.Reset(); nextEligibleIndices.Reset(); nextSparseReferences.Reset(); nextSparseSnapshotReferences.Reset();
                nextSparseEdits.Reset(); nextSparseScratchEdits.Reset(); nextEditBacking.Reset(); nextEventCounts.Reset(); nextMutationCounts.Reset();
                nextStatuses.Reset(); nextActiveCandidates.Reset(); nextStartTicks.Reset(); nextAlikeWords.Reset(); nextDrivingCandidates.Reset();
                nextLaneOrder.Reset(); nextStartKeys.Reset(); nextChunkBests.Reset(); nextCollisionScratch.Reset(); nextShapeCollisionScratch.Reset();
                nextShapeWorldScratch.Reset(); nextMovingBoundsScratch.Reset(); nextSurfaceHitScratch.Reset(); nextMeshRangeScratch.Reset();
                nextMeshCellScratch.Reset(); nextResponseOrderScratch.Reset(); nextSimulationResume.Reset(); nextPoolLanes.Reset();
                nextAheadFacts.Reset(); nextScriptWords.Reset(); nextTemporalHistories.Reset();
#if FOREVERVALIDATOR_SEARCH_CORE
                nextCoreCold.Reset(); nextCoreRecords.Reset(); nextCarOrder.Reset(); nextCoreNear.Reset();
#endif
            };
            drop();
            static_cast<void>(cudaGetLastError());
            [[maybe_unused]] std::size_t before = 0u, total = 0u, gone = residentBytes;
            static_cast<void>(cudaMemGetInfo(&before, &total));
            candidateBestSamples.Reset(); finishRefinements.Reset(); finishCheckpointStates.Reset(); finishCheckpointTicks.Reset();
            randomStateWords.Reset(); candidateEvents.Reset(); candidateInputValues.Reset(); temporaryEvents.Reset(); passBaselineEvents.Reset();
            eligibleIndices.Reset(); sparseReferences.Reset(); sparseSnapshotReferences.Reset(); sparseEdits.Reset(); sparseScratchEdits.Reset();
            editBacking.Reset(); eventCounts.Reset(); mutationCounts.Reset(); statuses.Reset(); activeCandidates.Reset(); startTicks.Reset();
            alikeWords.Reset(); drivingCandidates.Reset(); laneOrder.Reset(); startKeys.Reset(); chunkBests.Reset(); collisionScratch.Reset();
            shapeCollisionScratch.Reset(); shapeWorldScratch.Reset(); movingBoundsScratch.Reset(); surfaceHitScratch.Reset();
            meshRangeScratch.Reset(); meshCellScratch.Reset(); responseOrderScratch.Reset(); simulationResume.Reset(); poolLanes.Reset();
            aheadFacts.Reset(); scriptWords.Reset(); temporalHistories.Reset();
#if FOREVERVALIDATOR_SEARCH_CORE
            coreCold.Reset(); coreRecords.Reset(); carOrder.Reset(); coreNear.Reset();
#endif
            scratchLanes = 0u;
            batchBuffersLost = true;
            UpdateResidentBytes();
#if defined(__HIP_PLATFORM_AMD__)
            // (what was freed is in the card's count a moment later)
            gone -= std::min<std::size_t>(gone, residentBytes);
            const auto from = std::chrono::steady_clock::now();
            for (std::size_t now = 0u; cudaMemGetInfo(&now, &total) == cudaSuccess && CardFreeMemory(now) < before + gone / 10u * 9u && std::chrono::steady_clock::now() - from < std::chrono::milliseconds(250);) std::this_thread::sleep_for(std::chrono::milliseconds(2));
#endif
            if (ResizeBatchCapacity(candidateCount, diagnostic)) return true;
            static_cast<void>(ResizeBatchCapacity(configuration.maximumBatchSize, nullptr));   // (else at the next batch: Mend)
            return false;
        }
        if (isShort) {
            static_cast<void>(cudaGetLastError());
            if (diagnostic != nullptr) {
                *diagnostic =
                        "CUDA could not reserve a larger batch within memory headroom or allocator limits (" +
                        lastAllocationRefusal + "); reduce parallel samples or use Optimized CPU";
            }
            return false;
        }

        candidateBestSamples = std::move(nextCandidateBestSamples);
        finishRefinements = std::move(nextFinishRefinements);
        finishCheckpointStates =
                std::move(nextFinishCheckpointStates);
        finishCheckpointTicks =
                std::move(nextFinishCheckpointTicks);
        randomStateWords = std::move(nextRandomStateWords);
        candidateEvents = std::move(nextCandidateEvents);
        candidateInputValues =
                std::move(nextCandidateInputValues);
        temporaryEvents = std::move(nextTemporaryEvents);
        passBaselineEvents = std::move(nextPassBaselineEvents);
        eligibleIndices = std::move(nextEligibleIndices);
        sparseReferences = std::move(nextSparseReferences);
        sparseSnapshotReferences =
                std::move(nextSparseSnapshotReferences);
        sparseEdits = std::move(nextSparseEdits);
        sparseScratchEdits = std::move(nextSparseScratchEdits);
        editBacking = std::move(nextEditBacking);
        editStorageBytes = nextEditStorageBytes;
        eventCounts = std::move(nextEventCounts);
        mutationCounts = std::move(nextMutationCounts);
        statuses = std::move(nextStatuses);
        activeCandidates = std::move(nextActiveCandidates);
        startTicks = std::move(nextStartTicks);
        alikeWords = std::move(nextAlikeWords);
        drivingCandidates = std::move(nextDrivingCandidates);
        laneOrder = std::move(nextLaneOrder);
        startKeys = std::move(nextStartKeys);
        chunkBests = std::move(nextChunkBests);
        if (newLanes) {
            collisionScratch = std::move(nextCollisionScratch);
            shapeCollisionScratch =
                    std::move(nextShapeCollisionScratch);
            shapeWorldScratch = std::move(nextShapeWorldScratch);
            movingBoundsScratch =
                    std::move(nextMovingBoundsScratch);
            surfaceHitScratch = std::move(nextSurfaceHitScratch);
            meshRangeScratch = std::move(nextMeshRangeScratch);
            meshCellScratch = std::move(nextMeshCellScratch);
            responseOrderScratch =
                    std::move(nextResponseOrderScratch);
            simulationResume = std::move(nextSimulationResume);
            poolLanes = std::move(nextPoolLanes);
        }
#if FOREVERVALIDATOR_SEARCH_CORE
        coreCold = std::move(nextCoreCold);
        coreRecords = std::move(nextCoreRecords);
        carOrder = std::move(nextCarOrder);
        if (nextCoreNear.Count() != 0u) coreNear = std::move(nextCoreNear);
#endif
        aheadFacts = std::move(nextAheadFacts);
        scriptWords = std::move(nextScriptWords);
        temporalHistories = std::move(nextTemporalHistories);
        configuration.maximumBatchSize = candidateCount;
        scratchLanes = lanesWanted;
        batchBuffersLost = false;
        UpdateResidentBytes();
        if (diagnostic != nullptr) {
            diagnostic->clear();
        }
        return true;
    }

    // Fills the around-walls corners the last batch marked missed, on the
    // host copy and the device's; how many (0: the batch needed none).
    std::uint64_t FillMissedAroundWallsCorners(std::string *diagnostic) {
        namespace around_walls = forevervalidator::experimental::around_walls;
        std::vector<unsigned char> &host = configuration.aroundWallsTables;
        std::uint64_t total = 0u;
        for (std::uint32_t trigger = 0u;
             trigger < configuration.evaluator.distanceTriggerCount; ++trigger) {
            if (configuration.triggerTables.triggerMotions[trigger] != 0u) continue;   // (has no table)
            const std::uint64_t offset = configuration.triggerTables.aroundWallsOffsets[trigger];
            around_walls::Header header;
            std::memcpy(&header, host.data() + offset, sizeof header);
            unsigned char *device = aroundWallsTables.Get() + offset;
            std::uint32_t any = 0u;
            cudaError_t error = cudaMemcpy(&any, device + header.missed, sizeof any,
                                           cudaMemcpyDeviceToHost);
            if (error == cudaSuccess && any == 0u) continue;
            const std::uint64_t missedBytes = around_walls::MissedBytes(header.cornerCount);
            std::vector<std::uint32_t> words(missedBytes / 4u);
            if (error == cudaSuccess) {
                error = cudaMemcpy(words.data(), device + header.missed, missedBytes,
                                   cudaMemcpyDeviceToHost);
            }
            if (error == cudaSuccess) error = cudaMemset(device + header.missed, 0, missedBytes);
            if (error != cudaSuccess) {
                *diagnostic = CudaFailure("reading CUDA around-walls missed corners", error);
                return 0u;
            }
            const auto *corners = reinterpret_cast<const around_walls::Corner *>(
                    host.data() + offset + header.corners);
            std::vector<std::uint64_t> missed;
            for (std::size_t word = 1u; word < words.size(); ++word) {
                for (std::uint32_t bit = 0u; words[word] != 0u && bit < 32u; ++bit) {
                    const std::uint64_t corner = (word - 1u) * 32u + bit;
                    if ((words[word] >> bit & 1u) != 0u &&
                        corners[corner].direct == around_walls::kCornerUnfilled) {
                        missed.push_back(corner);
                    }
                }
            }
            if (missed.empty()) continue;
            missed = around_walls::MissedAndNear(host.data() + offset, std::move(missed));
            std::atomic<std::size_t> next{0u};
            const auto fill = [&] {
                for (std::size_t i; (i = next.fetch_add(1u)) < missed.size();) {
                    around_walls::FillCorner(host.data() + offset, missed[i]);
                }
            };
            const std::size_t helpers = std::min<std::size_t>(
                    std::max(1u, std::thread::hardware_concurrency()) - 1u, missed.size() / 8u);
            RunOnThreads(helpers + 1u, [&](std::size_t) { fill(); });
            error = cudaMemcpy(device + header.corners, host.data() + offset + header.corners,
                               header.cornerCount * sizeof(around_walls::Corner),
                               cudaMemcpyHostToDevice);
            if (error != cudaSuccess) {
                *diagnostic = CudaFailure("uploading CUDA around-walls corners", error);
                return 0u;
            }
            if (configuration.aroundWallsFilled) {
                configuration.aroundWallsFilled(trigger, host.data() + offset);
            }
            total += missed.size();
        }
        return total;
    }

    // Copies the global best (sample, state, inputs, counts) to or from
    // the backup.
    cudaError_t CopyGlobalBest(bool restore) {
        if (restore) knownBest.reset();
        const std::pair<std::byte *, std::size_t> parts[] = {
                {reinterpret_cast<std::byte *>(globalBestSample.Get()), globalBestSample.Bytes()},
                {reinterpret_cast<std::byte *>(globalBestState.Get()), globalBestState.Bytes()},
                {reinterpret_cast<std::byte *>(globalBestInputs.Get()), globalBestInputs.Bytes()},
                {reinterpret_cast<std::byte *>(globalBestEventCount.Get()),
                 globalBestEventCount.Bytes()},
                {reinterpret_cast<std::byte *>(globalBestMutationCount.Get()),
                 globalBestMutationCount.Bytes()},
                {reinterpret_cast<std::byte *>(globalBestRows.Get()), globalBestRows.Bytes()}};
        std::size_t total = 0u;
        for (const auto &part : parts) total += part.second;
        if (globalBestBackup.Bytes() != total && !globalBestBackup.Allocate(total)) {
            return cudaErrorMemoryAllocation;
        }
        std::size_t offset = 0u;
        for (const auto &part : parts) {
            if (part.second == 0u) continue;
            std::byte *backup = globalBestBackup.Get() + offset;
            const cudaError_t error = cudaMemcpy(restore ? part.first : backup,
                                                 restore ? backup : part.first, part.second,
                                                 cudaMemcpyDeviceToDevice);
            if (error != cudaSuccess) return error;
            offset += part.second;
        }
        return cudaSuccess;
    }

    // How many candidates are made at a time.
    std::uint32_t GenerationWorkers(std::uint32_t candidates) const {
        return sparse_events::ScratchStride(candidates, madeAtOnce);
    }
    // Fewer at once where what they are made with (4 lists of the events at the most, and the random numbers) would take more than a
    // sixteenth of the memory that may be taken: a whole race's took 250 MB.
    void ShareMaking(std::uint64_t events) {
        madeAtOnce = sparse_events::MadeAtOnce;
        const std::uint64_t each = events * (narrowReferences ? 6u : 8u) + 624u * sizeof(std::uint32_t);
        for (const std::size_t room = MemoryRoom(); madeAtOnce > 2048u && madeAtOnce * each > room / 16u;) madeAtOnce /= 2u;
        static const char *const said = std::getenv("FOREVERVALIDATOR_SEARCH_MAKES");
        if (said != nullptr) madeAtOnce = 1u << std::min<unsigned long>(std::strtoul(said, nullptr, 10), 14u);   // (to measure)
    }

    // How many candidates a launch goes through that makes their inputs, reads
    // them, puts them in order: none is to hold the card for long. What a batch took is
    // measured, and the next one's launches are as large as that allows.
    // (FinishPieces: those that refine finishes, ForFinishes.)
    enum Pieces : std::uint32_t { InputPieces = 1u, FinishPieces = 2u };
    std::uint32_t piecesHalved = 0u;   // so often
    // (each pass, in each segment that changes, costs its own time: ten took 90 ms on an RTX 5060 for 16,384. Fewer candidates at once hardly
    // shorten it below what one takes, so the passes are shared out among launches first.)
    std::uint32_t InputSteps(bool baseline) const {
        if (!sparseMutationPipeline || baseline) return 1u;
        return static_cast<std::uint32_t>(std::max<std::size_t>(
                configuration.modifiers.size() * (configuration.mutationSegments.empty() ? 1u : configuration.changedSegmentCount), 1u));
    }
    std::uint32_t stepsAtOnce = [] {
        const char *const said = std::getenv("FOREVERVALIDATOR_SEARCH_PASSES_AT_ONCE");   // (to measure)
        return said != nullptr ? std::max(static_cast<std::uint32_t>(std::strtoul(said, nullptr, 10)), 1u) : 2u;
    }();
    const bool listsTogether = [] {
        const char *const said = std::getenv("FOREVERVALIDATOR_SEARCH_LISTS_TOGETHER");   // (to measure)
        return said == nullptr || *said != '0';
    }();
    std::uint32_t InputsAtOnce() const {
        constexpr std::uint32_t Least = 1024u;
        static_assert(Least % GenerationBlockSize == 0u);
        std::uint32_t count = std::max<std::uint32_t>(madeAtOnce, GenerationBlockSize);   // (whole blocks)
        const std::uint64_t passes = sparseMutationPipeline
                ? std::min(InputSteps(false), stepsAtOnce)
                : std::max<std::size_t>({configuration.modifiers.size(), configuration.changedSegmentCount, 3u});
        const std::uint64_t fits = std::uint64_t{1500u} * multiprocessorCount / passes;
        while (count > 2048u && count > fits) count /= 2u;
        return std::max(std::min(count, Least), count >> std::min(piecesHalved, 31u));
    }
    // After a batch, when the card has done it.
    void MeasurePieces() {
        if (!Sliced()) return;
        const double longest = inputLaunches.LongestMilliseconds(InputPieces);
        if (longest > 1.2 * configuration.launchMilliseconds) {
            if (stepsAtOnce > 1u && InputSteps(false) > 1u) --stepsAtOnce;
            else if (InputsAtOnce() > 1024u) ++piecesHalved;
        } else if (longest > 0.0 && longest < 0.4 * configuration.launchMilliseconds) {
            if (piecesHalved != 0u) --piecesHalved;
            else if (stepsAtOnce < InputSteps(false)) ++stepsAtOnce;
        }
    }
    template <typename Launch>
    void ForInputs(std::uint32_t candidateCount, const Launch &launch) {
        const std::uint32_t atOnce = InputsAtOnce();
        for (std::uint32_t first = 0u; first < candidateCount; first += std::min(atOnce, candidateCount - first)) {
            launch(first, (std::min(atOnce, candidateCount - first) - 1u) / GenerationBlockSize + 1u);
            inputLaunches.Mark(InputPieces);
        }
    }

    // The launches that refine the finishes that the core has not measured. Each ends when its time is over (24 tries for a tick take one car
    // 50 ms on a very large map), and the next one goes on with what it has left. How many a launch can take at a time is known only by trying:
    // the first are few, and each goes by the time of the one before it.
    template <typename Launch>
    void ForFinishes(std::uint32_t candidateCount, std::uint32_t blocks, const Launch &launch) {
        SliceLimits limits;
        if (Sliced()) {
            limits = Limits(blocks);
            if (limits.time != 0u) limits.time = std::max<std::uint64_t>(limits.time * 6u / 10u, 1u);
        }
        std::uint32_t atOnce = Sliced() ? 512u : candidateCount;   // (2,048 took up to 100 ms on a RX 9070 XT)
        for (std::uint32_t first = 0u; first < candidateCount;) {
            const std::uint32_t end = first + std::min(atOnce, candidateCount - first);
            double milliseconds = -1.0;
            bool several = false;
            for (std::uint32_t left = 1u, round = 0u; left != 0u; ++round) {
                cudaMemsetAsync(finishesLeft.Get(), 0, finishesLeft.Bytes());
                launch(first, end, limits, round != 0u);
                inputLaunches.Mark(FinishPieces);
                if (!Sliced()) break;
                if (round == 0u) milliseconds = inputLaunches.WaitForLast();
                else several = true;
                left = 0u;
                if (cudaMemcpy(&left, finishesLeft.Get(), sizeof(left), cudaMemcpyDeviceToHost) != cudaSuccess) return;   // (what comes next says so)
            }
            first = end;
            if (first == candidateCount) break;
            if (milliseconds < 0.0) continue;   // (not known: as many again)
            const double share = milliseconds / configuration.launchMilliseconds;
            const double fits = several ? (share < 0.9 ? 4.0 : share < 1.2 ? 1.0 : 0.5) : 0.7 / std::max(share, 1.0e-3);
            atOnce = static_cast<std::uint32_t>(std::clamp(atOnce * std::min(fits, 8.0), 256.0, double{1u << 20u}));
        }
    }

    // The launches that make a batch's candidates.
    void GenerateCandidates(std::uint64_t firstCandidateId,
                            std::uint32_t candidateCount,
                            bool baseline) {
        const std::uint32_t workers = std::min(GenerationWorkers(candidateCount), InputsAtOnce());
        inputLaunches.Begin();
        const std::uint32_t steps = InputSteps(baseline);
        const std::uint32_t together = Sliced() ? stepsAtOnce : steps;
        ForInputs(candidateCount, [&](std::uint32_t first, std::uint32_t) {
        for (std::uint32_t step = 0u; step < steps; step += together) {
        if (step != 0u) inputLaunches.Mark(InputPieces);
        GenerateSearchCandidatesKernel
                <<<(workers - 1u) / GenerationBlockSize + 1u, GenerationBlockSize>>>(
                GenerationWorkers(candidateCount), first, first + std::min(InputsAtOnce(), candidateCount - first),
                step, step + together,
                baselineInputs.Get(),
                static_cast<std::uint32_t>(
                        configuration.baselineInputs.size()),
                static_cast<std::uint32_t>(
                        immutableInputTail.size()),
                modifiers.Get(),
                static_cast<std::uint32_t>(
                        configuration.modifiers.size()),
                mutationSegments.Get(),
                static_cast<std::uint32_t>(configuration.mutationSegments.size()),
                configuration.changedSegmentCount,
                smoothWeights.Get(),
                mutableBoundaryControls.Get(),
                configuration.tickDurationMs,
                firstCandidateId,
                candidateCount,
                baseline,
                configuration.useLegacyMutationPipelineForTesting,
                baselineInputsCanonical,
                compactRandomSteeringPipeline,
                compactEditPipeline,
                sparseMutationPipeline,
                directDeletionPipeline,
                directExistingEventPipeline,
                static_cast<std::uint32_t>(
                        configuration.maximumEventCount),
                compactInputIndices.Get(),
                compactInputCount,
                candidateInputValues.Get(),
                candidateBestSamples.Get(),
                randomStateWords.Get(),
                candidateEvents.Get(),
                temporaryEvents.Get(),
                passBaselineEvents.Get(),
                eligibleIndices.Get(),
                sharedEligibleIndices.Get(),
                sharedEligibleCount,
                CandidateEdits(candidateCount),
                SparseCandidateEvents(candidateCount),
                eventCounts.Get(),
                mutationCounts.Get(),
                statuses.Get(),
                activeCandidates.Get(),
                startTicks.Get(),
                cancellation.Get());
        }
        });
        if (compactEditPipeline && materializesCandidateEvents) {
            ForInputs(candidateCount, [&](std::uint32_t first, std::uint32_t blocks) {
            EncodeSearchCandidateEditsKernel
                    <<<blocks, GenerationBlockSize>>>(
                    baselineInputs.Get(),
                    static_cast<std::uint32_t>(
                            configuration.baselineInputs.size()),
                    candidateEvents.Get(),
                    static_cast<std::uint32_t>(
                            configuration.maximumEventCount),
                    eventCounts.Get(),
                    eligibleIndices.Get(),
                    CandidateEdits(candidateCount),
                    statuses.Get(),
                    activeCandidates.Get(),
                    candidateCount,
                    first);
            });
        }
    }

    struct SimulationLaunch {
        std::uint64_t firstCandidateId;
        std::uint32_t candidateCount;
        bool baseline;
        double currentTimeSeconds;
        // (of the launch: with a pool, no more than the GPU runs at once)
        std::uint32_t blocks;
        std::uint32_t *resumeWords;
        CandidatePool pool;
        BaselineSnapshots snapshots;
    };

    // Before a batch's slice of that number: its groups of candidates, and
    // where it reads the records of the one before and writes its own.
    void GroupLanes(SimulationLaunch &launch, std::uint32_t slice) {
        const std::size_t lanes = scratchLanes;
        std::uint32_t *order = poolLanes.Get() + 2u * lanes;
        std::uint32_t *keys = poolLanes.Get() + 3u * lanes;
        const std::size_t before = slice & 1u;
        const std::size_t after = 1u - before;
        cudaMemsetAsync(order, 0xff, lanes * sizeof(std::uint32_t));
        if (slice != 0u) {
            GroupLanesKernel
                    <<<(scratchLanes - 1u) / GenerationBlockSize + 1u,
                       GenerationBlockSize>>>(keys, scratchLanes, order);
        }
        cudaMemsetAsync(keys, 0xff, lanes * sizeof(std::uint32_t));
        const std::size_t recordWords =
                Sliced() ? lanes * SimulationRecordWords() : 0u;
        launch.resumeWords = simulationResume.Get() + before * recordWords;
        launch.pool.nextWords = simulationResume.Get() + after * recordWords;
        launch.pool.order = order;
        launch.pool.lanes = poolLanes.Get() + before * lanes;
        launch.pool.nextLanes = poolLanes.Get() + after * lanes;
        launch.pool.nextKeys = keys;
    }

    cudaError_t LaunchSimulation(const SimulationLaunch &launch,
                                 bool resumed,
                                 const SliceLimits &limits,
                                 std::uint32_t *running) {
        const std::uint32_t conditionInstructionCount =
                configuration.condition
                ? configuration.condition->plainInstructionCount
                : 0u;
        const double lastImprovementTimeSeconds =
                configuration.condition
                ? configuration.condition->lastImprovementTimeSeconds
                : 0.0;
        const double lastRestartTimeSeconds =
                configuration.condition
                ? configuration.condition->lastRestartTimeSeconds
                : 0.0;
        return LaunchRuntimeKernel(
            SelectedSimulationKernel(),
            launch.blocks,
            configuration.deviceScene,
            configuration.deviceStaticConfiguration,
            branchState.Get(),
            mutableBoundaryControls.Get(),
            baselineTicks.Get(),
            timelineTickCount,
            evaluator.Get(),
            condition.Get(),
            conditionInstructionCount,
            lastImprovementTimeSeconds,
            lastRestartTimeSeconds,
            launch.currentTimeSeconds,
            configuration.tickDurationMs,
            configuration.prestartDurationMs,
            configuration.branchTimeMs,
            mutableFromTimeMs,
            configuration.evaluationStartTimeMs,
            evaluationTickCount,
            launch.firstCandidateId,
            launch.candidateCount,
            launch.baseline,
            static_cast<std::uint32_t>(
                    configuration.maximumEventCount),
            candidateBestSamples.Get(),
            finishCheckpointStates.Get(),
            finishCheckpointTicks.Get(),
            baselineInputs.Get(),
            static_cast<std::uint32_t>(
                    configuration.baselineInputs.size()),
            candidateEvents.Get(),
            candidateInputValues.Get(),
            compactInputOffsets.Get(),
            compactInputCount,
            compactRandomSteeringPipeline,
            compactEditPipeline,
            sparseMutationPipeline,
            CandidateEdits(launch.candidateCount),
            SparseCandidateEvents(launch.candidateCount),
            eventCounts.Get(),
            statuses.Get(),
            launch.baseline ? activeCandidates.Get() : DrivingCandidates(),
            collisionScratch.Get(),
            shapeCollisionScratch.Get(),
            shapeWorldScratch.Get(),
            movingBoundsScratch.Get(),
            surfaceHitScratch.Get(),
            meshRangeScratch.Get(),
            meshCellScratch.Get(),
            responseOrderScratch.Get(),
            scratchLanes,
            collisionShapeCount,
            cancellation.Get(),
            resumed,
            limits,
            running,
            launch.resumeWords,
            launch.pool,
            TemporalView(),
            launch.snapshots,
            reinterpret_cast<const DistanceBounds *>(distanceBounds.Get()),
            ScriptLaunch());
    }

#if FOREVERVALIDATOR_SEARCH_CORE
    // One slice of the core search: the core kernel, then the present one for
    // what that left to it. left: the attempts that go on, as an earlier slice said (0: none did yet).
    cudaError_t LaunchCore(SimulationLaunch launch, bool resumed, const SliceLimits &limits, std::uint32_t *running, SlicedLaunch &slices) {
        const std::uint32_t left = slices.LastRunning();
        CoreArguments a{};
        a.scene = configuration.deviceScene;
        a.clipDrives = coreDrives.Get();
        a.clipBodies = coreBodies;
        a.kinds = coreKinds.Get();
        a.movers = coreMovers.Get();
        a.moverCount = moverBoxes;
        a.moverFirstMs = moverFirstMs; a.moverStepMs = moverStepMs; a.moverRows = moverRows;
        a.moverTicks = moverWay.Ticks(timelineTickCount);
        a.moverReach = moverReach;
        a.scripts = ScriptLaunch();
        a.nearScene = coreScene; a.nearScene.nodes = coreNodes.Get(); a.nearScene.order = coreOrder.Get(); a.nearScene.ground = coreGround.Get();
#if FOREVERVALIDATOR_CORE_MAP
        if (coreWay != nullptr && !resumed) coreWay->Begin();
        // (one launch in sixteen goes by the lists at the least: cars may wait for that, where the table has nothing and never will)
        coreLaunches = resumed ? coreLaunches + 1u : 0u;
        const bool wantsTable = coreMap.Get() != nullptr && (coreWay != nullptr ? coreWay->Next() : coreLaunches % 16u != 15u);
        if (wantsTable) {
            PrepareCoreMap(a.map);
            slices.KernelBegins();
            if (coreWay != nullptr && a.map.bricks == nullptr) coreWay->Without();
        }
#endif
        a.nearBack = coreNear.Get();
        a.branchState = branchState.Get();
        a.mutableBoundaryControls = mutableBoundaryControls.Get();
        a.baselineTicks = baselineTicks.Get();
        a.evaluator = evaluator.Get();
        a.distanceBounds = reinterpret_cast<const DistanceBounds *>(distanceBounds.Get());
        static const bool atOnce = std::getenv("FOREVERVALIDATOR_DISTANCES_AT_ONCE") != nullptr;   // (to compare)
        // (Not with race clips, where a later tick's car is another one, and not around walls.)
        a.distancesLater = !atOnce && configuration.evaluator.kind == CudaSearchEvaluatorKind::Distance && a.distanceBounds != nullptr &&
                configuration.aroundWallsTables.empty() && !Scripted() && !coreHasClips;
        a.stunts = SimulatesStunts();
        a.condition = condition.Get();
        if (configuration.condition) {
            a.conditionInstructionCount = configuration.condition->plainInstructionCount;
            a.lastImprovementTimeSeconds = configuration.condition->lastImprovementTimeSeconds;
            a.lastRestartTimeSeconds = configuration.condition->lastRestartTimeSeconds;
        }
        a.currentTimeSeconds = launch.currentTimeSeconds;
        a.temporalWords = temporalHistories.Get();
        a.temporalStride = TemporalStride();
        static const bool everySample = std::getenv("FOREVERVALIDATOR_TEST_NO_STOP") != nullptr;   // (tests that compare every attempt)
        a.betterOnly = !everySample;
        a.timelineTickCount = timelineTickCount;
        a.tickDurationMs = configuration.tickDurationMs;
        a.prestartDurationMs = configuration.prestartDurationMs;
        a.evaluationTickCount = evaluationTickCount;
        a.branchTimeMs = configuration.branchTimeMs;
        a.mutableFromTimeMs = mutableFromTimeMs;
        a.evaluationStartTimeMs = configuration.evaluationStartTimeMs;
        a.firstCandidateId = launch.firstCandidateId;
        // (for measurements: other lengths of a turn)
        static const std::pair<std::uint32_t, std::uint32_t> turn = [] {
            const char *const ticks = std::getenv("FOREVERVALIDATOR_CORE_TURN"), *const rounds = std::getenv("FOREVERVALIDATOR_CORE_ROUNDS");
            return std::pair<std::uint32_t, std::uint32_t>{
                    ticks != nullptr ? std::max(1, std::atoi(ticks)) : FOREVERVALIDATOR_CORE_TURN, rounds != nullptr ? std::max(0, std::atoi(rounds)) : FOREVERVALIDATOR_CORE_ROUNDS};
        }();
        static const std::uint32_t abreast = std::getenv("FOREVERVALIDATOR_CORE_ABREAST") != nullptr
                ? static_cast<std::uint32_t>(std::max(1, std::atoi(std::getenv("FOREVERVALIDATOR_CORE_ABREAST")))) : FOREVERVALIDATOR_CORE_ABREAST;
        a.turnTicks = turn.first;
        a.turnRounds = turn.second;
        static const std::uint32_t beginsAt = std::getenv("FOREVERVALIDATOR_CORE_BEGINS_AT") != nullptr ? static_cast<std::uint32_t>(std::max(1, std::atoi(std::getenv("FOREVERVALIDATOR_CORE_BEGINS_AT")))) : 32u;
        a.beginsAt = beginsAt;
        a.candidateCount = launch.candidateCount;
        a.eventCapacity = static_cast<std::uint32_t>(configuration.maximumEventCount);
        a.candidateBestSamples = candidateBestSamples.Get();
        a.finishCheckpointTicks = finishCheckpointTicks.Get();
        a.finishCheckpointStates = finishCheckpointStates.Get();
        a.finishRefinements = MeasuresFinishes() ? finishRefinements.Get() : nullptr;
        a.finishBests = finishBests.Get();
        a.baselineInputs = baselineInputs.Get();
        a.candidateEvents = candidateEvents.Get();
        a.candidateInputValues = candidateInputValues.Get();
        a.compactInputOffsets = compactInputOffsets.Get();
        a.baselineInputCount = static_cast<std::uint32_t>(configuration.baselineInputs.size());
        a.compactRandomSteeringPipeline = compactRandomSteeringPipeline;
        a.compactEditPipeline = compactEditPipeline;
        a.sparseMutationPipeline = sparseMutationPipeline;
        a.candidateEdits = CandidateEdits(launch.candidateCount);
        a.sparseCandidateEvents = SparseCandidateEvents(launch.candidateCount);
        a.eventCounts = eventCounts.Get();
        a.statuses = statuses.Get();
        a.activeCandidates = DrivingCandidates();
        a.cancellation = cancellation.Get();
        a.limits = limits;
        a.running = running;
        a.lanes = std::min(CoreLanes(launch.candidateCount), CoreLanes());
        // (of a warp, or of coreStep warps: the kernel spreads them over the blocks)
#if FOREVERVALIDATOR_CORE_MAP
        // (the launch after one that asked for many blocks goes by the lists: so many cars wait for them)
        const bool byTable = a.map.bricks != nullptr && !coreMap.Get()->ByLists() && (left == 0u || left > CoreMap::Least());
#else
        const bool byTable = false;
#endif
        const std::uint32_t blockWarps = byTable ? 1u : coreStep > 1u && (left == 0u ? launch.candidateCount : left) <= CoreAloneBelow() ? 1u : coreStep;
        const std::uint32_t blocks = byTable ? CoreTableBlocks(a.lanes / CoreBlockSize) : blockWarps == coreStep ? CoreBlocks(a.lanes / CoreBlockSize) : std::min(CoreBlocks(UINT32_MAX) * coreStep, a.lanes / CoreBlockSize);
        a.resumeWords = coreRecords.Get();
        a.recordWords = static_cast<std::uint32_t>(CoreRecordWords());
        a.who = coreRecords.Get() + a.lanes * (CoreRecordWords() + 1u);
        a.taken = coreCold.Get() + CoreLanes() + 3u;
        a.turns = a.taken + 1u;
        a.whys = a.turns + 1u;
        a.busy = carOrder.Get() + CoreLanes() + cuda::carorder::ScratchWords;
        a.snapshots = launch.snapshots;
        if (beginnings) {
            a.forks = beginnings->forks;
            a.firstForks = beginnings->firstForks;
            a.parents = beginnings->parents;
            a.freeLanes = beginnings->freeLanes;
            a.alone = beginnings->alone;
            a.drivers = beginnings->alike.drivers;
            a.driving = beginnings->alike.driving;
        }
        a.cold = coreCold.Get();
        std::uint32_t *const coldCounts = coreCold.Get() + CoreLanes() + 1u;
        cudaError_t error = cudaMemsetAsync(coldCounts, 0, 2u * sizeof(std::uint32_t));
        a.goesOn = a.whys + CoreWhys;
        std::uint32_t *const rounds = a.goesOn + 1u, *const warps = rounds + 1u;
        a.warps = warps;
        a.more = warps + 1u;
        if (!resumed) {
            if (error == cudaSuccess) error = cudaMemsetAsync(a.taken, 0, (7u + CoreWhys) * sizeof(std::uint32_t));
            if (error == cudaSuccess) error = cudaMemsetAsync(a.resumeWords, ResumeNotBegunByte, a.lanes * sizeof(std::uint32_t));
            if (error == cudaSuccess) error = cudaMemsetAsync(a.busy, 0, a.lanes / CoreBlockSize * sizeof(std::uint32_t));
            if (beginnings) {
                PlaceLanesKernel<<<(a.lanes - 1u) / GenerationBlockSize + 1u, GenerationBlockSize>>>(*beginnings, a.resumeWords, a.lanes, ResumeLater);
                if (error == cudaSuccess) error = cudaGetLastError();
            }
        }
        // Neighbours into one warp: they share their triangles, and their ticks have as many substeps.
        if (!resumed && error == cudaSuccess) error = cudaMemsetAsync(a.turns, 0x7f, sizeof(std::uint32_t));   // (a new order)
        if (limits.ticks == 0u) {   // (cancelled: every car once more)
            if (error == cudaSuccess) error = cudaMemsetAsync(a.turns, 0, sizeof(std::uint32_t));
            if (error == cudaSuccess) error = cudaMemsetAsync(a.goesOn, 0, sizeof(std::uint32_t));
            if (error == cudaSuccess) error = cudaMemsetAsync(a.cold, 0, sizeof(std::uint32_t));
        } else if (error == cudaSuccess) {
            error = cuda::carorder::LaunchCarOrder(
                    a.resumeWords, a.lanes, a.recordWords, 2u + offsetof(CudaCandidatePhysicsState, body.current.position) / 4u,
                    carOrder.Get(), {a.turns, a.goesOn, a.cold, rounds, warps}, a.taken, a.more, a.candidateCount,
                    std::max(std::min(blocks * blockWarps, a.lanes / CoreBlockSize) * CoreBlockSize / 2u * abreast, a.lanes / 4u), carOrder.Get() + CoreLanes(),
                    byTable && !CoreByPlace() ? coreSubsteps : 0.0f, 2u + offsetof(CudaCandidatePhysicsState, body.current.linearSpeed) / 4u, 2u + offsetof(CudaCandidatePhysicsState, body.current.angularSpeed) / 4u);
            a.order = carOrder.Get();
        }
        std::tuple<CoreArguments> arguments(a);
        int device = 0;
        if (error == cudaSuccess) error = cudaGetDevice(&device);
        if (error == cudaSuccess) {
            static std::mutex mutex;
            static std::map<std::pair<int, int>, std::uint64_t> owners;   // whose constants a GPU has
            const std::pair<int, int> here(device, byTable ? (coreClips ? 7 : coreWide ? 6 : coreFinishes ? 10 : 5) : coreScripted ? 2 : coreClips ? 4 : coreJudged ? 8 : coreRich ? 1 : coreWide ? 3 : coreFinishes ? 9 : 0);
            const std::lock_guard<std::mutex> lock(mutex);
            if (owners[here] != coreId) {
                owners.erase(here);
                error = byTable ? (coreClips ? SetCudaCoreClipsTableConstants : coreWide ? SetCudaCoreCarsTableConstants : coreFinishes ? SetCudaCoreFinishTableConstants : SetCudaCoreTableConstants)(tableConstants.get(), sizeof(CoreConstants)) :
                        coreScripted ? SetCudaCoreScriptConstants(coreConstants.get(), sizeof(CoreConstants)) :
                        coreClips ? SetCudaCoreClipsConstants(coreConstants.get(), sizeof(CoreConstants)) :
                        coreJudged ? SetCudaCoreJudgedConstants(coreConstants.get(), sizeof(CoreConstants)) :
                        coreRich ? SetCudaCoreWideConstants(coreConstants.get(), sizeof(CoreConstants)) :
                        coreWide ? SetCudaCoreCarsConstants(coreConstants.get(), sizeof(CoreConstants)) :
                        coreFinishes ? SetCudaCoreFinishConstants(coreConstants.get(), sizeof(CoreConstants))
                                 : SetCudaCoreConstants(coreConstants.get(), sizeof(CoreConstants));
                if (error != cudaSuccess) return error;
                owners[here] = coreId;
            }
            error = LaunchRuntimeKernelImpl(byTable ? CoreTableKernel() : CoreKernel(), blocks, blockWarps * CoreBlockSize, arguments,
                                            std::index_sequence_for<CoreArguments>{}, byTable ? 0u : CoreSharedBytes(blockWarps));
        }
        if (error != cudaSuccess) return error;
#if FOREVERVALIDATOR_CORE_MAP
        if (byTable) coreMap.Get()->Ask();
        if (coreWay != nullptr) {
            const std::uint32_t slot = static_cast<std::uint32_t>(running - sliceRunning.Get());
            coreSlices[slot] = {byTable, !resumed};
            error = cudaMemcpyAsync(coreDriven.Get() + slot, a.whys + CoreDrove, sizeof(std::uint32_t), cudaMemcpyDeviceToHost);
            if (error != cudaSuccess) return error;
        }
#endif
        launch.resumeWords = a.resumeWords;
        launch.pool.resumeStride = a.lanes;
        launch.pool.recordWords = a.recordWords;
        launch.pool.cold = coreCold.Get();
        launch.pool.who = a.who;
        launch.pool.taken = coldCounts;
        launch.pool.coreGoesOn = a.goesOn;
        launch.pool.coreTurns = a.turns;
        launch.pool.coreRounds = rounds;
        launch.pool.coreWarps = a.order != nullptr ? warps : nullptr;
        launch.pool.coldLeast = a.lanes / FOREVERVALIDATOR_CORE_COLD_SHARE;
        launch.pool.coldCars = ColdCars();
        slices.NextKernelBegins();
        error = LaunchSimulation(launch, true, limits, running);
        if (error == cudaSuccess && limits.ticks != 0u) error = cuda::carorder::LaunchLeft(a.resumeWords, a.lanes, a.taken, a.more, a.candidateCount, running);
        return error;
    }
#endif

    std::uint32_t SimulationRecordWords() const {
        // (whole pieces of 16 bytes: the core reads snapshots so)
        return ((SimulatesStunts()
                         ? SimulationResumeWords<CudaSearchStuntState>()
                         : SimulationResumeWords<CudaCandidatePhysicsState>()) +
                3u) & ~3u;
    }

    // Whether a condition or a Custom target reads what is not the run's
    // own: the attempt's number or the clock, or values changed between
    // batches (UpdateConditionConstants).
    bool ProgramsReadSearch() const {
        const auto reads = [](const CudaSearchConditionInstruction &use) {
            return use.opcode == CudaSearchConditionOpcode::Scalar &&
                    (use.value == CudaSearchConditionValue::Iterations ||
                     use.value == CudaSearchConditionValue::LastImprovementTime ||
                     use.value == CudaSearchConditionValue::LastRestartTime ||
                     use.value == CudaSearchConditionValue::CurrentTime);
        };
        if (configuration.condition &&
            (configuration.orderedAdmission ||
             std::any_of(configuration.condition->instructions.begin(),
                         configuration.condition->instructions.end(), reads))) {
            return true;
        }
        return configuration.evaluator.kind ==
                        CudaSearchEvaluatorKind::Scripted &&
                std::any_of(
                        std::begin(configuration.evaluator.scriptedInstructions),
                        std::end(configuration.evaluator.scriptedInstructions),
                        reads);
    }

    // The last tick a candidate may begin at from the baseline's snapshots
    // (0: only at the branch). Up to the first tick judged, no program has
    // read anything of the attempt.
    std::uint32_t LastStartTick() const {
        if (timelineTickCount < 2u) {
            return 0u;
        }
        if (!ProgramsReadSearch()) return timelineTickCount - 1u;
        if (configuration.evaluator.conditionWindowCount != 0u) return 0u;
        return static_cast<std::uint32_t>(std::min<std::int64_t>(
                timelineTickCount - 1u,
                (configuration.evaluationStartTimeMs -
                 configuration.branchTimeMs) /
                                configuration.tickDurationMs -
                        1));
    }

    BaselineSnapshots Snapshots() const {
        BaselineSnapshots snapshots;
        snapshots.words = snapshotWords.Get();
        snapshots.recordWords = SimulationRecordWords();
        snapshots.interval = std::max(1u, snapshotInterval);
        // (one: all begin at the branch)
        snapshots.count = std::max(1u, snapshotCount);
        snapshots.lastTick = lastStartTick;
        snapshots.startTicks = startTicks.Get();
        snapshots.order = laneOrder.Get();
        snapshots.scripts = snapshotScripts.Get();
        snapshots.scriptWords = SnapshotScriptWords();
        snapshots.histories = snapshotHistories.Get();
        return snapshots;
    }
    // Of a candidate's scripts what lasts (CudaRaceScriptPlaces).
    std::uint32_t SnapshotScriptWords() const { return Scripted() ? CudaRaceScriptPlaces::Memory + scriptMemoryWords : 0u; }

    // The candidates that drive: of those that are alike only one.
    const bool *DrivingCandidates() const {
        return sharesResults ? drivingCandidates.Get() : activeCandidates.Get();
    }

    // Finds the candidates that drive the same, and the tick from which each
    // does not drive as the baseline.
    void JoinAlike(std::uint32_t candidateCount) {
        AlikeCandidates alike;
        alike.baselineInputs = baselineInputs.Get();
        alike.baselineInputCount = static_cast<std::uint32_t>(configuration.baselineInputs.size());
        alike.candidateEvents = candidateEvents.Get();
        alike.eventCapacity = static_cast<std::uint32_t>(configuration.maximumEventCount);
        alike.candidateInputValues = candidateInputValues.Get();
        alike.compactInputOffsets = compactInputOffsets.Get();
        alike.compactRandomSteeringPipeline = compactRandomSteeringPipeline;
        alike.compactEditPipeline = compactEditPipeline;
        alike.sparseMutationPipeline = sparseMutationPipeline;
        alike.sameInputs = Scripted() || SimulatesStunts();
        alike.candidateEdits = CandidateEdits(candidateCount);
        alike.sparseCandidateEvents = SparseCandidateEvents(candidateCount);
        alike.eventCounts = eventCounts.Get();
        alike.candidateCount = candidateCount;
        alike.boundaryControls = mutableBoundaryControls.Get();
        alike.mutableFromTimeMs = mutableFromTimeMs;
        alike.tickDurationMs = configuration.tickDurationMs;
        alike.tickCount = timelineTickCount;
        alike.activeCandidates = activeCandidates.Get();
        alike.startTicks = startTicks.Get();
        const std::uint32_t places = AlikeCandidates::Places(candidateCount);
        alike.keys = reinterpret_cast<std::uint64_t *>(alikeWords.Get());
        alike.drivers = alikeWords.Get() + 2u * static_cast<std::size_t>(candidateCount);
        alike.table = alike.drivers + candidateCount;
        alike.tableMask = places - 1u;
        alike.driving = drivingCandidates.Get();
        ForInputs(candidateCount, [&](std::uint32_t first, std::uint32_t blocks) { ReadCandidateControlsKernel<<<blocks, GenerationBlockSize>>>(alike, first); });
        // (a program that reads the attempt's number tells them apart)
        sharesResults = !ProgramsReadSearch();
        if (!sharesResults) return;
        cudaMemsetAsync(alike.table, 0xff, places * sizeof(std::uint32_t));
        ForInputs(candidateCount, [&](std::uint32_t first, std::uint32_t blocks) { JoinAlikeCandidatesKernel<<<blocks, GenerationBlockSize>>>(alike, first); });
        SettleAlikeCandidatesKernel<<<(candidateCount - 1u) / GenerationBlockSize + 1u, GenerationBlockSize>>>(alike, 0u);
        if (SharesBeginnings(candidateCount) && !alike.sameInputs && TemporalWords() == 0u) ShareBeginnings(alike);
    }
    // Whether candidates begin with the records of others in such a batch:
    // where there are more of them than the GPU drives at once. (One waits
    // for the other; a small batch takes as long as its longest attempt.)
    bool SharesBeginnings(std::size_t candidates) const {
#if FOREVERVALIDATOR_SEARCH_CORE
        static const int wanted = [] {   // (for measurements and tests. 2: always)
            const char *const said = std::getenv("FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS");
            return said != nullptr ? std::atoi(said) : FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS;
        }();
        return FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS != 0 && usesCore && wanted != 0 && candidates <= std::size_t{1u} << SharedBeginnings::SlotBits &&
                timelineTickCount < 1u << SharedBeginnings::TickBits && (wanted == 2 || candidates >= 2u * std::size_t{CoreBlocks(UINT32_MAX)} * CoreBlockSize);
#else
        static_cast<void>(candidates);
        return false;
#endif
    }
    static std::size_t AlikeWords(std::size_t candidates) {
        return AlikeCandidates::Words(candidates) + (FOREVERVALIDATOR_SEARCH_CORE != 0 && FOREVERVALIDATOR_SEARCH_SHARES_BEGINNINGS != 0 ? SharedBeginnings::Words(candidates) : 0u);
    }
    void ShareBeginnings(const AlikeCandidates &alike) {
#if FOREVERVALIDATOR_SEARCH_CORE
        static_assert(ResumeLater == cuda::carorder::LaterWord && DrivesAlone == SharedBeginnings::Alone && ForkSlotBits == SharedBeginnings::SlotBits && ForkTickBits == SharedBeginnings::TickBits);
#endif
        SharedBeginnings shared;
        shared.alike = alike;
        shared.Place(alikeWords.Get() + AlikeCandidates::Words(alike.candidateCount));
        const std::uint32_t blocks = (alike.candidateCount - 1u) / GenerationBlockSize + 1u, places = alike.tableMask + 1u;
        ReadBeginningsKernel<<<blocks, GenerationBlockSize>>>(shared);
        for (std::uint32_t level = SharedBeginnings::Levels; level-- != 0u;) {
            cudaMemsetAsync(alike.table, 0xff, places * sizeof(std::uint32_t));
            cudaMemsetAsync(shared.latest, 0, places * sizeof(std::uint64_t));
            MeetInBeginningsKernel<<<blocks, GenerationBlockSize>>>(shared, level);
            LeaveBeginningsKernel<<<blocks, GenerationBlockSize>>>(shared, level);
        }
        const std::uint32_t count = SharedBeginnings::Sorted(alike.candidateCount), half = SharedBeginnings::SortBlock / 2u;
        cudaMemsetAsync(shared.forks, 0xff, count * sizeof(std::uint64_t));
        cudaMemsetAsync(shared.alone, 0xff, (alike.candidateCount + SharedBeginnings::FreeLanesWords(alike.candidateCount)) * sizeof(std::uint32_t));
        cudaMemsetAsync(shared.freeLanes, 0, 2u * sizeof(std::uint32_t));
        cudaMemsetAsync(shared.counts, 0, 2u * sizeof(std::uint32_t));
        ProveBeginningsKernel<<<blocks, GenerationBlockSize>>>(shared);
        SortForksWithinKernel<<<count / SharedBeginnings::SortBlock, half>>>(shared.forks, 1u, SharedBeginnings::SortBlockBits);
        for (std::uint32_t run = SharedBeginnings::SortBlockBits + 1u; count >> run != 0u; ++run) {
            for (std::uint32_t step = run; step-- > SharedBeginnings::SortBlockBits;) SortForksApartKernel<<<count / SharedBeginnings::SortBlock, half>>>(shared.forks, count, run, step);
            SortForksWithinKernel<<<count / SharedBeginnings::SortBlock, half>>>(shared.forks, run, run);
        }
        PlaceForksKernel<<<blocks, GenerationBlockSize>>>(shared);
        beginnings = shared;
    }

    void OrderLanes(const BaselineSnapshots &snapshots,
                    std::uint32_t candidateCount) {
        StartKeys starts;
        starts.snapshots = snapshots;
        starts.steps = StartKeys::Steps(snapshots.count);
        starts.tickDurationMs = configuration.tickDurationMs;
        starts.boundaryControls = mutableBoundaryControls.Get();
        starts.baselineInputs = baselineInputs.Get();
        starts.baselineInputCount = static_cast<std::uint32_t>(
                configuration.baselineInputs.size());
        cudaMemsetAsync(startCounts.Get(), 0,
                        starts.Bins() * sizeof(std::uint32_t));
        ForInputs(candidateCount, [&](std::uint32_t first, std::uint32_t blocks) {
        CountStartsKernel<<<blocks, GenerationBlockSize>>>(
                starts, DrivingCandidates(), candidateCount,
                candidateEvents.Get(),
                static_cast<std::uint32_t>(configuration.maximumEventCount),
                candidateInputValues.Get(), compactInputOffsets.Get(),
                compactRandomSteeringPipeline, compactEditPipeline,
                sparseMutationPipeline, CandidateEdits(candidateCount),
                SparseCandidateEvents(candidateCount), eventCounts.Get(),
                startKeys.Get(), startCounts.Get(), first);
        });
        SumStartsKernel<<<1u, SumBlockSize>>>(startCounts.Get(),
                                              starts.Bins());
        ForInputs(candidateCount, [&](std::uint32_t first, std::uint32_t blocks) {
        PlaceStartsKernel<<<blocks, GenerationBlockSize>>>(
                startKeys.Get(), candidateCount, startCounts.Get(),
                laneOrder.Get(), first);
        });
    }

    void ReleaseSnapshots() {
        snapshotCount = 0u;
        snapshotWords.Reset();
        snapshotHistories.Reset();
        snapshotRunning.Reset();
        snapshotScripts.Reset();
    }
    // Memory for the baseline's snapshots; false: none are kept (the
    // candidates then begin at the branch).
    bool ReserveSnapshots() {
        constexpr std::uint32_t LeastInterval = 2u;
        std::uint32_t MostSnapshots = 256u;
        snapshotCount = 0u;
        if (FOREVERVALIDATOR_SEARCH_SNAPSHOTS == 0) return false;
        // (fewer of them for scripts with much memory)
        while (MostSnapshots > 16u && std::size_t{MostSnapshots} * SnapshotScriptWords() * sizeof(std::uint32_t) > std::size_t{64u} << 20u) MostSnapshots /= 2u;
        snapshotInterval = std::max(
                LeastInterval, (lastStartTick + MostSnapshots) / MostSnapshots);
        const std::uint32_t records = lastStartTick / snapshotInterval + 1u;
        if (records < 2u) return false;
        if (snapshotRunning.Bytes() != 0u) return true;
        if (!snapshotWords.Allocate(
                    static_cast<std::size_t>(records) *
                    SimulationRecordWords()) ||
            !snapshotHistories.Allocate(static_cast<std::size_t>(records) * TemporalWords()) ||
            (Scripted() && !snapshotScripts.Allocate(static_cast<std::size_t>(records) * SnapshotScriptWords())) ||
            !snapshotRunning.Allocate(records)) {
            static_cast<void>(cudaGetLastError());
            ReleaseSnapshots();
            return false;
        }
        processorRecords = 0u;
        UpdateResidentBytes();
        return true;
    }

    // The first of the snapshots from the processor (baselineStates): those
    // that hold nothing but the car's state, because no tick up to there is
    // judged, or only for the target's event, which comes later. What else a
    // record has is the candidate's own and made when it begins. The last two
    // are left to RecordSnapshots.
    void TakeBaselineStates(
            const std::function<bool(const std::vector<std::uint32_t> &,
                                     std::vector<CudaCandidateState> *)> &states) {
        processorRecords = 0u;
        static const bool wanted = [] {
            const char *const said = std::getenv("FOREVERVALIDATOR_SEARCH_PROCESSOR_SNAPSHOTS");
            return said == nullptr || std::atoi(said) != 0;
        }();
        if (!wanted || !states || Scripted() || TemporalWords() != 0u ||
            configuration.evaluator.conditionWindowCount != 0u ||
            !ReserveSnapshots()) {
            return;
        }
        const std::uint32_t records = lastStartTick / snapshotInterval + 1u;
        const bool event =
                configuration.evaluator.kind == CudaSearchEvaluatorKind::FinishTime ||
                configuration.evaluator.kind == CudaSearchEvaluatorKind::CheckpointEvent;
        std::int64_t until = configuration.evaluationStartTimeMs;
        if (event && configuration.incumbent) {
            until = std::max(until, static_cast<std::int64_t>(configuration.incumbent->timeMs) -
                                            static_cast<std::int64_t>(configuration.tickDurationMs));
        } else if (configuration.evaluator.kind == CudaSearchEvaluatorKind::FinishTime) {
            // (a search's first baseline: the states themselves say how long the race goes on, below)
            until = std::numeric_limits<std::int64_t>::max();
        }
        const auto timeAfter = [&](std::uint32_t ticks) {
            return configuration.branchTimeMs +
                    static_cast<std::int64_t>(ticks) * configuration.tickDurationMs;
        };
        std::vector<std::uint32_t> after;
        for (std::uint32_t record = 1u; record + 1u < records &&
             timeAfter(record * snapshotInterval) < until; ++record) {
            after.push_back(record * snapshotInterval);
        }
        std::vector<CudaCandidateState> found;
        if (after.size() < 2u || !states(after, &found)) return;
        std::size_t count = 0u;
        while (count < std::min(found.size(), after.size()) &&
               !found[count].race.progress.raceCompleted &&
               !found[count].race.progress.raceGivenUp) {
            ++count;
        }
        if (count == 0u) return;
        const std::size_t recordWords = SimulationRecordWords();
        std::vector<std::uint32_t> words(count * recordWords, 0u);
        for (std::size_t index = 0u; index < count; ++index) {
            std::uint32_t *const record = words.data() + index * recordWords;
            std::uint32_t at = 1u;   // (TransferSimulationLoop's order)
            const auto put = [&](const auto &value) {
                std::memcpy(record + at, &value, sizeof(value));
                at += ResumeWords<std::decay_t<decltype(value)>>();
            };
            put(after[index]);
            put(static_cast<const CudaCandidatePhysicsState &>(found[index]));
            at += ResumeWords<CandidateInputCursor>() + ResumeWords<CudaSearchInputEvent>() +
                    ResumeWords<DeviceControlState>();
            put(DeviceSample{});
            put(experimental::VelocityHold{});
            const std::int64_t judged =
                    (timeAfter(after[index]) - configuration.evaluationStartTimeMs) /
                            configuration.tickDurationMs + 1;
            put(timeAfter(after[index]) < configuration.evaluationStartTimeMs
                        ? 0u : static_cast<std::uint32_t>(
                                       std::min<std::int64_t>(judged, after[index])));
            put((configuration.evaluator.conditionWindowsMetBefore & 0xffffu) << 8u);
            if (SimulatesStunts()) {
                put(found[index].stunts);
                put(found[index].stuntEvents.count);
            }
        }
        if (cudaMemcpy(snapshotWords.Get() + recordWords, words.data(),
                       words.size() * sizeof(words[0]),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            static_cast<void>(cudaGetLastError());
            return;
        }
        processorRecords = static_cast<std::uint32_t>(count);
    }

    // Runs the baseline in slices of the snapshots' interval that each leave
    // their record in the snapshots' memory, up to the last that is wanted.
    // The run's record is then the first place's, which no candidate reads.
    cudaError_t RecordSnapshots(SimulationLaunch launch) {
        const std::size_t recordWords = SimulationRecordWords();
        const std::uint32_t records =
                lastStartTick / snapshotInterval + 1u;
        SliceLimits limits;
        limits.ticks = snapshotInterval;
        cudaError_t error = cudaMemsetAsync(
                snapshotRunning.Get(), 0, snapshotRunning.Bytes());
        const std::uint32_t first = processorRecords + 1u;
        if (first != 1u && error == cudaSuccess) {
            // The run goes on from the last one that the processor made, as
            // a candidate that begins there.
            error = cudaMemsetAsync(snapshotRunning.Get() + 1u, 1,
                                    processorRecords * sizeof(std::uint32_t));
            if (error == cudaSuccess) error = cudaMemsetAsync(startTicks.Get(), 0x7f, sizeof(std::uint32_t));
            if (error == cudaSuccess) error = cudaMemsetAsync(laneOrder.Get(), 0, sizeof(std::uint32_t));
            launch.snapshots = Snapshots();
            launch.snapshots.count = first;
        }
        for (std::uint32_t record = first;
             record <= records && error == cudaSuccess; ++record) {
            launch.resumeWords =
                    snapshotWords.Get() + (record % records) * recordWords;
            if (record != first) {
                error = cudaMemcpyAsync(
                        launch.resumeWords,
                        snapshotWords.Get() + (record - 1u) * recordWords,
                        recordWords * sizeof(std::uint32_t),
                        cudaMemcpyDeviceToDevice);
            }
            if (error == cudaSuccess && record != records) {
                error = LaunchSimulation(launch, record != first, limits,
                                         snapshotRunning.Get() + record);
                if (Scripted() && error == cudaSuccess) {
                    // (the baseline is the launch's only candidate)
                    error = cudaMemcpyAsync(
                            snapshotScripts.Get() + record * std::size_t{SnapshotScriptWords()},
                            scriptWords.Get(),
                            SnapshotScriptWords() * sizeof(std::uint32_t),
                            cudaMemcpyDeviceToDevice);
                }
                if (error == cudaSuccess && TemporalWords() != 0u) {   // (the baseline has the first place)
                    error = cudaMemcpyAsync(
                            snapshotHistories.Get() + static_cast<std::size_t>(record) * TemporalWords(),
                            temporalHistories.Get(), TemporalWords() * sizeof(std::uint64_t),
                            cudaMemcpyDeviceToDevice);
                }
            }
            launch.snapshots = BaselineSnapshots{};
        }
        return error;
    }

    // The snapshots of a baseline that was not run by this session (it began
    // with a known best), recorded in front of a mutation batch. Nothing of
    // the batch or the global best is touched: slot 0 holds no best to beat
    // meanwhile, and is seeded for the batch afterwards.
    template <typename CancelRequested>
    cudaError_t RecordBaselineFirst(double currentTimeSeconds,
                                    CancelRequested &&cancelRequested) {
        Event recorded;
        if (!recorded.Valid()) return cudaErrorMemoryAllocation;
        cudaError_t error = cudaMemsetAsync(
                candidateBestSamples.Get(), 0, sizeof(DeviceSample));
        if (error != cudaSuccess) return error;
        GenerateCandidates(0u, 1u, true);
        SimulationLaunch launch{
                0u, 1u, true, currentTimeSeconds, 1u,
                snapshotWords.Get(), CandidatePool{}, BaselineSnapshots{}};
        launch.pool.resumeStride = 1u;
        error = RecordSnapshots(launch);
        if (error != cudaSuccess) return error;
        cudaEventRecord(recorded.Get());
        while ((error = cudaEventQuery(recorded.Get())) ==
               cudaErrorNotReady) {
            cancelRequested();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (error != cudaSuccess) return error;
        if (cancelRequested()) {
            snapshotsTried = false;
            return cudaSuccess;
        }
        return CountSnapshots();
    }

    // The snapshots a finished baseline run left.
    cudaError_t CountSnapshots() {
        std::vector<std::uint32_t> running(
                lastStartTick / snapshotInterval + 1u);
        const cudaError_t error = cudaMemcpy(
                running.data(), snapshotRunning.Get(),
                snapshotRunning.Bytes(), cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) return error;
        snapshotCount = 1u;
        while (snapshotCount < running.size() &&
               running[snapshotCount] != 0u) {
            ++snapshotCount;
        }
        return cudaSuccess;
    }

    // Whether batches may be run ahead: launches are short, and nothing that
    // an attempt reads changes between two batches.
    bool RunsAhead() const {
        return SearchAhead::Most() != 0u && Sliced() && FOREVERVALIDATOR_SEARCH_POOL != 0 && baselineEvaluated && !configuration.orderedAdmission && !ProgramsReadSearch();
    }

    CudaSearchBatchExecution RunBatch(
            std::uint64_t firstCandidateId, std::uint32_t candidateCount,
            const std::function<bool()> &cancellationRequested) {
        if ((batchBuffersLost || coreLater != nullptr) && !Mend(cancellationRequested)) {
            CudaSearchBatchExecution result;
            result.status = CudaSearchStatus::CapacityExceeded;
            result.firstCandidateId = firstCandidateId;
            result.candidateCount = candidateCount;
            result.diagnostic = "CUDA search device allocation failed: the batch's buffers have no room any more";
            return result;
        }
        if (candidateCount == 0u || candidateCount > askedBatchSize || !RunsAhead()) {
            ahead.Drop();
            return ExecuteFilled(firstCandidateId, candidateCount, false, cancellationRequested, candidateCount);
        }
        if (ahead.Holds(firstCandidateId, candidateCount)) {
            const std::uint32_t from = static_cast<std::uint32_t>(firstCandidateId - ahead.first);
            const auto facts = ahead.facts.begin() + from;
            if (std::none_of(facts, facts + candidateCount, [](std::uint32_t fact) { return (fact & SlotFailed) != 0u; })) {
                CudaSearchBatchExecution result = Execute(firstCandidateId, candidateCount, false, cancellationRequested, ahead.slots, from, false);
                if (result.status == CudaSearchStatus::Success) ahead.Called(firstCandidateId, candidateCount);
                else ahead.Drop();
                if (result.status != CudaSearchStatus::AheadFailed) return result;
                // (cancelled: answered as if nothing had been run ahead)
                return ExecuteFilled(firstCandidateId, candidateCount, false, cancellationRequested, candidateCount);
            }
        }
        ahead.Drop();
        const std::uint32_t slots = ReserveAhead(candidateCount, ahead.Slots(firstCandidateId, candidateCount, configuration.candidatesPerBaseline));
        ahead.Called(firstCandidateId, candidateCount);
        CudaSearchBatchExecution result = ExecuteFilled(firstCandidateId, candidateCount, false, cancellationRequested, slots);
        if (slots > candidateCount && result.status == CudaSearchStatus::AheadFailed) {
            // (an attempt of the batch itself failed: as if none had been run ahead)
            ahead.Drop();
            return ExecuteFilled(firstCandidateId, candidateCount, false, cancellationRequested, candidateCount);
        }
        if (result.status == CudaSearchStatus::Success) ahead.Ran(candidateCount, slots, result.kernelMilliseconds);
        else ahead.Drop();
        return result;
    }

    // A batch, run again while it needed around-walls corners not filled
    // yet, from the global best it started with: its answers are those of
    // tables filled in full.
    CudaSearchBatchExecution ExecuteFilled(
            std::uint64_t firstCandidateId,
            std::uint32_t candidateCount,
            bool baseline,
            const std::function<bool()> &cancellationRequested,
            std::uint32_t slotCount) {
        const bool tables = !configuration.aroundWallsTables.empty();
        std::uint32_t reruns = 0u;
        for (bool rerun = false;; rerun = true, ++reruns) {
            const cudaError_t backup =
                    tables || Scripted() ? CopyGlobalBest(rerun) : cudaSuccess;
            if (backup != cudaSuccess) {
                CudaSearchBatchExecution result;
                result.status = CudaSearchStatus::DeviceFailure;
                result.firstCandidateId = firstCandidateId;
                result.candidateCount = candidateCount;
                result.diagnostic = CudaFailure("saving the CUDA global best", backup);
                return result;
            }
            CudaSearchBatchExecution result = Execute(
                    firstCandidateId, candidateCount, baseline, cancellationRequested, slotCount, 0u, true);
            result.aroundWallsReruns = reruns;
            if (result.status == CudaSearchStatus::ScriptMemoryExceeded) {
                scriptMemoryWords = std::min(
                        scriptMemoryWords * 2u,
                        configuration.scripts->memoryWords);
                scriptStackWords = std::min(
                        scriptStackWords * 4u,
                        configuration.scripts->stackWords);
                // (they have the smaller memory; the next ones are made with the batch)
                ReleaseSnapshots();
                snapshotsTried = false;
                if (!scriptWords.Allocate(
                            ScriptWords(configuration.maximumBatchSize))) {
                    if (slotCount > candidateCount) {
                        // (room for the batch's own, perhaps)
                        ahead.mostSlots = askedBatchSize;
                        if (ResizeBatchCapacity(askedBatchSize, nullptr)) {
                            if (CopyGlobalBest(true) == cudaSuccess) result.status = CudaSearchStatus::AheadFailed;
                            return result;
                        }
                    }
                    result.status = CudaSearchStatus::CapacityExceeded;
                    result.diagnostic =
                            "CUDA search device allocation failed: the "
                            "map's scripts need more memory";
                    return result;
                }
                UpdateResidentBytes();
                continue;
            }
            if (result.status != CudaSearchStatus::Success || !tables) {
                return result;
            }
            std::string diagnostic;
            std::uint64_t filled = 0u;
            try {
                filled = FillMissedAroundWallsCorners(&diagnostic);
            } catch (...) {
                // (the callers are noexcept. Not worded as the card's
                // memory: a smaller batch would not help, and this one's
                // best is not to be kept)
                diagnostic = "filling the around-walls corners failed on the host";
            }
            if (!diagnostic.empty()) {
                result.status = CudaSearchStatus::DeviceFailure;
                result.diagnostic = diagnostic;
                return result;
            }
            if (filled == 0u) return result;
            ahead.Drop();
            if (baseline) baselineEvaluated = false;
            if (snapshotsFromThisBatch) {
                // (recorded with corners missing)
                snapshotCount = 0u;
                snapshotsTried = false;
            }
        }
    }

    CudaSearchBatchExecution Execute(
            std::uint64_t firstCandidateId,
            std::uint32_t candidateCount,
            bool baseline,
            const std::function<bool()> &cancellationRequested,
            // The attempts that run, or ran: the batch's own from
            // firstSlot on. Not fresh: they ran with an earlier batch.
            std::uint32_t slotCount,
            std::uint32_t firstSlot,
            bool fresh) noexcept {
        CudaSearchBatchExecution result;
        result.firstCandidateId = firstCandidateId;
        result.candidateCount = candidateCount;
        if (!conditionHealthy) {
            result.status = CudaSearchStatus::DeviceFailure;
            result.diagnostic = "CUDA condition table is unavailable after a failed upload";
            return result;
        }
        result.residentDeviceBytes = AskedBytes();
        const std::size_t aliasedEditBytes =
                editStorageAliasesTemporary
                ? std::min(
                          editStorageBytes,
                          temporaryEvents.Bytes())
                : 0u;
        result.candidateInputDeviceBytes =
                candidateInputValues.Bytes() +
                (sparseMutationPipeline
                         ? sparseReferences.Bytes() +
                                   sparseEdits.Bytes()
                         : compactEditPipeline
                         ? editStorageBytes
                         : candidateEvents.Bytes());
        result.mutationScratchDeviceBytes =
                randomStateWords.Bytes() +
                (compactEditPipeline
                         ? candidateEvents.Bytes() : 0u) +
                temporaryEvents.Bytes() -
                aliasedEditBytes +
                passBaselineEvents.Bytes() +
                eligibleIndices.Bytes() +
                sharedEligibleIndices.Bytes() +
                sparseSnapshotReferences.Bytes() +
                sparseScratchEdits.Bytes();
        result.mutationDeviceBytes =
                baselineInputs.Bytes() +
                modifiers.Bytes() +
                smoothWeights.Bytes() +
                compactInputIndices.Bytes() +
                compactInputOffsets.Bytes() +
                result.candidateInputDeviceBytes +
                result.mutationScratchDeviceBytes +
                eventCounts.Bytes() +
                mutationCounts.Bytes() +
                statuses.Bytes() +
                activeCandidates.Bytes();
        result.winnerSelectionDeviceBytes = winnerSelectionBytes;
        if ((!baseline && !baselineEvaluated) ||
            candidateCount == 0u ||
            candidateCount > askedBatchSize) {
            result.status = CudaSearchStatus::InvalidArgument;
            result.diagnostic = !baselineEvaluated && !baseline
                    ? "CUDA baseline must be evaluated before mutation batches"
                    : "invalid CUDA search batch size";
            return result;
        }
        bool cancelled = false;
        if (cancellationRequested) {
            try {
                cancelled = cancellationRequested();
            } catch (...) {
                cancelled = true;
            }
        }
        *cancellation.Host() = cancelled ? 1u : 0u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        cudaError_t error = cudaSuccess;
        const double currentTimeSeconds =
                std::chrono::duration<double>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
        const bool recording = baseline && ReserveSnapshots();
        // (asked while waiting for the GPU; the kernels read the flag)
        const auto cancelRequested = [&]() {
            if (!cancelled && cancellationRequested) {
                try {
                    cancelled = cancellationRequested();
                } catch (...) {
                    cancelled = true;
                }
                if (cancelled) {
                    *cancellation.Host() = 1u;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                }
            }
            return cancelled;
        };
        snapshotsFromThisBatch = false;
        constexpr std::uint32_t LeastRecordingBatch =
                FOREVERVALIDATOR_SEARCH_LATE_SNAPSHOTS;
        if (baseline) {
            snapshotsTried = true;
        } else if (LeastRecordingBatch != 0u && fresh &&
                   !snapshotsTried && !cancelled &&
                   slotCount >= LeastRecordingBatch) {
            snapshotsTried = true;
            if (ReserveSnapshots()) {
                snapshotsFromThisBatch = true;
                error = RecordBaselineFirst(currentTimeSeconds, cancelRequested);
                if (error != cudaSuccess) {
                    snapshotCount = 0u;
                    result.status = CudaSearchStatus::DeviceFailure;
                    result.diagnostic = CudaFailure(
                            "recording the CUDA baseline", error);
                    return result;
                }
            }
        }
        result.residentDeviceBytes = AskedBytes();
        result.bytesPerCandidate = bytesPerCandidate;
        result.bytesPerLane = LaneBytes(collisionShapeCount);
        const std::uint64_t held = BatchBytes(configuration.maximumBatchSize), fixed = residentBytes > held ? residentBytes - held : 0u;
        for (std::size_t k = 0u; k < result.sessionBytes.size(); ++k) result.sessionBytes[k] = fixed + BatchBytes(1u << k);
#if FOREVERVALIDATOR_SEARCH_CORE && FOREVERVALIDATOR_CORE_MAP
        if (coreMap.Get() != nullptr) result.releasableBytes = coreMap.Get()->Bytes();
#endif
        result.lanes = ScratchLanes(askedBatchSize);
        result.mostLanes = ScratchLanes(UINT32_MAX);

        const SimulationKernelMetrics *simulationMetrics =
                &simulationKernelMetrics;
        result.evaluationCurrentTimeSeconds = currentTimeSeconds;
        SlicedLaunch simulationSlices;
        simulationSlices.mostStalls = 4u * timelineTickCount + 1000u;
        // The batch's answer where nothing in it improves on the best, from
        // the slots' facts alone: nothing runs for it.
        const auto unchanged = [&]() {
            if (!knownBest || firstSlot + candidateCount > ahead.facts.size()) return false;
            std::uint32_t evaluated = 0u, seen = 0u;
            std::uint64_t mutations = 0u;
            for (std::uint32_t slot = firstSlot; slot < firstSlot + candidateCount; ++slot) {
                const std::uint32_t fact = ahead.facts[slot];
                seen |= fact;
                evaluated += (fact & SlotActive) != 0u ? 1u : 0u;
                mutations += fact >> SlotBits;
            }
            if ((seen & (SlotImproves | SlotFailed)) != 0u) return false;
            result.status = CudaSearchStatus::Success;
            result.admittedCandidateCount = candidateCount;
            result.evaluatedCandidateCount = evaluated;
            result.evaluatorCalls = static_cast<std::uint64_t>(evaluated) * evaluationTickCount;
            result.totalMutationCount = mutations;
            result.best = *knownBest;
            result.simulationThreadsPerBlock = SimulationBlockSize;
            result.simulationRegistersPerThread = simulationMetrics->registersPerThread;
            result.simulationLocalBytesPerThread = simulationMetrics->localBytesPerThread;
            result.simulationActiveBlocksPerMultiprocessor = simulationMetrics->activeBlocksPerMultiprocessor;
            result.simulationTheoreticalOccupancy = simulationMetrics->theoreticalOccupancy;
            return true;
        };
        if (!fresh && cancelled) {
            result.status = CudaSearchStatus::AheadFailed;
            return result;
        }
        if (!fresh && unchanged()) return result;
        Event started;
        Event winnerInitialized;
        Event mutationsGenerated;
        Event simulationFinished;
        Event finishRefined;
        Event winnerReduced;
        Event winnerStateCaptured;
        Event finished;
        if (!started.Valid() || !winnerInitialized.Valid() ||
            !mutationsGenerated.Valid() ||
            !simulationFinished.Valid() ||
            !finishRefined.Valid() ||
            !winnerReduced.Valid() ||
            !winnerStateCaptured.Valid() || !finished.Valid()) {
            result.status = CudaSearchStatus::DeviceFailure;
            result.diagnostic = "CUDA search event creation failed";
            return result;
        }
        cudaEventRecord(started.Get());
        SeedCandidateBestSamplesKernel<<<1u, 1u>>>(
                candidateBestSamples.Get() + firstSlot, globalBestSample.Get());
        cudaEventRecord(winnerInitialized.Get());
        if (fresh) {
        GenerateCandidates(firstCandidateId, slotCount, baseline);
        BaselineSnapshots snapshots;
        sharesResults = false;
        beginnings.reset();
        if (!baseline && FOREVERVALIDATOR_SEARCH_JOINS_ALIKE != 0) JoinAlike(slotCount);
        if (!baseline &&
            (snapshotCount > 1u ||
             FOREVERVALIDATOR_SEARCH_ORDERS_BY_STEERING != 0)) {
            snapshots = Snapshots();
            OrderLanes(snapshots, slotCount);
        }
        cudaEventRecord(mutationsGenerated.Get());
        const std::uint32_t simulationBlocks =
                (slotCount - 1u) / SimulationBlockSize + 1u;
        const bool pooled = !baseline && FOREVERVALIDATOR_SEARCH_POOL != 0;
        SimulationLaunch simulation{
                firstCandidateId, slotCount, baseline, currentTimeSeconds,
                pooled ? std::min(simulationBlocks, scratchLanes / SimulationBlockSize)
                       : simulationBlocks,
                simulationResume.Get(), CandidatePool{}, snapshots};
        simulation.pool.resumeStride = scratchLanes;
#if FOREVERVALIDATOR_SEARCH_CORE
        const bool nearMovers = usesCore && pooled && moverBoxes != 0u;
        if (nearMovers) moverWay.Begin(slotCount);
        // (a batch of the present kernel's own, as if there were no core: it has every block of the GPU, and its cars in groups)
        const bool presentAlone = nearMovers && moverWay.way == MoverWay::Present && MoverWay::Said() == 0u;
        const bool byCore = usesCore && !presentAlone;
        if (byCore) simulation.pool.resumeStride = 1u;
#else
        constexpr bool byCore = false, presentAlone = false;
#endif
        error = cudaMemsetAsync(poolTaken.Get(), 0, poolTaken.Bytes());
        if (error == cudaSuccess && finishBests.Bytes() != 0u) error = cudaMemsetAsync(finishBests.Get(), 0xff, finishBests.Bytes());   // (none yet)
        if (pooled) {
            simulation.pool.taken = poolTaken.Get();
            simulation.pool.blocks = simulationBlocks;
        }
        if (recording && error == cudaSuccess) {
            simulation.pool.resumeStride = 1u;
            error = RecordSnapshots(simulation);
            simulation.resumeWords = snapshotWords.Get();
        }
        if (error != cudaSuccess) {
            result.status = CudaSearchStatus::DeviceFailure;
            result.diagnostic =
                    CudaFailure("preparing the CUDA simulation", error);
            return result;
        }
        std::uint32_t slices = 0u;
        const auto launchSimulation = [&](bool resumed,
                                          const SliceLimits &limits,
                                          std::uint32_t *running) {
            if (pooled) {
#if FOREVERVALIDATOR_SEARCH_CORE
                if (byCore) return LaunchCore(simulation, resumed, limits, running, simulationSlices);
#endif
                GroupLanes(simulation, slices++);
            }
            return LaunchSimulation(simulation, resumed || recording, limits,
                                    running);
        };
        double simulationMostScale = 4.0;
#if FOREVERVALIDATOR_SEARCH_CORE
        // (all of the core's blocks run at once; one that ends early had nothing left to do)
        if (byCore && pooled) simulationMostScale = 1.0;
#endif
#if FOREVERVALIDATOR_SEARCH_CORE && FOREVERVALIDATOR_CORE_MAP
        if (byCore && pooled) {
            MakeCoreMap(cancelRequested);
            if (coreWay != nullptr) {
                if (coreMap.Get() != nullptr && !coreWay->WantsTable()) { cudaDeviceSynchronize(); coreMap.Give(); }   // (another session may have it, or its memory)
                simulationSlices.measured = [this](std::uint32_t slot, bool whole, double milliseconds) { CoreSliceOver(slot, whole, milliseconds); };
            }
        }
#endif
        const cudaError_t simulationLaunch = Sliced()
                ? simulationSlices.Run(
                          byCore ? SimulationLimits(simulation.blocks, pooled) : Limits(simulation.blocks),
                          configuration.launchMilliseconds,
                          baseline ? baselineTimeScale : presentAlone ? presentTimeScale : simulationTimeScale, sliceRunning.Get(),
                          sliceRunningHost.Get(), launchSimulation,
                          cancelRequested, simulationMostScale)
                : launchSimulation(false, SliceLimits{}, nullptr);
        if (simulationLaunch != cudaSuccess) {
            result.status = CudaSearchStatus::DeviceFailure;
            result.diagnostic = CudaFailure(
                    "running CUDA simulation kernel",
                    simulationLaunch);
            return result;
        }
        cudaEventRecord(simulationFinished.Get());
        inputLaunches.Mark(0u);
#if FOREVERVALIDATOR_SEARCH_CORE
        if (nearMovers) {
            std::uint32_t whys[CoreWhys]{};
            const bool counted = presentAlone ? cudaDeviceSynchronize() == cudaSuccess : cudaMemcpy(whys, coreCold.Get() + CoreLanes() + 5u, sizeof whys, cudaMemcpyDeviceToHost) == cudaSuccess;
            if (counted && Sliced() && !cancelRequested()) moverWay.End(whys[CoreNearMovers], whys[CoreDrove]);
            if (counted && std::getenv("FOREVERVALIDATOR_CORE_SAYS") != nullptr) {
                std::fprintf(stderr, "moving blocks: %u boxes at %u clocks, %u ticks near them left, %u driven, way %u; ms: stays %.1f, present %.1f, comes back %.1f\n", moverBoxes, moverRows,
                             presentAlone ? slotCount * timelineTickCount : whys[CoreNearMovers], whys[CoreDrove], static_cast<unsigned>(moverWay.way), moverWay.milliseconds[0], moverWay.milliseconds[1], moverWay.milliseconds[2]);
            }
        }
        if (byCore && pooled && std::getenv("FOREVERVALIDATOR_CORE_SAYS") != nullptr) {
            std::uint32_t whys[CoreWhys]{};
            if (cudaMemcpy(whys, coreCold.Get() + CoreLanes() + 5u, sizeof whys, cudaMemcpyDeviceToHost) == cudaSuccess) {
                std::fprintf(stderr, "search core: %u attempts, %u ticks driven, left to the other kernel: %u for their inputs, %u no list, %u no room, %u order, %u response, %u forces, %u a trigger\n",
                             slotCount, whys[CoreDrove], whys[0], whys[1], whys[2], whys[3], whys[4], whys[5], whys[6]);
                if (whys[CoreRounds] != 0u) std::fprintf(stderr, "search core: %u rounds of a warp, in each %.2f cars that go and %.2f that are there, %u of them began ticks\n", whys[CoreRounds], whys[CoreRounds + 1u] / double(whys[CoreRounds]), whys[CoreRounds + 2u] / double(whys[CoreRounds]), whys[CoreRounds + 3u]);
                if (SlicedLaunch::Traces()) {
                    std::fprintf(stderr, "launches, ms and the attempts left:");
                    for (const auto &[milliseconds, running] : simulationSlices.Trace()) std::fprintf(stderr, " %.1f/%u", milliseconds, running);
                    std::fprintf(stderr, "\n");
                }
#if FOREVERVALIDATOR_CORE_MAP
                if (coreWay != nullptr) {
                    std::fprintf(stderr, "the way to the contacts: %s, at the last decision the table was %.2f times as fast (round by round", coreWay->Name(), coreWay->Gain());
                    for (const double one : coreWay->Trial()) std::fprintf(stderr, " %.2f", one);
                    std::fprintf(stderr, ")\n");
                }
                if (const CoreMap *const map = coreMap.Get()) {
                    const std::array<double, 4> parts = map->Parts();
                    std::fprintf(stderr, "map table: cars waited %u times for a block and %u times for the lists; %u blocks and %u empty ones, %u asked for by cars, %u entries in the wheels' lists, %u in the body's, %.1f MB (fixed %.1f, cells %.1f, wheels' lists %.1f, body's %.1f), %.1f ms to fill them (%u waits for the card, the longest filling %.1f ms), made anew %u times%s\n",
                                 whys[CoreWaited], whys[CoreRefused], map->Blocks(), map->Empty(), map->Asked(), map->Entries(), map->BodyEntries(), map->Bytes() / 1048576.0, parts[0], parts[1], parts[2], parts[3], map->Milliseconds(), map->Waits(), map->LongestFilling(), map->Renewals(), map->Exhausted() ? ", EXHAUSTED" : map->Full() ? ", FULL" : "");
                }
#endif
            }
        }
#endif
        if (configuration.evaluator.kind ==
            CudaSearchEvaluatorKind::FinishTime) {
            const auto launchFinishRefinement =
                    [&](auto stateType, auto simulateStunts,
                        auto eightOrderedEllipsoids, auto withScripts) {
                using State = decltype(stateType);
                constexpr bool SimulateStunts =
                        decltype(simulateStunts)::value;
                constexpr bool EightOrderedEllipsoids =
                        decltype(eightOrderedEllipsoids)::value;
                using Kernel = decltype(&RefineSearchFinishTimesKernel<
                        State, SimulateStunts, EightOrderedEllipsoids, false>);
                Kernel refine = nullptr;
                if constexpr (decltype(withScripts)::value) {
                    refine = CudaScriptKernelAs<Kernel>(
                            CudaScriptFinishKernel(EightOrderedEllipsoids));
                } else {
                    refine = &RefineSearchFinishTimesKernel<
                            State, SimulateStunts, EightOrderedEllipsoids,
                            false>;
                }
                ForFinishes(slotCount, (scratchLanes - 1u) / SimulationBlockSize + 1u,
                            [&](std::uint32_t first, std::uint32_t end, const SliceLimits &limits, bool resumed) {
                cudaMemsetAsync(poolTaken.Get(), 0, poolTaken.Bytes());
                refine<<<(scratchLanes - 1u) / SimulationBlockSize + 1u,
                         SimulationBlockSize>>>(
                        configuration.deviceScene,
                        configuration.deviceStaticConfiguration,
                        branchState.Get(),
                        mutableBoundaryControls.Get(),
                        baselineTicks.Get(),
                        timelineTickCount,
                        configuration.tickDurationMs,
                        configuration.prestartDurationMs,
                        configuration.branchTimeMs,
                        mutableFromTimeMs,
                        configuration.evaluationStartTimeMs,
                        static_cast<std::uint32_t>(
                                configuration.maximumEventCount),
                        candidateBestSamples.Get(),
                        finishRefinements.Get(),
                        finishCheckpointStates.Get(),
                        finishCheckpointTicks.Get(),
                        finishBests.Get(),
                        baselineInputs.Get(),
                        static_cast<std::uint32_t>(
                                configuration.baselineInputs.size()),
                        candidateEvents.Get(),
                        candidateInputValues.Get(),
                        compactInputOffsets.Get(),
                        compactInputCount,
                        compactRandomSteeringPipeline,
                        compactEditPipeline,
                        sparseMutationPipeline,
                        CandidateEdits(slotCount),
                        SparseCandidateEvents(slotCount),
                        eventCounts.Get(),
                        statuses.Get(),
                        baseline ? activeCandidates.Get() : DrivingCandidates(),
                        collisionScratch.Get(),
                        shapeCollisionScratch.Get(),
                        shapeWorldScratch.Get(),
                        movingBoundsScratch.Get(),
                        surfaceHitScratch.Get(),
                        meshRangeScratch.Get(),
                        meshCellScratch.Get(),
                        responseOrderScratch.Get(),
                        scratchLanes,
                        collisionShapeCount,
                        cancellation.Get(),
                        slotCount,
                        first,
                        end,
                        poolTaken.Get(),
                        limits,
                        resumed,
                        finishesLeft.Get(),
                        ScriptLaunch());
                });
            };
            const auto launchForShapes = [&](auto withScripts) {
                if (eightOrderedEllipsoids) {
                    launchFinishRefinement(
                            CudaCandidatePhysicsState{}, std::false_type{},
                            std::true_type{}, withScripts);
                } else {
                    launchFinishRefinement(
                            CudaCandidatePhysicsState{}, std::false_type{},
                            std::false_type{}, withScripts);
                }
            };
            if (Scripted()) {
                launchForShapes(std::true_type{});
            } else {
                launchForShapes(std::false_type{});
            }
        }
        if (sharesResults) {
            ShareCandidateResultsKernel<<<(slotCount - 1u) / GenerationBlockSize + 1u, GenerationBlockSize>>>(
                    alikeWords.Get() + 2u * static_cast<std::size_t>(slotCount), eventCounts.Get(), slotCount, firstCandidateId, evaluationTickCount,
                    candidateBestSamples.Get(), statuses.Get(),
                    configuration.evaluator.kind == CudaSearchEvaluatorKind::FinishTime ? finishRefinements.Get() : nullptr,
                    MoreRowWords() != 0u ? temporalHistories.Get() + (TemporalWords() - MoreRowWords()) : nullptr, MoreRowWords(), TemporalStride());
        }
#if defined(CORE_SAYS_SAMPLES)
        if (std::getenv("FOREVERVALIDATOR_CORE_SAMPLES")) for (std::uint32_t i = 0u; i <= slotCount; ++i) {
            const DeviceSample &x = candidateBestSamples.Get()[i];
            std::fprintf(stderr, "S %u %d %.17g %.17g %u %llu\n", i, int(x.valid), x.score, x.timeMs, x.evaluationTick, (unsigned long long)x.logicalOrder);
        }
#endif
        } else {
            cudaEventRecord(mutationsGenerated.Get());
            cudaEventRecord(simulationFinished.Get());
        }
        cudaEventRecord(finishRefined.Get());
        if (fresh && slotCount > candidateCount) {
            // What was run ahead: its facts first, and the batch's best only
            // if there is one to look for.
            TellSearchSlotsKernel<<<(slotCount - 1u) / GenerationBlockSize + 1u, GenerationBlockSize>>>(
                    candidateBestSamples.Get(), mutationCounts.Get(), statuses.Get(), activeCandidates.Get(), slotCount,
                    MaximizesScore(configuration.evaluator.kind, configuration.evaluator.optionFlags),
                    configuration.evaluator.kind == CudaSearchEvaluatorKind::Scripted, MoreRows(), aheadFacts.Get());
            cudaEventRecord(finished.Get());
            while ((error = cudaEventQuery(finished.Get())) == cudaErrorNotReady) {
                cancelRequested();
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ahead.facts.resize(slotCount);
            if (error == cudaSuccess) error = cudaMemcpy(ahead.facts.data(), aheadFacts.Get(), slotCount * sizeof(std::uint32_t), cudaMemcpyDeviceToHost);
            if (error != cudaSuccess) {
                result.status = CudaSearchStatus::DeviceFailure;
                result.diagnostic = CudaFailure("synchronizing CUDA search batch", error);
                return result;
            }
            result.deviceToHostBytes += slotCount * sizeof(std::uint32_t);
            std::uint32_t seen = 0u, own = 0u;
            for (std::uint32_t slot = 0u; slot < slotCount; ++slot) {
                seen |= ahead.facts[slot];
                if (slot < candidateCount) own |= ahead.facts[slot];
            }
            if (!cancelled && (seen & SlotNeedsScriptMemory) != 0u) {
                result.status = CudaSearchStatus::ScriptMemoryExceeded;
                return result;
            }
            if (!cancelled && (own & SlotFailed) != 0u) {
                result.status = CudaSearchStatus::AheadFailed;
                return result;
            }
            if (!cancelled) {
                ahead.first = firstCandidateId;
                ahead.slots = slotCount;
                if (unchanged()) {
                    float milliseconds = 0.0f;
                    cudaEventElapsedTime(&milliseconds, started.Get(), finished.Get());
                    result.kernelMilliseconds = milliseconds;
                    cudaEventElapsedTime(&milliseconds, started.Get(), mutationsGenerated.Get());
                    result.mutationKernelMilliseconds = milliseconds;
                    cudaEventElapsedTime(&milliseconds, mutationsGenerated.Get(), simulationFinished.Get());
                    result.simulationKernelMilliseconds = milliseconds;
                    cudaEventElapsedTime(&milliseconds, simulationFinished.Get(), finishRefined.Get());
                    result.finishRefinementKernelMilliseconds = milliseconds;
                    simulationSlices.Finish();
                    MeasurePieces();
                    result.simulationLaunches = simulationSlices.Launches();
                    result.longestLaunchMilliseconds = std::max({inputLaunches.LongestMilliseconds(), simulationSlices.LongestMilliseconds(), LongestFilling()});
                    return result;
                }
            }
        }
        const bool maximize = MaximizesScore(
                configuration.evaluator.kind,
                configuration.evaluator.optionFlags);
        cudaMemsetAsync(batchTally.Get(), 0, sizeof(DeviceBatchTally));
        TallySearchBatchKernel
                <<<(candidateCount - 1u) / GenerationBlockSize + 1u,
                   GenerationBlockSize>>>(
                candidateBestSamples.Get() + firstSlot, mutationCounts.Get() + firstSlot,
                statuses.Get() + firstSlot, activeCandidates.Get() + firstSlot,
                candidateCount, maximize,
                configuration.evaluator.kind ==
                        CudaSearchEvaluatorKind::Scripted,
                configuration.orderedAdmission && !baseline,
                MoreRows(),
                batchTally.Get());
        if (configuration.orderedAdmission && !baseline) {
            SelectOrderedWinnerKernel<<<1u, 1u>>>(
                    candidateBestSamples.Get() + firstSlot, candidateCount,
                    batchTally.Get(), reducedBest.Get());
            error = cudaGetLastError();
        } else if (configuration.evaluator.kind ==
            CudaSearchEvaluatorKind::Scripted) {
            SelectScriptedWinnerKernel<<<1u, DominanceChunk>>>(
                    candidateBestSamples.Get() + firstSlot, candidateCount, MoreRows(),
                    batchTally.Get(), reducedBest.Get());
            error = cudaGetLastError();
        } else {
            FindChunkBestsKernel
                    <<<(candidateCount - 1u) / ChunkSize + 1u, ChunkSize>>>(
                    candidateBestSamples.Get() + firstSlot, candidateCount,
                    batchTally.Get(), maximize, chunkBests.Get());
            SelectWinnerKernel<<<1u, ChunkSize>>>(
                    candidateBestSamples.Get() + firstSlot, candidateCount,
                    chunkBests.Get(), maximize, batchTally.Get(),
                    reducedBest.Get());
            error = cudaGetLastError();
        }
        if (error != cudaSuccess) {
            result.status = CudaSearchStatus::DeviceFailure;
            result.diagnostic =
                    CudaFailure("launching CUDA winner reduction", error);
            return result;
        }
        cudaEventRecord(winnerReduced.Get());
        SlicedLaunch captureSlices;
        captureSlices.mostStalls = 4u * timelineTickCount + 1000u;
        if (configuration.captureBestState || !configuration.scoringReadFields.empty()) {
            const auto launchCapture = [&](bool resumed,
                                           const SliceLimits &limits,
                                           std::uint32_t *running) {
                const auto unscripted = &CaptureSearchWinnerStateKernel<false>;
                const auto capture = Scripted()
                        ? CudaScriptKernelAs<
                                  std::remove_const_t<decltype(unscripted)>>(
                                  CudaScriptWinnerKernel())
                        : unscripted;
                capture<<<1u, 1u>>>(
                        configuration.deviceScene,
                        configuration.deviceStaticConfiguration,
                        branchState.Get(),
                        mutableBoundaryControls.Get(),
                        baselineTicks.Get(),
                        reducedBest.Get(),
                        configuration.evaluator.kind ==
                                        CudaSearchEvaluatorKind::FinishTime
                                ? finishRefinements.Get()
                                : nullptr,
                        configuration.tickDurationMs,
                        configuration.prestartDurationMs,
                        configuration.branchTimeMs,
                        mutableFromTimeMs,
                        configuration.evaluationStartTimeMs,
                        static_cast<std::uint32_t>(
                                configuration.maximumEventCount),
                        baselineInputs.Get(),
                        static_cast<std::uint32_t>(
                                configuration.baselineInputs.size()),
                        candidateEvents.Get(),
                        candidateInputValues.Get(),
                        compactInputOffsets.Get(),
                        compactInputCount,
                        compactRandomSteeringPipeline,
                        compactEditPipeline,
                        sparseMutationPipeline,
                        CandidateEdits(slotCount),
                        SparseCandidateEvents(slotCount),
                        slotCount,
                        eventCounts.Get(),
                        statuses.Get(),
                        collisionScratch.Get(),
                        shapeCollisionScratch.Get(),
                        shapeWorldScratch.Get(),
                        movingBoundsScratch.Get(),
                        surfaceHitScratch.Get(),
                        meshRangeScratch.Get(),
                        meshCellScratch.Get(),
                        responseOrderScratch.Get(),
                        scratchLanes,
                        collisionShapeCount,
                        capturedWinnerState.Get(),
                        scoringReadFields.Get(),
                        static_cast<std::uint32_t>(configuration.scoringReadFields.size()),
                        scoringReadings.Get(),
                        resumed,
                        limits,
                        running,
                        captureResume.Get(),
                        ScriptLaunch());
                return cudaGetLastError();
            };
            // (the winner's whole run, whether or not the search stops)
            error = Sliced()
                    ? captureSlices.Run(
                              Limits(1u), configuration.launchMilliseconds,
                              captureTimeScale, sliceRunning.Get(),
                              sliceRunningHost.Get(), launchCapture,
                              [] { return false; })
                    : launchCapture(false, SliceLimits{}, nullptr);
            if (error != cudaSuccess) {
                result.status = CudaSearchStatus::DeviceFailure;
                result.diagnostic = CudaFailure(
                        "running CUDA winner capture", error);
                return result;
            }
        }
        cudaEventRecord(winnerStateCaptured.Get());
        FinalizeSearchBatchKernel<<<1u, 1u>>>(
                reducedBest.Get(),
                capturedWinnerState.Get(),
                candidateBestSamples.Get(),
                baselineInputs.Get(),
                static_cast<std::uint32_t>(
                        configuration.baselineInputs.size()),
                candidateEvents.Get(),
                candidateInputValues.Get(),
                compactInputOffsets.Get(),
                compactInputCount,
                compactRandomSteeringPipeline,
                compactEditPipeline,
                sparseMutationPipeline,
                CandidateEdits(slotCount),
                SparseCandidateEvents(slotCount),
                eventCounts.Get(),
                mutationCounts.Get(),
                statuses.Get() + firstSlot,
                batchTally.Get(),
                candidateCount,
                slotCount,
                static_cast<std::uint32_t>(
                        configuration.maximumEventCount),
                evaluationTickCount,
                baseline,
                configuration.orderedAdmission,
                configuration.captureBestState,
                globalBestSample.Get(),
                globalBestState.Get(),
                globalBestInputs.Get(),
                globalBestEventCount.Get(),
                globalBestMutationCount.Get(),
                summary.Get());
        error = cudaGetLastError();
        if (error != cudaSuccess) {
            result.status = CudaSearchStatus::DeviceFailure;
            result.diagnostic =
                    CudaFailure("launching CUDA search kernels", error);
            return result;
        }
        cudaEventRecord(finished.Get());
        while ((error = cudaEventQuery(finished.Get())) ==
               cudaErrorNotReady) {
            cancelRequested();
            std::this_thread::sleep_for(
                    std::chrono::milliseconds(1));
        }
        if (error != cudaSuccess) {
            result.status = CudaSearchStatus::DeviceFailure;
            result.diagnostic =
                    CudaFailure("synchronizing CUDA search batch", error);
            return result;
        }
        float milliseconds = 0.0f;
        cudaEventElapsedTime(&milliseconds, started.Get(), finished.Get());
        result.kernelMilliseconds = milliseconds;
        cudaEventElapsedTime(
                &milliseconds, started.Get(), winnerInitialized.Get());
        result.scoreInitializationKernelMilliseconds = milliseconds;
        cudaEventElapsedTime(
                &milliseconds,
                winnerInitialized.Get(),
                mutationsGenerated.Get());
        result.mutationKernelMilliseconds = milliseconds;
        cudaEventElapsedTime(
                &milliseconds,
                mutationsGenerated.Get(),
                simulationFinished.Get());
        result.simulationKernelMilliseconds = milliseconds;
        cudaEventElapsedTime(
                &milliseconds,
                simulationFinished.Get(),
                finishRefined.Get());
        result.finishRefinementKernelMilliseconds = milliseconds;
        cudaEventElapsedTime(
                &milliseconds,
                finishRefined.Get(),
                finished.Get());
        result.winnerKernelMilliseconds = milliseconds;
        cudaEventElapsedTime(
                &milliseconds,
                finishRefined.Get(),
                winnerReduced.Get());
        result.winnerReductionKernelMilliseconds = milliseconds;
        cudaEventElapsedTime(
                &milliseconds,
                winnerReduced.Get(),
                winnerStateCaptured.Get());
        result.winnerStateCaptureKernelMilliseconds = milliseconds;
        cudaEventElapsedTime(
                &milliseconds,
                winnerStateCaptured.Get(),
                finished.Get());
        result.finalizationKernelMilliseconds = milliseconds;
        simulationSlices.Finish();
        captureSlices.Finish();
        if (fresh) MeasurePieces();
        result.simulationLaunches =
                Sliced() ? simulationSlices.Launches() : 1u;
        result.longestLaunchMilliseconds = std::max(
                {fresh ? inputLaunches.LongestMilliseconds() : 0.0,
                 Sliced() ? simulationSlices.LongestMilliseconds()
                          : result.simulationKernelMilliseconds,
                 LongestFilling(),
                 result.winnerReductionKernelMilliseconds,
                 Sliced() ? captureSlices.LongestMilliseconds()
                          : result.winnerStateCaptureKernelMilliseconds,
                 result.finalizationKernelMilliseconds});
        result.simulationThreadsPerBlock = SimulationBlockSize;
        result.simulationRegistersPerThread =
                simulationMetrics->registersPerThread;
        result.simulationLocalBytesPerThread =
                simulationMetrics->localBytesPerThread;
        result.simulationActiveBlocksPerMultiprocessor =
                simulationMetrics->activeBlocksPerMultiprocessor;
        result.simulationTheoreticalOccupancy =
                simulationMetrics->theoreticalOccupancy;

        DeviceBatchSummary hostSummary;
        error = cudaMemcpy(
                &hostSummary, summary.Get(), sizeof(hostSummary),
                cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) {
            result.status = CudaSearchStatus::DeviceFailure;
            result.diagnostic =
                    CudaFailure("copying CUDA search summary", error);
            return result;
        }
        result.deviceToHostBytes += sizeof(hostSummary);
        // (a GPU the driver reset may answer with anything)
        if (static_cast<std::uint32_t>(hostSummary.status) >
                    static_cast<std::uint32_t>(
                            CudaSearchStatus::ScriptMemoryExceeded) ||
            hostSummary.admittedCandidateCount == 0u ||
            hostSummary.admittedCandidateCount > candidateCount ||
            hostSummary.evaluatedCandidateCount > candidateCount ||
            hostSummary.globalEventCount > configuration.maximumEventCount) {
            result.status = CudaSearchStatus::DeviceFailure;
            result.diagnostic =
                    "the GPU's batch result is invalid (status " +
                    std::to_string(static_cast<std::uint32_t>(
                            hostSummary.status)) +
                    "): its driver probably reset it";
            return result;
        }
        result.status = hostSummary.status;
        result.admittedCandidateCount = hostSummary.admittedCandidateCount;
        result.evaluatedCandidateCount =
                hostSummary.evaluatedCandidateCount;
        result.evaluatorCalls = hostSummary.evaluatorCalls;
        result.totalMutationCount =
                hostSummary.totalMutationCount;
        result.mutationImprovementCount =
                baseline ? 0u
                         : hostSummary.mutationImprovementCount;
        result.bestChanged = hostSummary.bestChanged;
        if (hostSummary.bestValid) {
            result.best.valid = true;
            result.best.mutation = hostSummary.bestMutation;
            result.best.stateCaptured = configuration.captureBestState;
            result.best.candidateId = hostSummary.bestCandidateId;
            result.best.mutationCount =
                    hostSummary.bestMutationCount;
            DeviceSample bestSample;
            error = cudaMemcpy(
                    &bestSample, globalBestSample.Get(),
                    sizeof(bestSample), cudaMemcpyDeviceToHost);
            if (error == cudaSuccess && MoreRowWords() != 0u) {
                if (hostSummary.bestChanged) {
                    error = cudaMemcpy(globalBestRows.Get(), MoreRows().Of(bestSample), globalBestRows.Bytes(), cudaMemcpyDeviceToDevice);
                }
                result.best.moreRows.resize(MoreRowWords());
                if (error == cudaSuccess) {
                    error = cudaMemcpy(result.best.moreRows.data(), globalBestRows.Get(), globalBestRows.Bytes(), cudaMemcpyDeviceToHost);
                }
                result.deviceToHostBytes += globalBestRows.Bytes();
            }
            if (configuration.captureBestState) {
                result.best.state = std::make_shared<CudaCandidateState>();
            }
            if (error == cudaSuccess && configuration.captureBestState) {
                error = cudaMemcpy(
                        result.best.state.get(), globalBestState.Get(),
                        sizeof(CudaCandidateState),
                        cudaMemcpyDeviceToHost);
            }
            if (error != cudaSuccess) {
                result.status = CudaSearchStatus::DeviceFailure;
                result.diagnostic =
                        CudaFailure("copying CUDA winning state", error);
                return result;
            }
            if (bestSample.scriptedObjectiveCount >
                configuration.evaluator.scriptedObjectiveCount) {
                result.status = CudaSearchStatus::DeviceFailure;
                result.diagnostic =
                        "the GPU's best result is invalid (" +
                        std::to_string(bestSample.scriptedObjectiveCount) +
                        " objectives): its driver probably reset it";
                return result;
            }
            if (hostSummary.bestChanged &&
                result.status == CudaSearchStatus::Success &&
                !configuration.scoringReadFields.empty()) {
                result.best.scoringReadings.resize(configuration.scoringReadFields.size());
                error = cudaMemcpy(
                        result.best.scoringReadings.data(), scoringReadings.Get(),
                        scoringReadings.Bytes(), cudaMemcpyDeviceToHost);
                if (error != cudaSuccess) {
                    result.status = CudaSearchStatus::DeviceFailure;
                    result.diagnostic = CudaFailure("copying CUDA scoring fields", error);
                    return result;
                }
                result.deviceToHostBytes += scoringReadings.Bytes();
            }
            if (Scripted() && configuration.captureBestState) {
                if (hostSummary.bestChanged &&
                    result.status == CudaSearchStatus::Success) {
                    const CudaRaceScriptPlaces places = ScriptPlaces();
                    std::vector<std::uint32_t> words(
                            CudaRaceScriptPlaces::Memory + places.memoryWords);
                    error = cudaMemcpy(
                            words.data(),
                            scriptWords.Get() +
                                    static_cast<std::size_t>(
                                            bestSample.candidateSlot) *
                                            places.words,
                            words.size() * sizeof(std::uint32_t),
                            cudaMemcpyDeviceToHost);
                    if (error != cudaSuccess) {
                        result.status = CudaSearchStatus::DeviceFailure;
                        result.diagnostic = CudaFailure(
                                "copying the CUDA winner's scripts", error);
                        return result;
                    }
                    result.deviceToHostBytes +=
                            words.size() * sizeof(std::uint32_t);
                    globalBestScripts = UnpackCudaCandidateScripts(words);
                }
                result.best.scripts = globalBestScripts;
            }
            result.best.score = bestSample.score;
            result.best.evaluationTick = bestSample.evaluationTick;
            result.best.timeMs = bestSample.timeMs;
            result.best.detail0 = bestSample.detail0;
            result.best.detail1 = bestSample.detail1;
            result.best.scriptedObjectiveCount =
                    bestSample.scriptedObjectiveCount;
            for (std::uint32_t i = 0u;
                 i < scripted_lines::InSample(bestSample.scriptedObjectiveCount); ++i) {
                result.best.objectiveScores[i] =
                        bestSample.objectiveScores[i];
                result.best.metricValues[i] =
                        bestSample.metricValues[i];
            }
            result.best.inputs = immutableInputPrefix;
            const std::size_t suffixOffset =
                    result.best.inputs.size();
            result.best.inputs.resize(
                    suffixOffset + hostSummary.globalEventCount);
            if (hostSummary.globalEventCount != 0u) {
                error = cudaMemcpy(
                        result.best.inputs.data() + suffixOffset,
                        globalBestInputs.Get(),
                        hostSummary.globalEventCount *
                                sizeof(CudaSearchInputEvent),
                        cudaMemcpyDeviceToHost);
                if (error != cudaSuccess) {
                    result.status = CudaSearchStatus::DeviceFailure;
                    result.diagnostic =
                            CudaFailure(
                                    "copying CUDA winning inputs", error);
                    return result;
                }
                for (std::size_t index = suffixOffset;
                     index < result.best.inputs.size(); ++index) {
                    result.best.inputs[index] =
                            cuda_search_detail::AbsoluteSuffixEvent(
                                    result.best.inputs[index],
                                    mutableFromTimeMs);
                }
            }
            result.best.inputs.reserve(
                    result.best.inputs.size() +
                    immutableInputTail.size());
            for (CudaSearchInputEvent input : immutableInputTail) {
                result.best.inputs.push_back(
                        cuda_search_detail::AbsoluteSuffixEvent(
                                input, mutableFromTimeMs));
            }
            result.deviceToHostBytes += sizeof(bestSample) +
                    (configuration.captureBestState
                             ? sizeof(CudaCandidateState) : 0u) +
                    hostSummary.globalEventCount *
                            sizeof(CudaSearchInputEvent);
        }
        if (baseline && result.status == CudaSearchStatus::Success) {
            baselineEvaluated = true;
        }
        if (result.status == CudaSearchStatus::Success) {
            knownBest = result.best;
            knownBest->scoringReadings.clear();
        } else {
            knownBest.reset();
        }
        if (recording && result.status == CudaSearchStatus::Success) {
            error = CountSnapshots();
            if (error != cudaSuccess) {
                result.status = CudaSearchStatus::DeviceFailure;
                result.diagnostic =
                        CudaFailure("reading the CUDA baseline", error);
            }
        }
        if (result.status != CudaSearchStatus::Success &&
            result.diagnostic.empty()) {
            result.diagnostic =
                    std::string("CUDA search batch status: ") +
                    CudaSearchStatusName(result.status);
        }
        return result;
    }
};

CudaSearchExecutor::CudaSearchExecutor(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
CudaSearchExecutor::~CudaSearchExecutor() = default;
CudaSearchExecutor::CudaSearchExecutor(CudaSearchExecutor &&) noexcept =
        default;
CudaSearchExecutor &CudaSearchExecutor::operator=(
        CudaSearchExecutor &&) noexcept = default;

std::unique_ptr<CudaSearchExecutor> CudaSearchExecutor::Create(
        const CudaSearchExecutorConfiguration &configuration,
        std::string *diagnostic,
        std::unique_ptr<CudaSearchExecutor> previous) noexcept {
    try {
        ReusedDeviceMemory reused;
        double simulationTimeScale = 1.0;
        double captureTimeScale = 1.0;
        if (previous && previous->impl_) {
            // The learnt lengths of the launches go on, whatever they run.
            if (previous->impl_->configuration.launchMilliseconds ==
                configuration.launchMilliseconds) {
                simulationTimeScale = previous->impl_->simulationTimeScale;
                captureTimeScale = previous->impl_->captureTimeScale;
            }
            // (nothing may still write to memory that is given on)
            reused.Collect(FOREVERVALIDATOR_SEARCH_REUSES_MEMORY != 0 &&
                           cudaDeviceSynchronize() == cudaSuccess);
        }
        previous.reset();
        reused.Collect(false);
        if (configuration.deviceScene == nullptr ||
            configuration.deviceStaticConfiguration == nullptr ||
            configuration.maximumBatchSize == 0u ||
            configuration.tickDurationMs == 0u ||
            configuration.maximumEventCount <
                    configuration.baselineInputs.size() ||
            configuration.maximumEventCount > UINT32_MAX ||
            configuration.baselineTicks.empty() ||
            configuration.scoringReadFields.size() > 64u ||
            configuration.modifiers.empty() ||
            configuration.branchTimeMs < 0 ||
            configuration.branchTimeMs >
                    INT32_MAX - configuration.tickDurationMs ||
            configuration.evaluationStartTimeMs <
                    configuration.branchTimeMs +
                            configuration.tickDurationMs ||
            configuration.evaluationEndTimeMs <
                    configuration.evaluationStartTimeMs ||
            (configuration.incumbent &&
             configuration.incumbent->evaluationTick >=
                     static_cast<std::uint64_t>(
                             configuration.evaluationEndTimeMs -
                             configuration.evaluationStartTimeMs) /
                                     configuration.tickDurationMs +
                             1u)) {
            if (diagnostic != nullptr) {
                *diagnostic = "invalid CUDA search executor configuration";
            }
            return {};
        }
        const std::uint64_t evaluationTicks =
                static_cast<std::uint64_t>(
                        configuration.evaluationEndTimeMs -
                        configuration.evaluationStartTimeMs) /
                        configuration.tickDurationMs +
                1u;
        if (evaluationTicks == 0u ||
            evaluationTicks > UINT32_MAX) {
            if (diagnostic != nullptr) {
                *diagnostic = "CUDA evaluation timeline is too large";
            }
            return {};
        }
        CudaPackedStaticConfigurationHeader packedConfiguration{};
        const cudaError_t configurationCopyError = cudaMemcpy(
                &packedConfiguration,
                configuration.deviceStaticConfiguration,
                sizeof(packedConfiguration),
                cudaMemcpyDeviceToHost);
        if (configurationCopyError != cudaSuccess ||
            packedConfiguration.magic !=
                    CudaPackedStaticConfigurationHeader::Magic ||
            packedConfiguration.schemaVersion !=
                    CudaPackedStaticConfigurationHeader::
                            SchemaVersion) {
            if (diagnostic != nullptr) {
                *diagnostic = configurationCopyError != cudaSuccess
                        ? CudaFailure(
                                  "reading CUDA static configuration",
                                  configurationCopyError)
                        : "invalid CUDA static configuration header";
            }
            return {};
        }
        // The search kernels trust the shapes to be traversal ordered
        // spheres and ellipsoids, of every car that can be in the race.
        bool eightOrderedEllipsoids = true;
        bool gearedDrive = true;
        std::uint32_t collisionShapeCount = 0u;
        const std::uint32_t carCount =
                std::max(packedConfiguration.raceClips.carCount, 1u);
        for (std::uint32_t car = 0u; car < carCount; ++car) {
            const std::byte *const deviceCar =
                    static_cast<const std::byte *>(
                            configuration.deviceStaticConfiguration) +
                    car * sizeof(CudaPackedStaticConfigurationHeader);
            CudaPackedStaticConfigurationHeader carConfiguration =
                    packedConfiguration;
            cudaError_t shapesCopyError = car == 0u
                    ? cudaSuccess
                    : cudaMemcpy(&carConfiguration, deviceCar,
                                 sizeof(carConfiguration),
                                 cudaMemcpyDeviceToHost);
            std::vector<CudaVehicleCollisionShape> collisionShapes(
                    shapesCopyError == cudaSuccess
                            ? carConfiguration.collisionShapes.count
                            : 0u);
            if (!collisionShapes.empty()) {
                shapesCopyError = cudaMemcpy(
                        collisionShapes.data(),
                        deviceCar + carConfiguration.collisionShapes.offset,
                        collisionShapes.size() *
                                sizeof(CudaVehicleCollisionShape),
                        cudaMemcpyDeviceToHost);
            }
            if (shapesCopyError != cudaSuccess) {
                if (diagnostic != nullptr) {
                    *diagnostic = CudaFailure(
                            "reading CUDA vehicle collision shapes",
                            shapesCopyError);
                }
                return {};
            }
            eightOrderedEllipsoids =
                    eightOrderedEllipsoids && collisionShapes.size() == 8u;
            for (std::uint32_t index = 0u;
                 index < collisionShapes.size(); ++index) {
                const std::uint32_t type = collisionShapes[index].surfaceType;
                const bool ellipsoid =
                        type == static_cast<std::uint32_t>(
                                        GmSurf::EGmSurfType::Ellipsoid);
                if (collisionShapes[index].traversalOrder != index ||
                    (!ellipsoid &&
                     type != static_cast<std::uint32_t>(
                                     GmSurf::EGmSurfType::Sphere))) {
                    if (diagnostic != nullptr) {
                        *diagnostic =
                                "CUDA search supports cars made of spheres "
                                "and ellipsoids";
                    }
                    return {};
                }
                eightOrderedEllipsoids = eightOrderedEllipsoids && ellipsoid;
            }
            collisionShapeCount =
                    std::max(collisionShapeCount,
                             carConfiguration.collisionShapes.count);
            gearedDrive = gearedDrive &&
                    carConfiguration.tuning.handlingModel ==
                            static_cast<std::uint32_t>(
                                    CSceneVehicleCarHandlingModel_GearedDrive);
        }
        const std::int64_t mutableFromTimeMs =
                configuration.branchTimeMs +
                configuration.tickDurationMs;
        cuda_search_detail::SearchInputPartition inputPartition;
        if (!cuda_search_detail::PartitionSearchInputs(
                    configuration.baselineInputs,
                    configuration.branchTimeMs,
                    mutableFromTimeMs,
                    &inputPartition)) {
            if (diagnostic != nullptr) {
                *diagnostic =
                        "CUDA search inputs cannot be partitioned at the mutable boundary";
            }
            return {};
        }
        CudaSearchExecutorConfiguration preparedConfiguration =
                configuration;
        if (!preparedConfiguration.mutationSegments.empty()) {
            if (configuration.tickDurationMs < 3u ||
                configuration.changedSegmentCount == 0u ||
                configuration.changedSegmentCount > configuration.mutationSegments.size()) {
                if (diagnostic) *diagnostic = "CUDA mutation segment count or tick duration is invalid";
                return {};
            }
            std::int64_t previousEnd = mutableFromTimeMs - 1;
            for (auto &segment : preparedConfiguration.mutationSegments) {
                if (segment.minimumTimeMs <= previousEnd ||
                    segment.maximumTimeMs < segment.minimumTimeMs ||
                    segment.maximumTimeMs > INT32_MAX - configuration.tickDurationMs ||
                    segment.minimumTimeMs % configuration.tickDurationMs != 0 ||
                    segment.maximumTimeMs % configuration.tickDurationMs != 0) {
                    if (diagnostic) *diagnostic = "CUDA mutation segments must be ordered, disjoint, mutable tick ranges";
                    return {};
                }
                previousEnd = segment.maximumTimeMs;
                segment.minimumTimeMs -= mutableFromTimeMs;
                segment.maximumTimeMs -= mutableFromTimeMs;
            }
        }
        preparedConfiguration.baselineInputs =
                inputPartition.mutableSuffix;
        preparedConfiguration.maximumEventCount -=
                inputPartition.immutablePrefix.size();
        for (CudaSearchModifierConfiguration &modifier :
             preparedConfiguration.modifiers) {
            if (modifier.window.maximumTimeMs < mutableFromTimeMs) {
                if (diagnostic != nullptr) {
                    *diagnostic =
                            "CUDA modifier window does not intersect the mutable suffix";
                }
                return {};
            }
            modifier.window.minimumTimeMs =
                    std::max(
                            modifier.window.minimumTimeMs,
                            mutableFromTimeMs) -
                    mutableFromTimeMs;
            modifier.window.maximumTimeMs -= mutableFromTimeMs;
        }
        std::vector<CudaSearchInputEvent> immutableInputTail;
        const bool windowLocalMutation =
                !preparedConfiguration.
                         useLegacyMutationPipelineForTesting;
        if (windowLocalMutation) {
            const std::int64_t evaluationEndRelativeMs =
                    preparedConfiguration.evaluationEndTimeMs -
                    mutableFromTimeMs;
            std::int64_t materializationEndTimeMs =
                    evaluationEndRelativeMs;
            for (const CudaSearchModifierConfiguration &modifier :
                 preparedConfiguration.modifiers) {
                materializationEndTimeMs = std::max(
                        materializationEndTimeMs,
                        modifier.window.maximumTimeMs);
            }
            for (const auto &segment : preparedConfiguration.mutationSegments) {
                materializationEndTimeMs = std::max(
                        materializationEndTimeMs,
                        segment.maximumTimeMs + configuration.tickDurationMs);
            }
            cuda_search_detail::SearchInputWindow inputWindow;
            if (!cuda_search_detail::PartitionSearchInputWindow(
                        preparedConfiguration.baselineInputs,
                        materializationEndTimeMs,
                        &inputWindow) ||
                inputWindow.immutableTail.size() >
                        preparedConfiguration.maximumEventCount) {
                if (diagnostic != nullptr) {
                    *diagnostic =
                            "CUDA search inputs cannot be partitioned at the materialization horizon";
                }
                return {};
            }
            preparedConfiguration.maximumEventCount -=
                    inputWindow.immutableTail.size();
            preparedConfiguration.baselineInputs =
                    std::move(inputWindow.materialized);
            immutableInputTail =
                    std::move(inputWindow.immutableTail);
        }
        const std::uint64_t candidateEvents =
                static_cast<std::uint64_t>(
                        preparedConfiguration.maximumBatchSize) *
                preparedConfiguration.maximumEventCount;
        const std::uint64_t winnerSampleCount =
                1u + static_cast<std::uint64_t>(
                             preparedConfiguration.maximumBatchSize);
        const std::uint64_t collisionCount =
                static_cast<std::uint64_t>(
                        preparedConfiguration.maximumBatchSize) *
                cuda::collision::CollisionCapacity;
        const std::uint64_t shapeCollisionCount =
                static_cast<std::uint64_t>(
                        preparedConfiguration.maximumBatchSize) *
                cuda::collision::ShapeCollisionCapacity;
        const std::uint64_t collisionTileStride =
                (static_cast<std::uint64_t>(
                         preparedConfiguration.maximumBatchSize) +
                 cuda::collision::CudaCollisionSearchTileWidth - 1u) /
                cuda::collision::CudaCollisionSearchTileWidth;
        const std::uint64_t collisionTileCount =
                collisionTileStride *
                cuda::collision::CollisionCapacity;
        const std::uint64_t shapeCollisionTileCount =
                collisionTileStride *
                cuda::collision::ShapeCollisionCapacity;
        const std::uint64_t shapeQueryCount =
                static_cast<std::uint64_t>(
                        preparedConfiguration.maximumBatchSize) *
                collisionShapeCount;
        const std::uint64_t surfaceHitCount =
                static_cast<std::uint64_t>(
                        preparedConfiguration.maximumBatchSize) *
                cuda::collision::SurfaceHitCapacity;
        const std::uint64_t meshRangeCount =
                surfaceHitCount;
        const std::uint64_t meshCellCount =
                static_cast<std::uint64_t>(
                        preparedConfiguration.maximumBatchSize) *
                cuda::collision::NearCellStorageWords;
        if (candidateEvents >
                    std::numeric_limits<std::size_t>::max() ||
            winnerSampleCount >
                    std::numeric_limits<std::size_t>::max() ||
            collisionCount >
                    std::numeric_limits<std::size_t>::max() ||
            shapeCollisionCount >
                    std::numeric_limits<std::size_t>::max() ||
            collisionTileCount >
                    std::numeric_limits<std::size_t>::max() ||
            shapeCollisionTileCount >
                    std::numeric_limits<std::size_t>::max() ||
            shapeQueryCount >
                    std::numeric_limits<std::size_t>::max() ||
            surfaceHitCount >
                    std::numeric_limits<std::size_t>::max() ||
            meshRangeCount >
                    std::numeric_limits<std::size_t>::max() ||
            meshCellCount >
                    std::numeric_limits<std::size_t>::max()) {
            if (diagnostic != nullptr) {
                *diagnostic = "CUDA search buffer dimensions overflow";
            }
            return {};
        }

        auto impl = std::make_unique<Impl>();
        impl->configuration = preparedConfiguration;
        impl->askedBatchSize = preparedConfiguration.maximumBatchSize;
        impl->simulationTimeScale = simulationTimeScale;
        impl->captureTimeScale = captureTimeScale;
        // A kernel of its own only where it pays: the geared drive with
        // water is a third faster than the generic kernel on full GPUs; dry,
        // it is within 1% of it.
        impl->handlingSpecialization =
                gearedDrive && packedConfiguration.water.present &&
                                !configuration.scripts.has_value()
                ? CudaHandlingSpecialization::GearedDriveWater
                : CudaHandlingSpecialization::Generic;
        impl->eightOrderedEllipsoids = eightOrderedEllipsoids;
#if FOREVERVALIDATOR_SEARCH_CORE
        impl->gearedDrive = gearedDrive;
#endif
        impl->immutableInputPrefix =
                std::move(inputPartition.immutablePrefix);
        impl->immutableInputTail =
                std::move(immutableInputTail);
        impl->mutableFromTimeMs = mutableFromTimeMs;
        impl->timelineTickCount = static_cast<std::uint32_t>(
                preparedConfiguration.baselineTicks.size());
        impl->evaluationTickCount =
                static_cast<std::uint32_t>(evaluationTicks);
        impl->collisionShapeCount =
                collisionShapeCount;
        impl->baselineInputsCanonical = CanonicalBaselineInputs(
                preparedConfiguration.baselineInputs,
                0);
        if (!preparedConfiguration.mutationSegments.empty() &&
            !impl->baselineInputsCanonical) {
            if (diagnostic) *diagnostic = "CUDA segmented mutation requires canonical baseline inputs";
            return {};
        }
        impl->compactRandomSteeringPipeline =
                preparedConfiguration.mutationSegments.empty() &&
                !preparedConfiguration.useLegacyMutationPipelineForTesting &&
                impl->baselineInputsCanonical &&
                std::all_of(
                        preparedConfiguration.modifiers.begin(),
                        preparedConfiguration.modifiers.end(),
                        [&](const CudaSearchModifierConfiguration &modifier) {
                            return modifier.kind ==
                                           CudaSearchModifierKind::
                                                   RandomSteering &&
                                    modifier.window.minimumTimeMs >=
                                            0;
                        });
        std::vector<std::uint32_t> compactInputIndices;
        std::vector<std::uint32_t> compactInputOffsets;
        if (impl->compactRandomSteeringPipeline) {
            compactInputIndices.reserve(
                    preparedConfiguration.baselineInputs.size());
            compactInputOffsets.assign(
                    preparedConfiguration.baselineInputs.size(), UINT32_MAX);
            for (std::size_t inputIndex = 0u;
                 inputIndex < preparedConfiguration.baselineInputs.size();
                 ++inputIndex) {
                const CudaSearchInputEvent &input =
                        preparedConfiguration.baselineInputs[inputIndex];
                const bool selected =
                        input.action == 4u && input.valueKind == 2u &&
                        std::any_of(
                                preparedConfiguration.modifiers.begin(),
                                preparedConfiguration.modifiers.end(),
                                [&](const CudaSearchModifierConfiguration
                                            &modifier) {
                                    return input.timeMs >=
                                                    modifier.window.
                                                            minimumTimeMs &&
                                            input.timeMs <=
                                                    modifier.window.
                                                            maximumTimeMs;
                                });
                if (!selected) {
                    continue;
                }
                compactInputOffsets[inputIndex] =
                        static_cast<std::uint32_t>(
                                compactInputIndices.size());
                compactInputIndices.push_back(
                        static_cast<std::uint32_t>(inputIndex));
            }
        }
        impl->compactInputCount =
                static_cast<std::uint32_t>(
                        compactInputIndices.size());
        impl->sparseMutationPipeline =
                !preparedConfiguration.
                         useLegacyMutationPipelineForTesting &&
                impl->baselineInputsCanonical &&
                !impl->compactRandomSteeringPipeline;
        impl->compactEditPipeline =
                preparedConfiguration.mutationSegments.empty() &&
                !preparedConfiguration.
                         useLegacyMutationPipelineForTesting &&
                !impl->compactRandomSteeringPipeline &&
                !impl->sparseMutationPipeline;
        impl->directDeletionPipeline =
                impl->compactEditPipeline &&
                impl->baselineInputsCanonical &&
                preparedConfiguration.modifiers.size() == 1u &&
                preparedConfiguration.modifiers[0].kind ==
                        CudaSearchModifierKind::InputDeletion;
        impl->directExistingEventPipeline =
                impl->compactEditPipeline &&
                impl->baselineInputsCanonical &&
                preparedConfiguration.modifiers.size() == 1u &&
                preparedConfiguration.modifiers[0].kind ==
                        CudaSearchModifierKind::ExistingEvent &&
                preparedConfiguration.modifiers[0].
                                timeParameterMs == 0;
        impl->materializesCandidateEvents =
                preparedConfiguration.
                        useLegacyMutationPipelineForTesting ||
                (impl->compactEditPipeline &&
                 !impl->directDeletionPipeline &&
                 !impl->directExistingEventPipeline);
        impl->editCapacity = impl->compactEditPipeline
                ? CompactOutputEditCapacity(
                          preparedConfiguration)
                : 0u;
        // (what the passes can change at the most; each edit is one event's)
        impl->sparseEditCapacity = impl->sparseMutationPipeline
                ? SparseEditCapacity(preparedConfiguration)
                : 0u;
        impl->narrowReferences = impl->sparseMutationPipeline &&
                sparse_events::NarrowFits(preparedConfiguration.maximumEventCount, impl->sparseEditCapacity);
        impl->ShareMaking(preparedConfiguration.maximumEventCount);
        impl->eraseCapacity = impl->compactEditPipeline
                ? static_cast<std::uint32_t>(
                          preparedConfiguration.baselineInputs.size())
                : 0u;
        impl->packedEditStorage =
                impl->compactEditPipeline &&
                preparedConfiguration.maximumEventCount <=
                        UINT16_MAX &&
                std::all_of(
                        preparedConfiguration.baselineInputs.begin(),
                        preparedConfiguration.baselineInputs.end(),
                        [](const CudaSearchInputEvent &event) {
                            return event.action <= UINT16_MAX &&
                                    event.valueKind <= UINT8_MAX;
                        });
        impl->needsTemporaryEvents =
                impl->materializesCandidateEvents;
        impl->needsPassBaselineEvents =
                !impl->sparseMutationPipeline &&
                (!preparedConfiguration.mutationSegments.empty() ||
                 preparedConfiguration.useLegacyMutationPipelineForTesting ||
                 !impl->baselineInputsCanonical ||
                 std::any_of(
                        preparedConfiguration.modifiers.begin(),
                        preparedConfiguration.modifiers.end(),
                        [&](const CudaSearchModifierConfiguration &modifier) {
                            const bool heldInsertion =
                                    modifier.kind ==
                                            CudaSearchModifierKind::
                                                    InputInsertion &&
                                    ((modifier.steering.enabled != 0u &&
                                      modifier.steering.maximumHoldMs > 0) ||
                                     (modifier.accelerate.enabled != 0u &&
                                      modifier.accelerate.maximumHoldMs > 0) ||
                                     (modifier.brake.enabled != 0u &&
                                      modifier.brake.maximumHoldMs > 0));
                            return heldInsertion ||
                                    (modifier.kind == CudaSearchModifierKind::InputInsertion &&
                                     (modifier.optionFlags & 2u) != 0u) ||
                                    modifier.window.minimumTimeMs <
                                            0;
                        }));
        impl->needsEligibleIndices =
                impl->compactEditPipeline ||
                preparedConfiguration.useLegacyMutationPipelineForTesting ||
                std::any_of(
                        preparedConfiguration.modifiers.begin(),
                        preparedConfiguration.modifiers.end(),
                        [](const CudaSearchModifierConfiguration &modifier) {
                            return modifier.kind ==
                                            CudaSearchModifierKind::
                                                    ExistingEvent ||
                                    modifier.kind ==
                                            CudaSearchModifierKind::
                                                    InputInsertion ||
                                    modifier.kind ==
                                            CudaSearchModifierKind::
                                                    InputDeletion;
                        });
        std::vector<std::uint32_t> sharedEligibleIndices;
        if (impl->sparseMutationPipeline &&
            std::any_of(
                    preparedConfiguration.modifiers.begin(),
                    preparedConfiguration.modifiers.end(),
                    [](const CudaSearchModifierConfiguration &modifier) {
                        return modifier.kind ==
                                       CudaSearchModifierKind::ExistingEvent ||
                                modifier.kind ==
                                       CudaSearchModifierKind::InputDeletion;
                    })) {
            sharedEligibleIndices.reserve(
                    preparedConfiguration.baselineInputs.size());
            for (std::size_t inputIndex = 0u;
                 inputIndex < preparedConfiguration.baselineInputs.size();
                 ++inputIndex) {
                const CudaSearchInputEvent &event =
                        preparedConfiguration.baselineInputs[inputIndex];
                const bool eligible = std::any_of(
                        preparedConfiguration.modifiers.begin(),
                        preparedConfiguration.modifiers.end(),
                        [&](const CudaSearchModifierConfiguration &modifier) {
                            if (event.timeMs <
                                        modifier.window.minimumTimeMs ||
                                event.timeMs >
                                        modifier.window.maximumTimeMs) {
                                return false;
                            }
                            if (modifier.kind ==
                                CudaSearchModifierKind::ExistingEvent) {
                                return (event.action == 4u &&
                                        event.valueKind == 2u) ||
                                        ((modifier.optionFlags & 2u) != 0u &&
                                         (event.action == 1u ||
                                          event.action == 2u)) ||
                                        ((modifier.optionFlags & 4u) != 0u &&
                                         event.action == 3u);
                            }
                            if (modifier.kind ==
                                CudaSearchModifierKind::InputDeletion) {
                                return (modifier.steering.enabled != 0u &&
                                        modifier_ops::ActionInGroup(
                                                event.action, 0u)) ||
                                        (modifier.accelerate.enabled != 0u &&
                                         modifier_ops::ActionInGroup(
                                                 event.action, 1u)) ||
                                        (modifier.brake.enabled != 0u &&
                                         modifier_ops::ActionInGroup(
                                                 event.action, 2u));
                            }
                            return false;
                        });
                if (eligible) {
                    sharedEligibleIndices.push_back(
                            static_cast<std::uint32_t>(inputIndex));
                }
            }
        }
        impl->sharedEligibleCount =
                static_cast<std::uint32_t>(
                        sharedEligibleIndices.size());
        const std::size_t candidates =
                preparedConfiguration.maximumBatchSize;
        std::vector<std::uint32_t> scriptStart;
        if (impl->Scripted()) {
            // Most scripts use a fraction of what they may.
            constexpr std::uint32_t LeastMemory = 1024u;   // (the core has so much at hand: ScriptsAtHand)
            scriptStart = PackCudaCandidateScripts(
                    preparedConfiguration.branchScripts);
            impl->scriptMemoryWords = std::min(
                    std::max(LeastMemory,
                             2u * static_cast<std::uint32_t>(
                                          preparedConfiguration.branchScripts
                                                  .memory.size())),
                    preparedConfiguration.scripts->memoryWords);
        }
        const std::size_t eventSlots =
                static_cast<std::size_t>(candidateEvents);
        const std::size_t scratchSlots = static_cast<std::size_t>(impl->GenerationWorkers(preparedConfiguration.maximumBatchSize)) * preparedConfiguration.maximumEventCount;
        const std::size_t winnerSampleSlots =
                static_cast<std::size_t>(winnerSampleCount);
        // (the counts above are those of a lane for every candidate)
        if (!impl->LoadSimulationKernelMetrics(diagnostic)) {
            return {};
        }
#if FOREVERVALIDATOR_SEARCH_CORE
        {
            int device = 0;
            cudaDeviceProp properties{};
            if (cudaGetDevice(&device) == cudaSuccess &&
                cudaGetDeviceProperties(&properties, device) == cudaSuccess) {
                impl->PrepareCore(packedConfiguration, properties);
            }
        }
#endif
        impl->scratchLanes =
                impl->ScratchLanes(preparedConfiguration.maximumBatchSize);
        const std::size_t lanes = impl->scratchLanes;
        const std::size_t laneTiles =
                (lanes + cuda::collision::CudaCollisionSearchTileWidth - 1u) /
                cuda::collision::CudaCollisionSearchTileWidth;
        const std::size_t collisionSlots =
                lanes * cuda::collision::CollisionCapacity;
        const std::size_t collisionTileSlots =
                laneTiles * cuda::collision::CollisionCapacity;
        const std::size_t shapeCollisionTileSlots =
                laneTiles * cuda::collision::ShapeCollisionCapacity;
        const std::size_t shapeQuerySlots = lanes * collisionShapeCount;
        const std::size_t surfaceHitSlots =
                lanes * cuda::collision::SurfaceHitCapacity;
        const std::size_t meshRangeSlots = surfaceHitSlots;
        const std::size_t meshCellSlots =
                lanes * cuda::collision::NearCellStorageWords;
        const std::size_t compactValueSlots =
                impl->compactRandomSteeringPipeline
                ? candidates * impl->compactInputCount
                : 0u;
        impl->editStorageBytes =
                impl->compactEditPipeline
                ? Impl::EditStorageSize(
                          preparedConfiguration.maximumBatchSize,
                          impl->editCapacity,
                          impl->eraseCapacity,
                          impl->packedEditStorage)
                : 0u;
        impl->editStorageAliasesTemporary =
                impl->compactEditPipeline &&
                impl->materializesCandidateEvents &&
                eventSlots <=
                        std::numeric_limits<std::size_t>::max() /
                                sizeof(CudaSearchInputEvent) &&
                impl->editStorageBytes <=
                        eventSlots *
                                sizeof(CudaSearchInputEvent);
        if (!impl->shapeCollisionScratch.Allocate(
                    shapeCollisionTileSlots) ||
            !impl->branchState.Allocate(1u) ||
            !impl->scriptStart.Allocate(scriptStart.size()) ||
            !impl->scriptWords.Allocate(impl->ScriptWords(candidates)) ||
            !impl->mutableBoundaryControls.Allocate(1u) ||
            !impl->baselineTicks.Allocate(
                    preparedConfiguration.baselineTicks.size()) ||
            !impl->baselineInputs.Allocate(
                    preparedConfiguration.baselineInputs.size()) ||
            !impl->modifiers.Allocate(
                    preparedConfiguration.modifiers.size()) ||
            !impl->mutationSegments.Allocate(
                    preparedConfiguration.mutationSegments.size()) ||
            !impl->smoothWeights.Allocate(
                    preparedConfiguration.smoothWeights.size()) ||
            !impl->evaluator.Allocate(1u) ||
            !impl->aroundWallsTables.Allocate(
                    preparedConfiguration.aroundWallsTables.size()) ||
            !impl->triggerTables.Allocate(
                    preparedConfiguration.triggerTables.PackedBytes()) ||
            !impl->condition.Allocate(
                    preparedConfiguration.condition
                            ? preparedConfiguration.condition->instructions.size()
                            : 0u) ||
            !impl->capturedWinnerState.Allocate(1u) ||
            !impl->scoringReadFields.Allocate(preparedConfiguration.scoringReadFields.size()) ||
            !impl->scoringReadings.Allocate(preparedConfiguration.scoringReadFields.size()) ||
            !impl->candidateBestSamples.Allocate(winnerSampleSlots) ||
            !impl->finishBests.Allocate(preparedConfiguration.evaluator.kind == CudaSearchEvaluatorKind::FinishTime ? cuda::finish::EarlierFinishes::Groups : 0u) ||
            !impl->finishesLeft.Allocate(preparedConfiguration.evaluator.kind == CudaSearchEvaluatorKind::FinishTime ? 1u : 0u) ||
            !impl->finishRefinements.Allocate(
                    preparedConfiguration.evaluator.kind ==
                                    CudaSearchEvaluatorKind::FinishTime
                            ? candidates
                            : 0u) ||
            !impl->finishCheckpointStates.Allocate(
                    preparedConfiguration.evaluator.kind ==
                                    CudaSearchEvaluatorKind::FinishTime
                            ? candidates
                            : 0u) ||
            !impl->finishCheckpointTicks.Allocate(
                    preparedConfiguration.evaluator.kind ==
                                    CudaSearchEvaluatorKind::FinishTime
                            ? candidates
                            : 0u) ||
            !impl->randomStateWords.Allocate(static_cast<std::size_t>(impl->GenerationWorkers(static_cast<std::uint32_t>(candidates))) * 624u) ||
            !impl->candidateEvents.Allocate(
                    impl->materializesCandidateEvents
                            ? eventSlots : 0u) ||
            !impl->compactInputIndices.Allocate(
                    compactInputIndices.size()) ||
            !impl->compactInputOffsets.Allocate(
                    impl->compactRandomSteeringPipeline
                            ? compactInputOffsets.size()
                            : 0u) ||
            !impl->candidateInputValues.Allocate(
                    compactValueSlots) ||
            !impl->temporaryEvents.Allocate(
                    impl->needsTemporaryEvents ? eventSlots : 0u) ||
            !impl->passBaselineEvents.Allocate(
                    impl->needsPassBaselineEvents ? eventSlots : 0u) ||
            !impl->eligibleIndices.Allocate(
                    !impl->needsEligibleIndices ? 0u : impl->sparseMutationPipeline ? scratchSlots : eventSlots) ||
            !impl->sharedEligibleIndices.Allocate(
                    sharedEligibleIndices.size()) ||
            !impl->sparseReferences.Allocate(
                    impl->sparseMutationPipeline ? sparse_events::ReferenceWords(eventSlots, impl->narrowReferences) : 0u) ||
            !impl->sparseSnapshotReferences.Allocate(
                    impl->sparseMutationPipeline ? sparse_events::ReferenceWords(scratchSlots, impl->narrowReferences) : 0u) ||
            !impl->sparseEdits.Allocate(
                    impl->sparseMutationPipeline ? candidates * impl->sparseEditCapacity : 0u) ||
            !impl->sparseScratchEdits.Allocate(
                    impl->sparseMutationPipeline ? static_cast<std::size_t>(impl->GenerationWorkers(preparedConfiguration.maximumBatchSize)) * impl->sparseEditCapacity : 0u) ||
            !impl->editBacking.Allocate(
                    impl->editStorageAliasesTemporary
                            ? 0u
                            : impl->editStorageBytes) ||
            !impl->eventCounts.Allocate(candidates) ||
            !impl->mutationCounts.Allocate(candidates) ||
            !impl->statuses.Allocate(candidates) ||
            !impl->activeCandidates.Allocate(candidates) ||
            !impl->startTicks.Allocate(candidates) ||
            !impl->alikeWords.Allocate(impl->AlikeWords(candidates)) ||
            !impl->drivingCandidates.Allocate(candidates) ||
            !impl->laneOrder.Allocate(candidates) ||
            !impl->startKeys.Allocate(candidates) ||
            !impl->startCounts.Allocate(StartKeys::MostBins + 1u) ||
            !impl->batchTally.Allocate(1u) ||
            !impl->poolTaken.Allocate(1u) ||
            !impl->reducedBest.Allocate(1u) ||
            !impl->chunkBests.Allocate((candidates - 1u) / ChunkSize + 1u) ||
            !impl->collisionScratch.Allocate(collisionTileSlots) ||
            !impl->shapeWorldScratch.Allocate(shapeQuerySlots) ||
            !impl->movingBoundsScratch.Allocate(shapeQuerySlots) ||
            !impl->surfaceHitScratch.Allocate(surfaceHitSlots) ||
            !impl->meshRangeScratch.Allocate(meshRangeSlots) ||
            !impl->meshCellScratch.Allocate(meshCellSlots) ||
            !impl->responseOrderScratch.Allocate(collisionSlots) ||
            !impl->poolLanes.Allocate(4u * lanes) ||
            !impl->simulationResume.Allocate(
                    impl->SimulationResumeSlots(lanes)) ||
            !impl->temporalHistories.Allocate(candidates * impl->TemporalStride()) ||
            !impl->captureResume.Allocate(
                    impl->Sliced() ? CaptureResumeWords() : 0u) ||
            !impl->sliceRunning.Allocate(
                    impl->Sliced() ? 2u * SlicedLaunch::kSlots : 0u) ||
            (impl->Sliced() &&
             !impl->sliceRunningHost.Allocate(SlicedLaunch::kSlots)) ||
            !impl->cancellation.Allocate() ||
            !impl->globalBestSample.Allocate(1u) ||
            !impl->globalBestRows.Allocate(impl->MoreRowWords()) ||
            !impl->globalBestState.Allocate(1u) ||
            !impl->globalBestInputs.Allocate(
                    preparedConfiguration.maximumEventCount) ||
            !impl->globalBestEventCount.Allocate(1u) ||
            !impl->globalBestMutationCount.Allocate(1u) ||
            !impl->summary.Allocate(1u)) {
            if (diagnostic != nullptr) {
                *diagnostic = std::string(kGpuMemoryShortfall) +
                        "CUDA resident search allocation rejected by memory headroom or allocator limits (" +
                        lastAllocationRefusal + "); reduce input density or use Optimized CPU";
            }
            return {};
        }
        cudaError_t error = cudaSuccess;

#define UPLOAD(allocation, source, label)                                    \
        do {                                                                  \
            if (!(source).empty()) {                                          \
                error = cudaMemcpy(                                           \
                        (allocation).Get(), (source).data(),                   \
                        (source).size() * sizeof((source)[0]),                 \
                        cudaMemcpyHostToDevice);                               \
                if (error != cudaSuccess) {                                   \
                    if (diagnostic != nullptr) {                              \
                        *diagnostic = CudaFailure(label, error);               \
                    }                                                         \
                    return {};                                                \
                }                                                             \
                impl->initialUploadBytes +=                                   \
                        (source).size() * sizeof((source)[0]);                 \
            }                                                                 \
        } while (false)
        error = cudaMemcpy(
                impl->branchState.Get(),
                &preparedConfiguration.branchState,
                sizeof(preparedConfiguration.branchState),
                cudaMemcpyHostToDevice);
        if (error != cudaSuccess) {
            if (diagnostic != nullptr) {
                *diagnostic =
                        CudaFailure("uploading CUDA branch state", error);
            }
            return {};
        }
        impl->initialUploadBytes += sizeof(preparedConfiguration.branchState);
        error = cudaMemcpy(
                impl->mutableBoundaryControls.Get(),
                &inputPartition.mutableBoundaryControls,
                sizeof(inputPartition.mutableBoundaryControls),
                cudaMemcpyHostToDevice);
        if (error != cudaSuccess) {
            if (diagnostic != nullptr) {
                *diagnostic =
                        CudaFailure("uploading CUDA branch controls", error);
            }
            return {};
        }
        impl->initialUploadBytes +=
                sizeof(inputPartition.mutableBoundaryControls);
        UPLOAD(impl->scoringReadFields, preparedConfiguration.scoringReadFields,
               "uploading CUDA scoring field identifiers");
        UPLOAD(impl->scriptStart, scriptStart, "uploading CUDA map scripts");
        UPLOAD(impl->baselineTicks,
               preparedConfiguration.baselineTicks,
               "uploading CUDA baseline ticks");
        UPLOAD(impl->baselineInputs,
               preparedConfiguration.baselineInputs,
               "uploading CUDA baseline inputs");
        UPLOAD(impl->mutationSegments,
               preparedConfiguration.mutationSegments,
               "copying CUDA mutation segments");
        UPLOAD(impl->modifiers,
               preparedConfiguration.modifiers,
               "uploading CUDA modifier configuration");
        UPLOAD(impl->smoothWeights,
               preparedConfiguration.smoothWeights,
               "uploading CUDA smooth weights");
        if (preparedConfiguration.condition) {
            UPLOAD(impl->condition,
                   preparedConfiguration.condition->instructions,
                   "uploading CUDA condition program");
        }
        UPLOAD(impl->compactInputIndices,
               compactInputIndices,
               "uploading CUDA compact input indices");
        UPLOAD(impl->compactInputOffsets,
               compactInputOffsets,
               "uploading CUDA compact input offsets");
        UPLOAD(impl->sharedEligibleIndices,
               sharedEligibleIndices,
               "uploading CUDA shared eligible indices");
        UPLOAD(impl->aroundWallsTables,
               preparedConfiguration.aroundWallsTables,
               "uploading CUDA around-walls tables");
#undef UPLOAD
        CudaSearchEvaluatorConfiguration uploadedEvaluator =
                preparedConfiguration.evaluator;
        uploadedEvaluator.aroundWalls =
                preparedConfiguration.aroundWallsTables.empty()
                ? nullptr : impl->aroundWallsTables.Get();
        const std::vector<unsigned char> triggerTables =
                preparedConfiguration.triggerTables.PackedFor(
                        impl->triggerTables.Get(), &uploadedEvaluator);
        error = triggerTables.empty()
                ? cudaSuccess
                : cudaMemcpy(impl->triggerTables.Get(), triggerTables.data(),
                             triggerTables.size(), cudaMemcpyHostToDevice);
        if (error == cudaSuccess) {
            error = cudaMemcpy(
                    impl->evaluator.Get(),
                    &uploadedEvaluator,
                    sizeof(uploadedEvaluator),
                    cudaMemcpyHostToDevice);
        }
        if (error != cudaSuccess) {
            if (diagnostic != nullptr) {
                *diagnostic = CudaFailure(
                        "uploading CUDA evaluator configuration",
                        error);
            }
            return {};
        }
        impl->initialUploadBytes += sizeof(preparedConfiguration.evaluator);
        impl->initialUploadBytes += triggerTables.size();
        preparedConfiguration.triggerTables.PointAtThem(&uploadedEvaluator);
        const std::vector<unsigned char> distanceBounds =
                BuildDistanceBounds(uploadedEvaluator);
        if (!distanceBounds.empty() &&
            impl->distanceBounds.Allocate(distanceBounds.size())) {
            error = cudaMemcpy(
                    impl->distanceBounds.Get(), distanceBounds.data(),
                    distanceBounds.size(), cudaMemcpyHostToDevice);
            if (error != cudaSuccess) {
                if (diagnostic != nullptr) {
                    *diagnostic = CudaFailure(
                            "uploading CUDA distance bounds", error);
                }
                return {};
            }
            impl->initialUploadBytes += distanceBounds.size();
        }
        impl->ahead.goesOn = preparedConfiguration.incumbent.has_value();
        if (preparedConfiguration.incumbent) {
            const CudaSearchIncumbent &incumbent =
                    *preparedConfiguration.incumbent;
            DeviceSample sample{};
            sample.score = incumbent.score;
            sample.timeMs = incumbent.timeMs;
            sample.detail0 = incumbent.detail0;
            sample.detail1 = incumbent.detail1;
            sample.candidateId = incumbent.candidateId;
            sample.logicalOrder = 0u;
            sample.candidateSlot = InvalidCandidateSlot;
            sample.evaluationTick = incumbent.evaluationTick;
            sample.valid = true;
            sample.mutation = incumbent.mutation;
            sample.preciseFinish = incumbent.preciseFinish;
            sample.scriptedObjectiveCount =
                    incumbent.scriptedObjectiveCount;
            for (std::uint32_t i = 0u;
                 i < scripted_lines::InSample(sample.scriptedObjectiveCount); ++i) {
                sample.objectiveScores[i] = incumbent.objectiveScores[i];
                sample.metricValues[i] = incumbent.metricValues[i];
            }
            const std::uint32_t eventCount = static_cast<std::uint32_t>(
                    preparedConfiguration.baselineInputs.size());
            sample.eventCount = eventCount;
            error = cudaMemcpy(
                    impl->globalBestSample.Get(), &sample, sizeof(sample),
                    cudaMemcpyHostToDevice);
            if (error == cudaSuccess) {
                error = cudaMemcpy(
                        impl->globalBestEventCount.Get(), &eventCount,
                        sizeof(eventCount), cudaMemcpyHostToDevice);
            }
            if (error == cudaSuccess) {
                error = cudaMemcpy(
                        impl->globalBestMutationCount.Get(),
                        &incumbent.mutationCount,
                        sizeof(incumbent.mutationCount),
                        cudaMemcpyHostToDevice);
            }
            if (error == cudaSuccess && eventCount != 0u) {
                error = cudaMemcpy(
                        impl->globalBestInputs.Get(),
                        impl->baselineInputs.Get(),
                        eventCount * sizeof(CudaSearchInputEvent),
                        cudaMemcpyDeviceToDevice);
            }
            if (error == cudaSuccess && impl->MoreRowWords() != 0u) {
                if (preparedConfiguration.incumbentRows.size() != impl->MoreRowWords()) {
                    if (diagnostic != nullptr) *diagnostic = "the incumbent has too few objectives";
                    return {};
                }
                error = cudaMemcpy(impl->globalBestRows.Get(), preparedConfiguration.incumbentRows.data(),
                                   impl->globalBestRows.Bytes(), cudaMemcpyHostToDevice);
            }
            impl->initialUploadBytes += sizeof(sample) +
                    sizeof(eventCount) + sizeof(incumbent.mutationCount) +
                    eventCount * sizeof(CudaSearchInputEvent);
            impl->baselineEvaluated = true;
        } else {
            error = cudaMemset(
                    impl->globalBestSample.Get(), 0,
                    impl->globalBestSample.Bytes());
            if (error == cudaSuccess) {
                error = cudaMemset(
                        impl->globalBestEventCount.Get(), 0,
                        impl->globalBestEventCount.Bytes());
            }
            if (error == cudaSuccess) {
                error = cudaMemset(
                        impl->globalBestMutationCount.Get(), 0,
                        impl->globalBestMutationCount.Bytes());
            }
        }
        if (error != cudaSuccess) {
            if (diagnostic != nullptr) {
                *diagnostic =
                        CudaFailure("initializing CUDA search state", error);
            }
            return {};
        }

        impl->lastStartTick = impl->LastStartTick();
        impl->TakeBaselineStates(preparedConfiguration.baselineStates);
        impl->configuration.baselineStates = nullptr;
        impl->UpdateResidentBytes();
        if (diagnostic != nullptr) {
            diagnostic->clear();
        }
        return std::unique_ptr<CudaSearchExecutor>(
                new CudaSearchExecutor(std::move(impl)));
    } catch (const std::bad_alloc &) {
        if (diagnostic != nullptr) {
            *diagnostic = "CUDA search host allocation failed";
        }
        return {};
    } catch (...) {
        if (diagnostic != nullptr) {
            *diagnostic = "unexpected CUDA search creation failure";
        }
        return {};
    }
}

CudaSearchBatchExecution CudaSearchExecutor::EvaluateBaseline() noexcept {
    return EvaluateBaseline(std::function<bool()>{});
}

CudaSearchBatchExecution CudaSearchExecutor::EvaluateBaseline(
        const std::function<bool()> &cancellationRequested) noexcept {
    if (!impl_ || impl_->baselineEvaluated) {
        CudaSearchBatchExecution result;
        result.status = CudaSearchStatus::InvalidArgument;
        result.diagnostic = !impl_
                ? "CUDA search executor is invalid"
                : "CUDA baseline was already evaluated";
        return result;
    }
#if FOREVERVALIDATOR_SEARCH_CORE
#if !defined(__HIP_PLATFORM_AMD__)
    if (!impl_->TakeCoreStack()) {
        CudaSearchBatchExecution result;
        result.status = CudaSearchStatus::DeviceFailure;
        result.diagnostic = std::string(kGpuMemoryShortfall) + "the stacks of the search's kernels leave none";
        return result;
    }
#endif
    // (a session made for the first attempts alone: the larger ones share what is left now)
    if (impl_->usesCore && impl_->configuration.maximumBatchSize <= SimulationBlockSize) impl_->ShareScratch();
#endif
    CudaSearchBatchExecution result =
            impl_->ExecuteFilled(0u, 1u, true, cancellationRequested, 1u);
    result.hostToDeviceBytes += impl_->initialUploadBytes;
    return result;
}

CudaSearchBatchExecution CudaSearchExecutor::RunBatch(
        std::uint64_t firstCandidateId,
        std::uint32_t candidateCount,
        bool cancellationRequested) noexcept {
    const std::function<bool()> probe = cancellationRequested
            ? std::function<bool()>([] { return true; })
            : std::function<bool()>{};
    return RunBatch(firstCandidateId, candidateCount, probe);
}

CudaSearchBatchExecution CudaSearchExecutor::RunBatch(
        std::uint64_t firstCandidateId,
        std::uint32_t candidateCount,
        const std::function<bool()> &cancellationRequested) noexcept {
    if (!impl_) {
        CudaSearchBatchExecution result;
        result.status = CudaSearchStatus::InvalidArgument;
        result.diagnostic = "CUDA search executor is invalid";
        return result;
    }
    if (candidateCount != 0u &&
        firstCandidateId >
                std::numeric_limits<std::uint64_t>::max() -
                        (candidateCount - 1u)) {
        CudaSearchBatchExecution result;
        result.status = CudaSearchStatus::InvalidArgument;
        result.firstCandidateId = firstCandidateId;
        result.candidateCount = candidateCount;
        result.diagnostic = "CUDA candidate ID range overflow";
        return result;
    }
    return impl_->RunBatch(firstCandidateId, candidateCount, cancellationRequested);
}

bool CudaSearchExecutor::ReserveBatchCapacity(
        std::uint32_t candidateCount,
        std::string *diagnostic) noexcept {
    try {
        if (!impl_ || candidateCount == 0u) {
            if (diagnostic != nullptr) {
                *diagnostic = !impl_
                        ? "CUDA search executor is invalid"
                        : "CUDA batch capacity must be positive";
            }
            return false;
        }
        return impl_->ReserveBatchCapacity(candidateCount, diagnostic);
    } catch (const std::bad_alloc &) {
        if (diagnostic != nullptr) {
            *diagnostic =
                    "CUDA calibration host allocation failed";
        }
        return false;
    } catch (...) {
        if (diagnostic != nullptr) {
            *diagnostic =
                    "unexpected CUDA calibration allocation failure";
        }
        return false;
    }
}

bool CudaSearchExecutor::UpdateChangedSegmentCount(
        std::uint32_t changedSegmentCount) noexcept {
    if (!impl_ || changedSegmentCount == 0u ||
        changedSegmentCount > impl_->configuration.mutationSegments.size()) {
        return false;
    }
    if (impl_->configuration.changedSegmentCount != changedSegmentCount) impl_->ahead.Drop();
    impl_->configuration.changedSegmentCount = changedSegmentCount;
    return true;
}

bool CudaSearchExecutor::UpdateConditionConstants(
        const std::vector<SearchConditionConstantUpdate> &updates) noexcept {
    if (!impl_ || !impl_->configuration.orderedAdmission ||
        !impl_->configuration.condition || !impl_->conditionHealthy) return false;
    if (updates.empty()) return true;
    try {
        auto &program = *impl_->configuration.condition;
        std::vector<CudaSearchConditionInstruction> staged;
        if (!StageSearchConditionConstants(program.instructions,
                                          program.plainInstructionCount, updates,
                                          CudaSearchConditionOpcode::Constant,
                                          CudaSearchConditionOpcode::ConstantVector, &staged))
            return false;
        if (cudaMemcpy(impl_->condition.Get(), staged.data(),
                       staged.size() * sizeof(staged[0]), cudaMemcpyHostToDevice) != cudaSuccess) {
            impl_->conditionHealthy = false;
            return false;
        }
        program.instructions.swap(staged);
        return true;
    } catch (...) {
        return false;
    }
}

bool CudaSearchExecutor::UpdateConditionTimes(
        double lastImprovementTimeSeconds,
        double lastRestartTimeSeconds) noexcept {
    if (!impl_ || !impl_->configuration.condition ||
        !std::isfinite(lastImprovementTimeSeconds) ||
        !std::isfinite(lastRestartTimeSeconds)) {
        return false;
    }
    impl_->configuration.condition->lastImprovementTimeSeconds =
            lastImprovementTimeSeconds;
    impl_->configuration.condition->lastRestartTimeSeconds =
            lastRestartTimeSeconds;
    return true;
}

std::uint32_t CudaSearchExecutor::BatchCapacity() const noexcept {
    return impl_ ? impl_->askedBatchSize : 0u;
}

#endif

}  // namespace forevervalidator::simulation
