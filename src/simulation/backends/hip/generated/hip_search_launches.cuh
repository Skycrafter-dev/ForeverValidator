// Generated from src/simulation/backends/cuda/cuda_search_launches.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The host's side of the search's launches: device memory, launches in slices and how long they take. (Included by hip_search_executor.cu alone.)
#ifndef FOREVERVALIDATOR_SIMULATION_BACKENDS_HIP_HIP_SEARCH_LAUNCHES_CUH
#define FOREVERVALIDATOR_SIMULATION_BACKENDS_HIP_HIP_SEARCH_LAUNCHES_CUH
#include "simulation/backends/hip/generated/hip_search_device.cuh"
#include "simulation/backends/gpu_memory_budget.h"
#include "simulation/backends/run_on_threads.h"

namespace forevervalidator::simulation {
namespace {

// Why the last allocation of this thread was refused (for the diagnostic).
thread_local std::string lastAllocationRefusal;

void RefuseAllocation(const char *what, std::size_t bytes, std::size_t available,
                      std::size_t total, hipError_t error) {
    char text[200];
    std::snprintf(text, sizeof(text), "%s of %.1f MiB with %.1f of %.1f MiB free%s%s", what,
                  bytes / 1048576.0, available / 1048576.0, total / 1048576.0,
                  error != hipSuccess ? ": " : "", error != hipSuccess ? hipGetErrorString(error) : "");
    lastAllocationRefusal = text;
}

// Gives up device memory that is only kept for a later session (the map
// tables: CoreMapUse), before an allocation is refused: whether there was any.
bool GiveUpIdleMemory();

// hipMemGetInfo's free memory, or the card's own count when lower (HIP's
// leaves out what graphics hold: gpu_memory_budget.h).
std::size_t CardFreeMemory(std::size_t available) {
    int device = 0;
    char busId[32] = {};
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetPCIBusId(busId, static_cast<int>(sizeof(busId)), device) != hipSuccess) {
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
            hipFree(blocks_[--count_].data);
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
            RefuseAllocation("an impossible size", 0u, 0u, 0u, hipSuccess);
            return false;
        }
        std::size_t available = 0, total = 0;
        hipError_t info = hipMemGetInfo(&available, &total);
        if (info == hipSuccess) available = CardFreeMemory(available);
        ReusedDeviceMemory *const reused = ReusedDeviceMemory::Current();
        if (reused != nullptr && reused->Bytes() != 0u && info == hipSuccess) {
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
                info = hipMemGetInfo(&available, &total);
                if (info == hipSuccess) available = CardFreeMemory(available);
            }
        }
        if (info == hipSuccess &&
            !GpuAllocationFitsNow(count * sizeof(T), available, total) &&
            GiveUpIdleMemory()) {
            info = hipMemGetInfo(&available, &total);
            if (info == hipSuccess) available = CardFreeMemory(available);
        }
        if (info != hipSuccess ||
            !GpuAllocationFitsNow(count * sizeof(T), available, total)) {
            RefuseAllocation("device memory", count * sizeof(T), available, total, info);
            return false;
        }
        hipError_t error = hipMalloc(
                reinterpret_cast<void **>(&data_), count * sizeof(T));
        if (error == hipErrorOutOfMemory && GiveUpIdleMemory()) {
            static_cast<void>(hipGetLastError());
            error = hipMalloc(
                    reinterpret_cast<void **>(&data_), count * sizeof(T));
        }
        if (error != hipSuccess) {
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
                hipFree(data_);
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
        const hipError_t error = hipHostMalloc(
                reinterpret_cast<void **>(&host_), sizeof(*host_),
                hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent);
#else
        const hipError_t error = hipHostAlloc(
                reinterpret_cast<void **>(&host_), sizeof(*host_),
                hipHostMallocMapped | hipHostMallocPortable);
#endif
        if (error != hipSuccess) {
            host_ = nullptr;
            RefuseAllocation("mapped host memory", sizeof(*host_), 0u, 0u, error);
            return false;
        }
        const hipError_t mapped = hipHostGetDevicePointer(
                reinterpret_cast<void **>(&device_), host_, 0u);
        if (mapped != hipSuccess) {
            Reset();
            RefuseAllocation("mapping host memory", sizeof(*host_), 0u, 0u, mapped);
            return false;
        }
        *host_ = 0u;
        return true;
    }

    void Reset() {
        if (host_ != nullptr) {
            hipHostFree(host_);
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
        valid_ = hipEventCreate(&event_) == hipSuccess;
    }
    ~Event() {
        if (valid_) {
            hipEventDestroy(event_);
        }
    }
    bool Valid() const { return valid_; }
    hipEvent_t Get() const { return event_; }

private:
    hipEvent_t event_{};
    bool valid_ = false;
};

std::string HipFailure(const char *operation, hipError_t error) {
    // (a launch whose stack the driver finds no room for says this too)
    if (error == hipErrorMemoryAllocation) return std::string(kGpuMemoryShortfall) + "none was left for " + operation;
    return std::string(operation) + " failed: " +
            hipGetErrorName(error) + " (" +
            hipGetErrorString(error) + ")";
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
        if (hipHostMalloc(reinterpret_cast<void **>(&words_),
                           count * sizeof(*words_)) != hipSuccess) {
            words_ = nullptr;
            return false;
        }
        return true;
    }
    std::uint32_t *Get() const { return words_; }

private:
    void Reset() {
        if (words_ != nullptr) {
            hipHostFree(words_);
            words_ = nullptr;
        }
    }
    std::uint32_t *words_ = nullptr;
};

// Of a batch's launches the longest, and which it was.
struct LongestLaunch {
    double milliseconds = 0.0;
    std::string what;
    void Or(double its, std::string which) {
        if (its <= milliseconds) return;
        milliseconds = its;
        what = std::move(which);
    }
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
    hipError_t Run(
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
        hipError_t error = Queue(launch, false, Limits(), runningDevice, runningHost);
        while (error == hipSuccess) {
            if (queued_ == kDepth) {
                error = WaitOldest(cancel);
                if (error != hipSuccess || over_) {
                    break;
                }
                if (stuck_) {
                    while (queued_ != 0u && error == hipSuccess) error = WaitOldest(cancel);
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
    // Its longest launch: which slice of how many, whose kernel, in how many blocks, how many attempts still ran (where they are counted). The
    // processor's time is said where it was long: the first launch of a kernel in a process loads it, and the card's clock may count that in.
    LongestLaunch Longest() const {
        LongestLaunch longest;
        if (longest_.milliseconds <= 0.0) return longest;
        char text[256];
        int length = std::snprintf(text, sizeof text, "%s, slice %u of %u", longest_.what, longest_.number, launches_);
        const auto add = [&](const char *format, double value) {
            if (length > 0 && static_cast<std::size_t>(length) < sizeof text) length += std::snprintf(text + length, sizeof text - length, format, value);
        };
        if (longest_.blocks != 0u) add(", %.0f blocks", longest_.blocks);
        if (longest_.going > 1u) add(", %.0f attempts left before it", longest_.going - 1u);
        if (longest_.host > 5.0) add(", the processor took %.0f ms to launch it", longest_.host);
        longest.Or(longest_.milliseconds, text);
        return longest;
    }
    // What the last slice that is over left in its running word (0: none is over yet).
    std::uint32_t LastRunning() const { return lastRunning_; }
    // Asked with each slice that is over, in their order: its slot, whether it ran to its time limit, its milliseconds (with all that was done before its
    // kernel: Longest() and the next slices' length go by the kernel alone, where KernelBegins() said when that is).
    std::function<void(std::uint32_t, bool, double)> measured;
    // From within 'launch': the slice's kernel comes now, and what went before it were others (the map table's), or the processor's time.
    void KernelBegins() {
        Slice &slice = slices_[(first_ + queued_) % kSlots];
        slice.apart = slice.kernel.Valid() && hipEventRecord(slice.kernel.Get()) == hipSuccess;
    }
    // From within 'launch': whose kernel the slice is, and in how many blocks (for Longest()).
    void Names(const char *what, std::uint32_t blocks) {
        Slice &slice = slices_[(first_ + queued_) % kSlots];
        slice.what = what;
        slice.blocks = blocks;
    }
    // From within 'launch': a second kernel comes now. It is a launch of its own: Longest() has each for itself, the next
    // slices' length goes by both.
    void NextKernelBegins(std::uint32_t blocks) {
        Slice &slice = slices_[(first_ + queued_) % kSlots];
        slice.secondBlocks = blocks;
        slice.two = slice.second.Valid() && hipEventRecord(slice.second.Get()) == hipSuccess;
    }
    // So many slices one after the other in which no attempt ended, and five minutes of them, are an error: a kernel that never gets
    // further must not hold the search for ever. (Where all attempts end on the same tick, a slow card has thousands before it.)
    std::uint32_t mostStalls = UINT32_MAX;
    // Asked with each slice that is over and ended no attempt: whether its cars got any further (nothing set: not known). And with so many
    // more that did not than MoveCounts for each that did, over half a second: whether there is another way, which the next slices go. If not the batch is given up
    // (Stuck). (Not only with none that did: one launch in 16 or 32 goes another way than the rest, and cars that all wait for it crawl.)
    std::function<bool(std::uint32_t)> moved;
    std::function<bool()> otherWay;
    static constexpr std::uint32_t MostIdle = 64u, MoveCounts = 8u;
    bool Stuck() const { return stuck_; }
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
        const char *what = "";
        std::uint32_t blocks = 0u, secondBlocks = 0u;
        double host = 0.0;    // the processor's milliseconds in 'launch'
    };
    struct Which {
        double milliseconds = 0.0, host = 0.0;
        const char *what = "";
        std::uint32_t number = 0u, blocks = 0u, going = 0u;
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
    hipError_t Queue(Launch &launch, bool resumed, const SliceLimits &limits,
                      std::uint32_t *runningDevice, std::uint32_t *runningHost) {
        const std::uint32_t slot = (first_ + queued_) % kSlots;
        Slice &slice = slices_[slot];
        if (!slice.started.Valid() || !slice.finished.Valid()) {
            return hipErrorOutOfMemory;
        }
        hipEventRecord(slice.started.Get());
        slice.apart = slice.two = false;
        slice.what = "the search's kernel";
        slice.blocks = 0u;
        const auto asked = std::chrono::steady_clock::now();
        // (and behind the slots' words, when each one's launch began)
        hipError_t error = hipMemsetAsync(runningDevice + slot, 0, sizeof(*runningDevice));
        if (error == hipSuccess) error = hipMemsetAsync(runningDevice + kSlots + slot, 0, sizeof(*runningDevice));
        if (error == hipSuccess) {
            error = launch(resumed, limits, runningDevice + slot);
        }
        slice.host = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - asked).count();
        if (error == hipSuccess) {
            error = hipMemcpyAsync(runningHost + slot, runningDevice + slot,
                                    sizeof(*runningHost), hipMemcpyDeviceToHost);
        }
        if (error != hipSuccess) {
            return error;
        }
        hipEventRecord(slice.finished.Get());
        slice.slot = slot;
        slice.timed = limits.time != 0u;
        runningHost_ = runningHost;
        ++queued_;
        ++launches_;
        return hipSuccess;
    }

    template <typename Cancel>
    hipError_t WaitOldest(Cancel &cancel) {
        const Slice &slice = slices_[first_];
        hipError_t error;
        while ((error = hipEventQuery(slice.finished.Get())) ==
               hipErrorNotReady) {
            if (!cancelled_ && cancel()) {
                cancelled_ = true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (error != hipSuccess) {
            return error;
        }
        const std::uint32_t before = lastRunning_;
        lastRunning_ = runningHost_[slice.slot];
        const bool ranOut = lastRunning_ != 0u;
        stalls_ = lastRunning_ == before ? stalls_ + 1u : 0u;
        if (stalls_ == 0u) lastEnd_ = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        const bool moves = moved == nullptr || moved(slice.slot) || stalls_ == 0u || !ranOut;
        idle_ = moves ? idle_ - std::min(idle_, MoveCounts) : idle_ + 1u;
        if (idle_ == 0u) idleSince_ = now;
        const bool stalled = ranOut && stalls_ >= mostStalls && now - lastEnd_ > std::chrono::minutes(5);
        if (!stuck_ && !cancelled_ && ((idle_ >= MostIdle && now - idleSince_ > std::chrono::milliseconds(500)) || (stalled && otherWay != nullptr))) {
            stuck_ = otherWay == nullptr || !otherWay();
            idle_ = stalls_ = 0u;
            idleSince_ = lastEnd_ = now;
        } else if (stalled) return hipErrorUnknown;
        if (!ranOut) {
            over_ = true;
        }
        Measure(ranOut && slice.timed);
        return hipSuccess;
    }

    // timed: the slice ran to its time limit (candidates still ran after it)
    void Measure(bool timed = false) {
        Slice &slice = slices_[first_];
        float milliseconds = 0.0f;
        if (hipEventElapsedTime(&milliseconds, slice.started.Get(),
                                 slice.finished.Get()) == hipSuccess) {
            if (measured) measured(slice.slot, timed, milliseconds);
            if (float its = 0.0f; slice.apart && hipEventElapsedTime(&its, slice.kernel.Get(), slice.finished.Get()) == hipSuccess) milliseconds = its;
            float one = milliseconds;
            bool second = false;
            if (float other = 0.0f; slice.two && hipEventElapsedTime(&other, slice.second.Get(), slice.finished.Get()) == hipSuccess) {
                one = std::max(other, milliseconds - other);
                second = other >= milliseconds - other;
            }
            if (one > longest_.milliseconds) longest_ = {one, slice.host, second ? "the other kernel for what the core left" : slice.what, measured_ + 1u, second ? slice.secondBlocks : slice.blocks, going_};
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
        ++measured_;
        going_ = lastRunning_;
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
    std::uint32_t idle_ = 0u;   // slices in which no car got any further, less MoveCounts for each other one
    std::chrono::steady_clock::time_point lastEnd_ = std::chrono::steady_clock::now(), idleSince_ = lastEnd_;
    std::uint32_t measured_ = 0u;
    std::uint32_t going_ = 0u;   // (what the slice before the one at hand left)
    Which longest_;
    bool cancelled_ = false;
    bool over_ = false;
    bool stuck_ = false;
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
    // of which kind (0: is none) and for how many attempts
    void Mark(std::uint32_t launched = 1u, std::uint32_t attempts = 0u) {
        if (count_ == marks_.size()) marks_.push_back(std::make_unique<Event>());
        if (!marks_[count_]->Valid()) return;
        hipEventRecord(marks_[count_]->Get());
        launched_.resize(marks_.size());
        launched_[count_++] = {launched, attempts};
    }
    // Waits for the last one: its milliseconds (below 0: not known).
    double WaitForLast() const {
        float milliseconds = -1.0f;
        if (count_ < 2u || hipEventSynchronize(marks_[count_ - 1u]->Get()) != hipSuccess ||
            hipEventElapsedTime(&milliseconds, marks_[count_ - 2u]->Get(), marks_[count_ - 1u]->Get()) != hipSuccess) return -1.0;
        return milliseconds;
    }
    // (the card has done them all)
    LongestLaunch Longest(std::uint32_t kind, const char *what) const {
        double longest = 0.0;
        std::uint32_t attempts = 0u;
        for (std::size_t mark = 1u; mark < count_; ++mark) {
            if (launched_[mark].first != kind) continue;
            float milliseconds = 0.0f;
            if (hipEventElapsedTime(&milliseconds, marks_[mark - 1u]->Get(), marks_[mark]->Get()) == hipSuccess && milliseconds > longest) {
                longest = milliseconds;
                attempts = launched_[mark].second;
            }
        }
        LongestLaunch launch;
        launch.Or(longest, std::string(what) + (attempts != 0u ? " of " + std::to_string(attempts) + " attempts" : std::string()));
        return launch;
    }

private:
    std::vector<std::unique_ptr<Event>> marks_;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> launched_;
    std::size_t count_ = 0u;
};

bool CanonicalBaselineInputs(
        const std::vector<HipSearchInputEvent> &inputs,
        std::int64_t mutableFromTimeMs) {
    bool mutableInputSeen = false;
    std::int32_t previousMutableTime = INT32_MIN;
    for (std::size_t index = 0u; index < inputs.size(); ++index) {
        const HipSearchInputEvent &input = inputs[index];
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
        const HipSearchExecutorConfiguration &configuration) {
    std::uint64_t baselineEdits = 0u;
    std::uint64_t insertedEdits = 0u;
    const auto baselineMatches =
            [&](const HipSearchModifierConfiguration &modifier,
                const auto &selected) {
                return static_cast<std::uint64_t>(std::count_if(
                        configuration.baselineInputs.begin(),
                        configuration.baselineInputs.end(),
                        [&](const HipSearchInputEvent &event) {
                            return event.timeMs >=
                                            modifier.window.minimumTimeMs &&
                                    event.timeMs <=
                                            modifier.window.maximumTimeMs &&
                                    selected(event);
                        }));
            };
    for (const HipSearchModifierConfiguration &modifier :
         configuration.modifiers) {
        switch (modifier.kind) {
        case HipSearchModifierKind::RandomSteering:
            baselineEdits += baselineMatches(
                    modifier,
                    [](const HipSearchInputEvent &event) {
                        return event.action == 4u &&
                                event.valueKind == 2u;
                    });
            break;
        case HipSearchModifierKind::ExistingEvent:
            baselineEdits += modifier.maximumCount;
            break;
        case HipSearchModifierKind::SmoothSteering: {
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
        case HipSearchModifierKind::InputInsertion:
            for (const HipSearchChannel *channel :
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
        case HipSearchModifierKind::InputDeletion:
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
std::uint32_t SparseEditCapacity(const HipSearchExecutorConfiguration &configuration) {
    std::uint64_t edits = CompactOutputEditCapacity(configuration);
    for (const HipSearchModifierConfiguration &modifier : configuration.modifiers) {
        if (modifier.kind != HipSearchModifierKind::InputInsertion) continue;
        for (const HipSearchChannel *channel : {&modifier.steering, &modifier.accelerate, &modifier.brake}) {
            if (channel->enabled != 0u && channel->maximumHoldMs <= 0) edits += channel->maximumCount;
        }
    }
    if (!configuration.mutationSegments.empty()) {
        // (all of them may be asked to change later)
        edits = (edits + hip_search_detail::MostRestoredControls) * configuration.mutationSegments.size();
    }
    return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(edits, 1u, configuration.maximumEventCount));
}


}  // namespace
}  // namespace forevervalidator::simulation

#endif
