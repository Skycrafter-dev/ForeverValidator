// The search's core kernel: SimulateSearchCandidatesKernel's tick loop for plain attempts, with the 32 candidates of a warp
// side by side at every phase of the physics (cuda_core_tick.cuh). It goes on with the candidates' records where either kernel
// left them, and leaves them so. A tick with something rare in it (a trigger, more contacts than there is room for, a respawn)
// it does not make: the candidate's record stays as it was last kept, and the present kernel makes the ticks up to that one.
// (Included by cuda_search_core.cu.)

#if !defined(FOREVERVALIDATOR_CORE_MINIMUM_BLOCKS)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define FOREVERVALIDATOR_CORE_MINIMUM_BLOCKS 16
#else
#define FOREVERVALIDATOR_CORE_MINIMUM_BLOCKS 1   // (of eight warps, step.cuh)
#endif
#endif

// The wide core: conditions, programs as the target, cars of any kind.
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED) && defined(FOREVERVALIDATOR_CORE_OTHERS) && defined(FOREVERVALIDATOR_CORE_TABLE)
#define SimulateSearchCoreKernel SimulateSearchCorePlainScriptTableKernel
#define CudaCoreSearchKernel CudaCorePlainScriptTableSearchKernel
#define SetCudaCoreConstants SetCudaCorePlainScriptTableConstants
#elif defined(FOREVERVALIDATOR_CORE_SCRIPTED) && defined(FOREVERVALIDATOR_CORE_OTHERS)
#define SimulateSearchCoreKernel SimulateSearchCorePlainScriptKernel
#define CudaCoreSearchKernel CudaCorePlainScriptSearchKernel
#define SetCudaCoreConstants SetCudaCorePlainScriptConstants
#elif defined(FOREVERVALIDATOR_CORE_SCRIPTED)
#define SimulateSearchCoreKernel SimulateSearchCoreScriptKernel
#define CudaCoreSearchKernel CudaCoreScriptSearchKernel
#define SetCudaCoreConstants SetCudaCoreScriptConstants
#elif defined(FOREVERVALIDATOR_CORE_OTHERS) && defined(FOREVERVALIDATOR_CORE_JUDGED) && defined(FOREVERVALIDATOR_CORE_TABLE)
#define SimulateSearchCoreKernel SimulateSearchCoreJudgedCarsTableKernel
#define CudaCoreSearchKernel CudaCoreJudgedCarsTableSearchKernel
#define SetCudaCoreConstants SetCudaCoreJudgedCarsTableConstants
#elif defined(FOREVERVALIDATOR_CORE_OTHERS) && defined(FOREVERVALIDATOR_CORE_JUDGED)
#define SimulateSearchCoreKernel SimulateSearchCoreJudgedCarsKernel
#define CudaCoreSearchKernel CudaCoreJudgedCarsSearchKernel
#define SetCudaCoreConstants SetCudaCoreJudgedCarsConstants
#elif defined(FOREVERVALIDATOR_CORE_CLIPS) && defined(FOREVERVALIDATOR_CORE_TABLE)
#define SimulateSearchCoreKernel SimulateSearchCoreClipsTableKernel
#define CudaCoreSearchKernel CudaCoreClipsTableSearchKernel
#define SetCudaCoreConstants SetCudaCoreClipsTableConstants
#elif defined(FOREVERVALIDATOR_CORE_OTHERS) && defined(FOREVERVALIDATOR_CORE_TABLE)
#define SimulateSearchCoreKernel SimulateSearchCoreCarsTableKernel
#define CudaCoreSearchKernel CudaCoreCarsTableSearchKernel
#define SetCudaCoreConstants SetCudaCoreCarsTableConstants
#elif defined(FOREVERVALIDATOR_CORE_CLIPS)
#define SimulateSearchCoreKernel SimulateSearchCoreClipsKernel
#define CudaCoreSearchKernel CudaCoreClipsSearchKernel
#define SetCudaCoreConstants SetCudaCoreClipsConstants
#elif defined(FOREVERVALIDATOR_CORE_OTHERS)
#define SimulateSearchCoreKernel SimulateSearchCoreCarsKernel
#define CudaCoreSearchKernel CudaCoreCarsSearchKernel
#define SetCudaCoreConstants SetCudaCoreCarsConstants
#elif defined(FOREVERVALIDATOR_CORE_WIDE) && defined(FOREVERVALIDATOR_CORE_TABLE)
#define SimulateSearchCoreKernel SimulateSearchCoreWideTableKernel
#define CudaCoreSearchKernel CudaCoreWideTableSearchKernel
#define SetCudaCoreConstants SetCudaCoreWideTableConstants
#elif defined(FOREVERVALIDATOR_CORE_WIDE)
#define SimulateSearchCoreKernel SimulateSearchCoreWideKernel
#define CudaCoreSearchKernel CudaCoreWideSearchKernel
#define SetCudaCoreConstants SetCudaCoreWideConstants
#elif defined(FOREVERVALIDATOR_CORE_JUDGED) && defined(FOREVERVALIDATOR_CORE_TABLE)
#define SimulateSearchCoreKernel SimulateSearchCoreJudgedTableKernel
#define CudaCoreSearchKernel CudaCoreJudgedTableSearchKernel
#define SetCudaCoreConstants SetCudaCoreJudgedTableConstants
#elif defined(FOREVERVALIDATOR_CORE_JUDGED)
#define SimulateSearchCoreKernel SimulateSearchCoreJudgedKernel
#define CudaCoreSearchKernel CudaCoreJudgedSearchKernel
#define SetCudaCoreConstants SetCudaCoreJudgedConstants
#elif defined(FOREVERVALIDATOR_CORE_FINISHES) && defined(FOREVERVALIDATOR_CORE_TABLE)
#define SimulateSearchCoreKernel SimulateSearchCoreFinishTableKernel
#define CudaCoreSearchKernel CudaCoreFinishTableSearchKernel
#define SetCudaCoreConstants SetCudaCoreFinishTableConstants
#elif defined(FOREVERVALIDATOR_CORE_FINISHES)
#define SimulateSearchCoreKernel SimulateSearchCoreFinishKernel
#define CudaCoreSearchKernel CudaCoreFinishSearchKernel
#define SetCudaCoreConstants SetCudaCoreFinishConstants
#elif defined(FOREVERVALIDATOR_CORE_TABLE)
#define SimulateSearchCoreKernel SimulateSearchCoreTableKernel
#define CudaCoreSearchKernel CudaCoreTableSearchKernel
#define SetCudaCoreConstants SetCudaCoreTableConstants
#endif

namespace {

#if defined(FOREVERVALIDATOR_CORE_WIDE)
constexpr bool CoreWide = true;
#else
constexpr bool CoreWide = false;
#endif
// (the wide core once more without conditions, programs, stunts and clips: other cars on a plain search)
#if defined(FOREVERVALIDATOR_CORE_WIDE) && !defined(FOREVERVALIDATOR_CORE_OTHERS) && !defined(FOREVERVALIDATOR_CORE_CLIPS)
constexpr bool CoreRich = true;
#else
constexpr bool CoreRich = false;
#endif
// Conditions and programs: the wide core, and the plain one and that for other cars once more with nothing but them.
#if defined(FOREVERVALIDATOR_CORE_JUDGED)
constexpr bool CoreJudges = true;
#else
constexpr bool CoreJudges = CoreRich;
#endif
// Stunts, which are judged as well.
constexpr bool CoreStunts = CoreJudges;
// (... and once more without conditions, programs and stunts: race clips on a plain search)
#if defined(FOREVERVALIDATOR_CORE_CLIPS)
constexpr bool CoreClips = true;
#else
constexpr bool CoreClips = false;
#endif
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
constexpr bool CoreScripted = true;
#else
constexpr bool CoreScripted = false;
#endif
#if defined(FOREVERVALIDATOR_CORE_TABLE)
constexpr bool CoreByTable = true;    // its cars wait for blocks of the map table
#else
constexpr bool CoreByTable = false;
#endif

__constant__ __align__(16) unsigned char coreConstants[sizeof(CoreConstants)];
__device__ __forceinline__ const CoreConstants &Constants() { return *reinterpret_cast<const CoreConstants *>(coreConstants); }

// The quads (16 bytes) of a record's state. own: a car's own from its first tick on: what the plain core changes, and its number and cursor. The others of
// an attempt that began at a snapshot of the baseline stay there, where the warp's cars read the same ones (CorePartial), until the present kernel gets the
// car. full: all of its members are at hand when a turn ends, so it is written in one piece.
constexpr std::uint32_t CoreStateQuads = (2u + ResumeWords<CudaCandidatePhysicsState>() + 3u) / 4u;
struct CoreQuads {
    bool own[CoreStateQuads]{}, full[CoreStateQuads]{}, idle[CoreStateQuads]{};
    constexpr CoreQuads() {
        bool there[16u * CoreStateQuads]{}, known[16u * CoreStateQuads]{};
        const auto mark = [](bool *bytes, std::uint32_t offset, std::size_t size) { for (std::size_t b = 0u; b < size; ++b) bytes[8u + offset + b] = true; };
#define CORE_ALL(offset, member) mark(there, offset, sizeof(std::declval<CudaCandidatePhysicsState &>().member));
#define CORE_NEED(offset, member) mark(known, offset, sizeof(std::declval<CudaCandidatePhysicsState &>().member));
#define CORE_HOT(offset, member) mark(known, offset, sizeof(std::declval<CudaCandidatePhysicsState &>().member)); own[(8u + offset) / 16u] = true;
#define CORE_IDLE(index) idle[index] = !CoreScripted;
#include "simulation/backends/cuda/core/cuda_core_words.inc"
        own[0] = own[(8u + offsetof(CudaCandidatePhysicsState, controlCursor)) / 16u] = true;
        own[CoreStateQuads - 1u] = true;   // (the words after the state's begin in it)
        for (std::uint32_t q = 0u; q < CoreStateQuads; ++q) {
            full[q] = own[q] && q != CoreStateQuads - 1u;
            for (std::uint32_t b = 0u; b < 16u; ++b) if (there[16u * q + b] && !known[16u * q + b]) full[q] = false;
        }
    }
};
inline constexpr CoreQuads coreQuads{};
constexpr std::uint64_t CoreOwnBits(std::uint32_t first) {
    std::uint64_t bits = 0u;
    for (std::uint32_t q = 0u; q < 64u; ++q) if (first + q < CoreStateQuads && coreQuads.own[first + q]) bits |= std::uint64_t{1} << q;
    return bits;
}
template <std::uint32_t Q> struct CoreQuad { static constexpr bool Own = coreQuads.own[Q], Full = coreQuads.full[Q], Idle = coreQuads.idle[Q]; };   // (constants of their own: device code has no table)
template <std::uint32_t K> struct CoreOwnMask { static constexpr std::uint64_t Bits = CoreOwnBits(64u * K); };
// In a record's flags: what is not its own is in its snapshot; its race is its own though.
constexpr std::uint32_t CorePartial = 8u, CoreOwnRace = 16u;
constexpr std::uint32_t CoreMeasures = 64u, CoreComes = 128u, CoreLeftAt = 24u;   // (comes: the tick with its finish is known, Refinement::estimate.estimatedNs; measures: the car's next tick has its finish, whose time is being measured: MeasureFinish; how many substeps were left there)
constexpr std::uint32_t CoreForked = 32u;   // (the record is another attempt's up to here: GoOnFromFork)

#if defined(CORE_SAYS_SAMPLES)
// The stand-in for a card on the processor: what lies in an object before a part of it is loaded. Two runs with other values there (FOREVERVALIDATOR_CORE_FILL)
// have to tell the same.
inline void CoreFill(void *at, std::size_t size) {
    static const std::uint32_t fill = std::getenv("FOREVERVALIDATOR_CORE_FILL") != nullptr ? static_cast<std::uint32_t>(std::strtoul(std::getenv("FOREVERVALIDATOR_CORE_FILL"), nullptr, 0)) : 0xe7e7e7e7u;
    for (std::size_t w = 0u; w < size / 4u; ++w) static_cast<std::uint32_t *>(at)[w] = fill;
}
#endif

// Between a candidate's state at hand and its record. What does not live from one tick to the next is not written back.
// its: the car's record, 16 bytes aligned; the state is behind its two first words. rest: the record that has the quads which are not its own.
__device__ __forceinline__ std::uint32_t Component(const uint4 &q, std::uint32_t index) { return index == 0u ? q.x : index == 1u ? q.y : index == 2u ? q.z : q.w; }
// Loads that have to be under way together stand together in the code, so many of them, in front of everything that uses them: what is loaded is put into the
// car's local memory, and the compiler can't know that this is not where the next load reads. One after the other, a car's record costs a hundred waits for memory.
constexpr std::uint32_t LoadsTogether = 8u;
__device__ __forceinline__ void CopyQuads(const std::uint32_t *from, std::uint32_t *to, std::uint32_t quads) {
    std::uint32_t q = 0u;
#pragma unroll 1
    for (; q + LoadsTogether <= quads; q += LoadsTogether) {
        uint4 four[LoadsTogether];
#pragma unroll
        for (std::uint32_t k = 0u; k < LoadsTogether; ++k) four[k] = reinterpret_cast<const uint4 *>(from)[q + k];
#pragma unroll
        for (std::uint32_t k = 0u; k < LoadsTogether; ++k) reinterpret_cast<uint4 *>(to)[q + k] = four[k];
    }
#pragma unroll 1
    for (; q < quads; ++q) reinterpret_cast<uint4 *>(to)[q] = reinterpret_cast<const uint4 *>(from)[q];
}
// (of a state's quads about half are wanted)
constexpr std::uint32_t QuadsTogether = 2u * LoadsTogether;
constexpr bool LoadedWith(std::uint32_t first, std::uint32_t quad) { return quad >= first && quad < first + QuadsTogether; }
// What is under way goes through one 'quads' for all of a state: with one for every part they were 3 KB of the stack, which the driver
// keeps for all threads that the card can hold (NVIDIA's compiler gives every local its own place).
using CoreLoads = uint4[QuadsTogether];
// Of a record the quads that are a car's own.
template <std::uint32_t First>
__device__ __forceinline__ void CopyOwnQuads(const std::uint32_t *from, std::uint32_t *to, CoreLoads &quads) {
#define CORE_QUAD(index) if constexpr (LoadedWith(First, index) && CoreQuad<index>::Own) quads[(index) % QuadsTogether] = reinterpret_cast<const uint4 *>(from)[index];
#include "simulation/backends/cuda/core/cuda_core_words.inc"
#define CORE_QUAD(index) if constexpr (LoadedWith(First, index) && CoreQuad<index>::Own) reinterpret_cast<uint4 *>(to)[index] = quads[(index) % QuadsTogether];
#include "simulation/backends/cuda/core/cuda_core_words.inc"
    if constexpr (First + QuadsTogether < CoreStateQuads) CopyOwnQuads<First + QuadsTogether>(from, to, quads);
}
// The members in the quads First, First + 1, ...
template <std::uint32_t First>
__device__ __forceinline__ void LoadCoreQuads(const std::uint32_t *its, const std::uint32_t *rest, CudaCandidatePhysicsState &s, CoreLoads &quads) {
#if defined(FOREVERVALIDATOR_CORE_WIDE)
#define CORE_QUAD(index) if constexpr (LoadedWith(First, index)) quads[(index) % QuadsTogether] = reinterpret_cast<const uint4 *>(its)[index];
#else
#define CORE_QUAD(index) if constexpr (LoadedWith(First, index)) quads[(index) % QuadsTogether] = reinterpret_cast<const uint4 *>(CoreQuad<index>::Own ? its : rest)[index];
#endif
#include "simulation/backends/cuda/core/cuda_core_words.inc"
    const auto loaded = [&](std::uint32_t offset) { return Component(quads[(8u + offset) / 16u % QuadsTogether], (2u + offset / 4u) & 3u); };
    const auto load = [&](auto &member, std::uint32_t offset) {
        using T = std::remove_reference_t<decltype(member)>;
        if constexpr (sizeof(T) == 8u) { const std::uint64_t v = loaded(offset) | std::uint64_t(loaded(offset + 4u)) << 32u; member = static_cast<T>(v); }
        else if constexpr (std::is_same_v<T, float>) member = __uint_as_float(loaded(offset));
        else if constexpr (std::is_same_v<T, bool>) member = (loaded(offset) >> (8u * (offset & 3u)) & 0xffu) != 0u;
        else if constexpr (std::is_same_v<T, CHmsCorpusId>) member = CHmsCorpusId::FromValue(loaded(offset));
        else if constexpr (sizeof(T) == 4u) member = static_cast<T>(loaded(offset));
        else member = static_cast<T>(loaded(offset) >> (8u * (offset & 3u)));
    };
#if defined(FOREVERVALIDATOR_CORE_WIDE)
#define CORE_ALL(offset, member) if constexpr (LoadedWith(First, (8u + offset) / 16u) && !CoreQuad<(8u + offset) / 16u>::Idle) load(s.member, offset);
#else
#define CORE_NEED(offset, member) if constexpr (LoadedWith(First, (8u + offset) / 16u)) load(s.member, offset);
#endif
#include "simulation/backends/cuda/core/cuda_core_words.inc"
    if constexpr (First + QuadsTogether < CoreStateQuads) LoadCoreQuads<First + QuadsTogether>(its, rest, s, quads);
}
template <bool Saving>
__device__ __forceinline__ void MoveCoreState(std::uint32_t *its, CudaCandidatePhysicsState &s, const std::uint32_t *rest = nullptr) {
    std::uint32_t part[4]{};   // (stores of 16 bytes: a car's words lie side by side)
    const auto put = [&](const auto &member, std::uint32_t offset) {
        using T = std::remove_cv_t<std::remove_reference_t<decltype(member)>>;
        const std::uint32_t c = (2u + offset / 4u) & 3u;
        if constexpr (sizeof(T) == 8u) { std::uint64_t v; memcpy(&v, &member, 8u); part[c] = static_cast<std::uint32_t>(v); part[c + 1u] = static_cast<std::uint32_t>(v >> 32u); }
        else if constexpr (std::is_same_v<T, float>) part[c] = __float_as_uint(member);
        else if constexpr (std::is_same_v<T, CHmsCorpusId>) part[c] = member.Value();
        else if constexpr (sizeof(T) == 4u) part[c] = static_cast<std::uint32_t>(member);
        else {
            const std::uint32_t shift = 8u * (offset & 3u), mask = ((1u << 8u * sizeof(T)) - 1u) << shift;
            part[c] = (part[c] & ~mask) | (static_cast<std::uint32_t>(member) << shift & mask);
        }
    };
    const auto flush = [&](std::uint32_t index) { reinterpret_cast<uint4 *>(its)[index] = {part[0], part[1], part[2], part[3]}; };
    const auto word = [&](std::uint32_t offset) -> std::uint32_t & { return its[2u + offset / 4u]; };
    const auto store = [&](const auto &member, std::uint32_t offset) {
        using T = std::remove_cv_t<std::remove_reference_t<decltype(member)>>;
        if constexpr (std::is_same_v<T, float>) word(offset) = __float_as_uint(member);
        else if constexpr (std::is_same_v<T, CHmsCorpusId>) word(offset) = member.Value();
        else if constexpr (sizeof(T) == 4u) word(offset) = static_cast<std::uint32_t>(member);
        else reinterpret_cast<unsigned char *>(&word(offset & ~3u))[offset & 3u] = static_cast<unsigned char>(member);
    };
    if constexpr (Saving && CoreWide) {   // (another kind of car changes other members, and a program may read them)
#define CORE_QUAD(index) if constexpr (index != 0u && !CoreQuad<index == 0u ? 0u : index - 1u>::Idle) flush(index - 1u); part[0] = part[1] = part[2] = part[3] = 0u;
#define CORE_ALL(offset, member) if constexpr (!CoreQuad<(8u + offset) / 16u>::Idle) put(s.member, offset);
#include "simulation/backends/cuda/core/cuda_core_words.inc"
        flush(CoreStateQuads - 1u);
    } else if constexpr (Saving) {
#define CORE_QUAD(index) if constexpr (index != 0u && CoreQuad<index == 0u ? 0u : index - 1u>::Full) flush(index - 1u); part[0] = part[1] = part[2] = part[3] = 0u;
#define CORE_NEED(offset, member) if constexpr (CoreQuad<(8u + offset) / 16u>::Full) put(s.member, offset);
#define CORE_HOT(offset, member) if constexpr (CoreQuad<(8u + offset) / 16u>::Full) put(s.member, offset); else store(s.member, offset);
#include "simulation/backends/cuda/core/cuda_core_words.inc"
    } else {
        CoreLoads quads;
        LoadCoreQuads<0u>(its, rest, s, quads);
    }
}

#if defined(CORE_SAYS_SAMPLES)
// How many ticks the core made, and why it left others to the present kernel.
struct CoreCounts { std::atomic<unsigned long long> ticks{0}, why[16]{}; ~CoreCounts() { std::fprintf(stderr, "CORE ticks %llu, left:", ticks.load()); for (auto &w : why) std::fprintf(stderr, " %llu", w.load()); std::fprintf(stderr, "\n"); } };
inline CoreCounts coreCounts;
// Members that a tick changes and that are not written back.
inline void SayUnsaved(const std::uint32_t *words, std::uint32_t stride, const CudaCandidatePhysicsState &s) {
    static std::map<std::string, int> said;
    static const bool wanted = std::getenv("FOREVERVALIDATOR_CORE_UNSAVED") != nullptr;
    if (!wanted) return;
    static const std::set<std::uint32_t> saved = [] { std::set<std::uint32_t> all;
#define CORE_HOT(offset, member) all.insert(offset);
#include "simulation/backends/cuda/core/cuda_core_words.inc"
        return all; }();
#define CORE_ALL(offset, member) { constexpr std::size_t N = sizeof(s.member) < 4u ? sizeof(s.member) : 4u; if (std::memcmp(reinterpret_cast<const char *>(&words[(offset / 4u) * std::size_t(stride)]) + (offset & 3u), &s.member, N) != 0 && saved.count(offset) == 0u && said[#member]++ == 0) std::fprintf(stderr, "UNSAVED %d %s\n", offset, #member); }
#include "simulation/backends/cuda/core/cuda_core_words.inc"
}
#endif

// The Distance target at each contact check of a tick, as DistanceCheckObserver: from a copy of the car's place, so that the
// state stays in registers.
template <typename Car>
struct CoreLook {
    static constexpr bool Looks = true;
    const DistanceCheckObserver &observer;
    CudaCandidatePhysicsState &judged;
    const Car &car;
    DistancesLater *later;   // (null: all checks are measured at once)
    __device__ __forceinline__ void Place(const CudaCandidatePhysicsState &state) const {
        judged.body.current.position = state.body.current.position;
        judged.body.current.linearSpeed = state.body.current.linearSpeed;
        judged.body.current.rotationQuat = state.body.current.rotationQuat;
    }
    __device__ __forceinline__ void operator()(const CudaCandidatePhysicsState &state) const {
        if (car.looks == 0u) return;
        Place(state);
        judged.body.current.rotation = state.body.current.rotation;
#pragma unroll
        for (std::uint32_t w = 0u; w < 4u; ++w) judged.vehicle.wheels.values[w].currentPose.translation.y = state.vehicle.wheels.values[w].currentPose.translation.y;
        if (later != nullptr) observer.Look(judged, *later); else observer(judged);
    }
};

// How far a car may come in a tick, for what is said of it before the tick: with what it gains in it. (Looked at again when the tick is over.)
__device__ __forceinline__ float FarthestInTick(const GmVec3 &speed, std::uint32_t tickMs) {
    return sqrtf(speed.x * speed.x + speed.y * speed.y + speed.z * speed.z) * (1.001f * 1.0e-3f) * static_cast<float>(tickMs) + 1.0f;
}
__device__ __noinline__ bool NearMovers(const CoreArguments &a, std::uint32_t clockMs, const GmVec3 at, float reach) {
    const std::uint32_t since = clockMs - a.moverFirstMs, row = since / a.moverStepMs;   // (at a clock without a row: all of their ways)
    const nearlist::MoverBox *const boxes = a.movers + (row < a.moverRows && row * a.moverStepMs == since ? (static_cast<std::size_t>(row) + 1u) * a.moverCount : 0u);
    const std::uint32_t count = a.moverCount;
    bool near = false;
#pragma unroll 1
    for (std::uint32_t i = 0u; i < count; ++i) {
        const nearlist::MoverBox &b = boxes[i];
        // (true for what is no number)
        near = near || !(fabsf(at.x - b.center[0]) > b.half[0] + reach || fabsf(at.y - b.center[1]) > b.half[1] + reach || fabsf(at.z - b.center[2]) > b.half[2] + reach);
    }
    return near;
}

// The end of a tick in stunts mode (vehicle::AfterContactsForStunts and cuda::stunts::Update). What it wants of the car comes by value: a car whose address somebody has would stay in
// memory in all ticks, and with conditions alone as well.
struct StuntsTick {
    GmVec3 basisX, basisZ, speed, normalSum;   // behind the tick
    std::uint32_t wheelContacts, bodyContacts, timeMs, periodMs, actionFlags;
    std::uint32_t lastChange[6];
    bool guarded;
};
// (a takeoff, a landing, the start, the end and the time limit)
__device__ __noinline__ bool EndTickWithStunts(cuda::stunts::StuntsAtHand &stunts, const GmIso4 &begun, const StuntsTick &tick) {
    struct {
        struct {
            struct { std::uint32_t bodyContactCount; GmVec3 bodyContactNormalSum, bodyContactPointSum; } contacts;
            struct { struct { bool hasBodyContact, bodyContactZPositive; float bodyContactVerticalAngle, bodyContactHorizontalAngle; } physicsCurrent; } frameHistory;
        } vehicle;
    } body{{{tick.bodyContacts, tick.normalSum, {}}, {}}};
    cuda::vehicle::after_detail::UpdateBodyContactSnapshot(body);
    const auto &frame = body.vehicle.frameHistory.physicsCurrent;
    ReplayStuntSimulationState &now = stunts.replayStuntState;
    now.tickTimeMs = tick.timeMs;
    now.inputQueryTimeOffsetMs = tick.periodMs;
    now.raceStart = (tick.actionFlags & CudaControlActionResetAtRaceStart) != 0u;
    now.finishRace = (tick.actionFlags & CudaControlActionFinishRace) != 0u;
    now.vehicleLocation = begun;
    now.forwardSpeed = cuda::collision::detail::Dot(tick.basisZ, tick.speed);
    now.sideSpeed = cuda::collision::detail::Dot(tick.basisX, tick.speed);
    now.hasWheelContact = tick.wheelContacts != 0u;
    now.hasBodyContact = frame.hasBodyContact;
    now.bodyContactVerticalAngle = frame.bodyContactVerticalAngle;
    now.bodyContactHorizontalAngle = frame.bodyContactHorizontalAngle;
    now.noGroundFrictionGuard = tick.guarded;
    static_assert(sizeof now.inputLastChangeTimeMs == sizeof tick.lastChange);
    __builtin_memcpy(&now.inputLastChangeTimeMs, tick.lastChange, sizeof tick.lastChange);
    return cuda::stunts::UpdateStateInPlace(stunts, stunts.events) == cuda::stunts::Status::Success;
}

// The end of a tick on a map with race clips or blocks that move, before anybody judges it. begun: how the tick found the body.
__device__ __noinline__ void EndTickWithClips(const CudaPackedStaticConfigurationHeader *configuration, CudaCandidatePhysicsState &state, const GmMat3 &begun, bool raceCompleted) {
    state.race.progress.raceCompleted = raceCompleted;
    state.body.write.rotation = begun;   // (magnets read it)
    cuda::race_clips::FinishStep(configuration, state, state.world.tickTimeMs);
}

__device__ __forceinline__ bool CoreOwnWord(std::uint32_t w) {   // (as a mask: no table in memory)
    static_assert(CoreStateQuads <= 320u);
    constexpr std::uint64_t M0 = CoreOwnMask<0u>::Bits, M1 = CoreOwnMask<1u>::Bits, M2 = CoreOwnMask<2u>::Bits, M3 = CoreOwnMask<3u>::Bits, M4 = CoreOwnMask<4u>::Bits;
    const std::uint32_t q = w / 4u, k = q / 64u;
    return ((k == 0u ? M0 : k == 1u ? M1 : k == 2u ? M2 : k == 3u ? M3 : M4) >> (q & 63u) & 1u) != 0u;
}

// What conditions and programs read of a car (ConditionSource, ShapesOfCar), besides its race and what no tick changes: from one state to another.
// reads: CoreReads.
__device__ __forceinline__ void CopyJudged(const CudaCandidatePhysicsState &from, CudaCandidatePhysicsState &to, std::uint32_t reads = ReadsAll) {
#define CORE_JUDGED(member) to.member = from.member
    if ((reads & ReadsPlace) != 0u) {
    CORE_JUDGED(body.current.position.x); CORE_JUDGED(body.current.position.y); CORE_JUDGED(body.current.position.z);
    CORE_JUDGED(body.current.linearSpeed.x); CORE_JUDGED(body.current.linearSpeed.y); CORE_JUDGED(body.current.linearSpeed.z);
    CORE_JUDGED(body.current.rotationQuat.x); CORE_JUDGED(body.current.rotationQuat.y); CORE_JUDGED(body.current.rotationQuat.z); CORE_JUDGED(body.current.rotationQuat.w);
    }
    if ((reads & ReadsTurned) != 0u) {
    CORE_JUDGED(body.current.angularSpeed.x); CORE_JUDGED(body.current.angularSpeed.y); CORE_JUDGED(body.current.angularSpeed.z);
    CORE_JUDGED(body.current.rotation.basisX.x); CORE_JUDGED(body.current.rotation.basisX.y); CORE_JUDGED(body.current.rotation.basisX.z);
    CORE_JUDGED(body.current.rotation.basisY.x); CORE_JUDGED(body.current.rotation.basisY.y); CORE_JUDGED(body.current.rotation.basisY.z);
    CORE_JUDGED(body.current.rotation.basisZ.x); CORE_JUDGED(body.current.rotation.basisZ.y); CORE_JUDGED(body.current.rotation.basisZ.z);
    }
    if ((reads & ReadsVehicle) == 0u) return;
    CORE_JUDGED(vehicle.controls.forcedLowSpeedFriction); CORE_JUDGED(vehicle.controls.steeringControl); CORE_JUDGED(vehicle.controls.lowSpeedGateA); CORE_JUDGED(vehicle.controls.lowSpeedGateB);
    CORE_JUDGED(vehicle.contacts.lateralSlowDownContactActive);
    CORE_JUDGED(vehicle.engine.useLowSpeedGateB); CORE_JUDGED(vehicle.engine.gearIndex); CORE_JUDGED(vehicle.engine.engineInputMemory);
    CORE_JUDGED(vehicle.radiusSteering.steerAngle);
    CORE_JUDGED(vehicle.turbo.type); CORE_JUDGED(vehicle.turbo.type2Phase); CORE_JUDGED(vehicle.turbo.impulseScale);
    CORE_JUDGED(vehicle.gearedDrive.burnoutPhase);
#define CORE_JUDGED_WHEEL(w) CORE_JUDGED(vehicle.wheels.values[w].currentPose.translation.y); CORE_JUDGED(vehicle.wheels.values[w].realTime.contactPresent); \
    CORE_JUDGED(vehicle.wheels.values[w].realTime.slipping); CORE_JUDGED(vehicle.wheels.values[w].realTime.contactMaterial)
    CORE_JUDGED_WHEEL(0); CORE_JUDGED_WHEEL(1); CORE_JUDGED_WHEEL(2); CORE_JUDGED_WHEEL(3);
#undef CORE_JUDGED_WHEEL
#undef CORE_JUDGED
}

#if !defined(FOREVERVALIDATOR_CORE_SCRIPTED)
// A tick that begins with a respawn. The car's record stays the tick's begin (the present kernel makes the whole tick if it is not one for the core); 'whole'
// becomes all of the car behind the respawn, and 'changed' tells which words of it are others than the record's: those that are not the core's own go there with the car (KeepRespawn).
// How often it was placed anew is returned.
constexpr std::uint32_t CoreCarWords = ResumeWords<CudaCandidatePhysicsState>();
__device__ __noinline__ std::uint32_t RespawnAtBegin(const std::uint32_t *its, CudaCandidatePhysicsState &whole, const CudaPackedStaticConfigurationHeader *configuration, const CudaControlTick &tick, std::uint32_t *changed) {
    auto *const words = reinterpret_cast<std::uint32_t *>(&whole);
    cuda::race::LoadWords(its + 2u, words, CoreCarWords);
    ApplyControlPrefix(whole, tick);
    if (!whole.firstStep) cuda::race_clips::PrepareStep(whole, tick, configuration);
    whole.vehicle.mobil.absorbContactEnabled = true;
    whole.vehicle.mobil.physicsUpdatesEnabled = (tick.actionFlags & CudaControlActionSuppressVehicleForceCallbacks) == 0u;
    std::uint32_t count = 0u;
#pragma unroll 1
    for (std::uint32_t respawn = 0u; respawn < tick.respawnAtCheckpointCount; ++respawn) if (cuda::race_clips::Respawn(whole, configuration, tick)) ++count;
    whole.incrementalRespawnCount += count;
#pragma unroll 1
    for (std::uint32_t w = 0u; w < CoreCarWords; w += 32u) {
        std::uint32_t bits = 0u;
#pragma unroll 1
        for (std::uint32_t b = 0u; b < 32u && w + b < CoreCarWords; ++b) bits |= (words[w + b] != its[2u + w + b] ? 1u : 0u) << b;
        changed[w / 32u] = bits;
    }
    return count;
}
__device__ __noinline__ void KeepRespawn(std::uint32_t *its, const CudaCandidatePhysicsState &whole, const std::uint32_t *changed) {
    const auto *const words = reinterpret_cast<const std::uint32_t *>(&whole);
#pragma unroll 1
    for (std::uint32_t w = 0u; w < CoreCarWords; ++w) if ((changed[w / 32u] >> (w & 31u) & 1u) != 0u && !CoreOwnWord(2u + w)) its[2u + w] = words[w];
}
// (member by member: the car at hand stays in registers)
__device__ __forceinline__ void TakeRespawned(const CudaCandidatePhysicsState &whole, CudaCandidatePhysicsState &s) {
#if defined(FOREVERVALIDATOR_CORE_WIDE)
#define CORE_ALL(offset, member) if constexpr (!CoreQuad<(8u + offset) / 16u>::Idle) s.member = whole.member;
#else
#define CORE_NEED(offset, member) s.member = whole.member;
#endif
#include "simulation/backends/cuda/core/cuda_core_words.inc"
}
#endif

// Objects one after another in a record, from word At on, 16 bytes at a time.
template <bool Saving>
struct CoreRest {
    std::uint32_t *its;
    template <std::uint32_t At, std::uint32_t Bytes, typename T>
    __device__ __forceinline__ void Move(T &value) const {
        constexpr std::uint32_t Words = (Bytes + 3u) / 4u;
        static_assert(alignof(T) >= 4u);   // (said to the compiler below: it copies byte by byte otherwise)
        unsigned char *const bytes = static_cast<unsigned char *>(__builtin_assume_aligned(&value, alignof(T)));
        const auto size = [](std::uint32_t w) { return Bytes - 4u * w < 4u ? Bytes - 4u * w : 4u; };
        constexpr std::uint32_t First = At / 4u, Quads = (At + Words - 1u) / 4u + 1u - First;
#pragma unroll
        for (std::uint32_t from = 0u; from < Quads; from += LoadsTogether) {
            uint4 fours[LoadsTogether]{};
#pragma unroll
            for (std::uint32_t k = 0u; k < LoadsTogether; ++k) if (!Saving && from + k < Quads) fours[k] = reinterpret_cast<const uint4 *>(its)[First + from + k];
#pragma unroll
            for (std::uint32_t k = 0u; k < LoadsTogether; ++k) {
                if (from + k >= Quads) continue;
                const std::uint32_t q = First + from + k;
                std::uint32_t part[4]{};
                const bool whole = 4u * q >= At && 4u * q + 3u < At + Words;
#pragma unroll
                for (std::uint32_t c = 0u; c < 4u; ++c) {
                    const std::uint32_t w = 4u * q + c - At;
                    if (w >= Words) continue;
                    if (!Saving) { const std::uint32_t one = Component(fours[k], c); memcpy(bytes + 4u * w, &one, size(w)); }
                    else {
                        memcpy(&part[c], bytes + 4u * w, size(w));
                        if (!whole) its[4u * q + c] = part[c];
                    }
                }
                if (Saving && whole) reinterpret_cast<uint4 *>(its)[q] = {part[0], part[1], part[2], part[3]};
            }
        }
    }
};
// lines: of a program as the target, whose lines the best has.
template <bool Saving>
__device__ __noinline__ void MoveCoreRest(
        std::uint32_t *its, std::uint32_t lines, CandidateInputCursor &inputCursor, CudaSearchInputEvent &nextEvent, DeviceControlState &controlState, DeviceSample &localBest,
        experimental::VelocityHold &velocityHold, std::uint32_t &evaluationIndex, std::uint32_t &flags) {
    constexpr std::uint32_t A = 2u + ResumeWords<CudaCandidatePhysicsState>(), B = A + ResumeWords<CandidateInputCursor>(), C = B + ResumeWords<CudaSearchInputEvent>(),
                            D = C + ResumeWords<DeviceControlState>(), E = D + ResumeWords<DeviceSample>(), F = E + ResumeWords<experimental::VelocityHold>();
    const CoreRest<Saving> rest{its};
    rest.template Move<A, sizeof inputCursor>(inputCursor);
    rest.template Move<B, sizeof nextEvent>(nextEvent);
    rest.template Move<C, sizeof controlState>(controlState);
    // (only programs as the target have more in it: the others leave that as it was made)
    rest.template Move<D, offsetof(DeviceSample, objectiveScores)>(localBest);
    if constexpr (CoreJudges) {
        constexpr std::uint32_t Scores = D + offsetof(DeviceSample, objectiveScores) / 4u, Values = D + offsetof(DeviceSample, metricValues) / 4u;
        static_assert(offsetof(DeviceSample, objectiveScores) % 4u == 0u && offsetof(DeviceSample, metricValues) % 4u == 0u);
        const auto move = [](std::uint32_t *at, double &value) {
            std::uint32_t halves[2];
            if (Saving) { memcpy(halves, &value, sizeof halves); at[0] = halves[0]; at[1] = halves[1]; }
            else { halves[0] = at[0]; halves[1] = at[1]; memcpy(&value, halves, sizeof halves); }
        };
#pragma unroll 1
        for (std::uint32_t i = 0u; i < lines; ++i) { move(its + Scores + 2u * i, localBest.objectiveScores[i]); move(its + Values + 2u * i, localBest.metricValues[i]); }
    }
    rest.template Move<E, sizeof velocityHold>(velocityHold);
    rest.template Move<F, 4u>(evaluationIndex);
    rest.template Move<F + 1u, 4u>(flags);
}

__device__ __forceinline__ CheckpointProgressBefore ProgressOf(const CudaCandidatePhysicsState &state) {
    const auto &progress = state.race.progress;
    return {progress.currentLapCheckpointCount, progress.totalCheckpointEventCount, progress.completedLapCount, progress.finishCount};
}
__device__ __forceinline__ bool SameProgress(const CheckpointProgressBefore &a, const CheckpointProgressBefore &b) {
    return a.lapCheckpoints == b.lapCheckpoints && a.events == b.events && a.laps == b.laps && a.finishes == b.finishes;
}

// What a candidate's programs remember of its latest ticks: the present one, and the one of its record (kept: when it was written).
__device__ __forceinline__ experimental::TemporalHistory *HistoryOf(const CoreArguments &a, std::uint32_t slot, bool kept = false) {
    return reinterpret_cast<experimental::TemporalHistory *>(a.temporalWords + static_cast<std::size_t>(slot) * a.temporalStride + (kept ? a.temporalStride / 2u : 0u));
}
// (Functions of their own get 'passed', the copy of the kernel's arguments that is on the stack, never the arguments themselves: once the address of those is anywhere,
// the compiler reads all of them from the stack, in all of the kernel.)
__device__ __noinline__ void CopyHistory(const CoreArguments &a, std::uint32_t slot, bool back) {
    const auto *const from = reinterpret_cast<const std::uint64_t *>(HistoryOf(a, slot, back)); auto *const to = reinterpret_cast<std::uint64_t *>(HistoryOf(a, slot, !back));
    for (std::uint32_t i = 0u; i < a.temporalStride / 2u; ++i) to[i] = from[i];
}

// A history with few values stays with the car while it drives, and the card's own memory has it as it was when the car's record was written. (Read and written there on
// every tick it cost an RTX 5060 as much as half a tick of the car.)
constexpr std::uint32_t HistoryHeadWords = static_cast<std::uint32_t>(experimental::TemporalHistory::Bytes(0u) / sizeof(std::uint64_t)), HistoryValueWords = experimental::kTemporalScalarSamples,
                        ShortHistoryValues = 3u, ShortHistoryWords = HistoryHeadWords + ShortHistoryValues * HistoryValueWords;
static_assert(HistoryHeadWords % 2u == 1u && ShortHistoryWords * sizeof(std::uint64_t) == experimental::TemporalHistory::Bytes(ShortHistoryValues));
struct alignas(16) ShortHistory { std::uint64_t words[ShortHistoryWords + 1u]; };
template <bool Saving, std::uint32_t Quads>
__device__ __forceinline__ void MoveHistoryQuads(uint4 *record, std::uint64_t *here) {
    uint4 v[Quads];   // (all of them under way at once)
#pragma unroll
    for (std::uint32_t q = 0u; q < Quads; ++q) if (Saving) memcpy(&v[q], here + 2u * q, sizeof v[q]); else v[q] = record[q];
#pragma unroll
    for (std::uint32_t q = 0u; q < Quads; ++q) if (Saving) record[q] = v[q]; else memcpy(here + 2u * q, &v[q], sizeof v[q]);
}
template <bool Saving>
__device__ __noinline__ void MoveShortHistory(std::uint64_t *record, ShortHistory &here, std::uint32_t values) {
    auto *const fours = reinterpret_cast<uint4 *>(record);
    MoveHistoryQuads<Saving, HistoryHeadWords / 2u>(fours, here.words);
    // (the values' last word is alone, as the head's is without any)
    for (std::uint32_t q = HistoryHeadWords / 2u, end = q + values * (HistoryValueWords / 2u); q < end; q += 8u) MoveHistoryQuads<Saving, 8u>(fours + q, here.words + 2u * q);
    const std::uint32_t last = HistoryHeadWords + values * HistoryValueWords - 1u;
    if constexpr (Saving) record[last] = here.words[last]; else here.words[last] = record[last];
}
// What most reads of the latest ticks ask on every tick goes without the interpreter: a speed of the car's, alone or against a number.
__device__ __forceinline__ bool SpeedAlone(const CudaSearchConditionInstruction &use, const CudaCandidatePhysicsState &state, double *speed) {
    if (use.opcode != CudaSearchConditionOpcode::Scalar) return false;
    if (use.value == CudaSearchConditionValue::Speed) *speed = ConditionLength(state.body.current.linearSpeed);
    else if (use.value == CudaSearchConditionValue::LocalSpeed) *speed = ConditionLength(ConditionLocalSpeed(state.body.current));
    else return false;
    return isfinite(*speed);
}
__device__ __forceinline__ bool ShortExpression(const CudaSearchConditionInstruction *body, std::uint32_t count, const CudaCandidatePhysicsState &state, double *value) {
    if ((count != 1u && count != 3u) || (count == 3u && body[1].opcode != CudaSearchConditionOpcode::Constant) || !SpeedAlone(body[0], state, value)) return false;
    if (count == 1u) return true;
    const double speed = *value, number = body[1].x;
    switch (body[2].opcode) {
    case CudaSearchConditionOpcode::Greater: *value = speed > number ? 1.0 : 0.0; return true;
    case CudaSearchConditionOpcode::Less: *value = speed < number ? 1.0 : 0.0; return true;
    case CudaSearchConditionOpcode::GreaterOrEqual: *value = speed >= number ? 1.0 : 0.0; return true;
    case CudaSearchConditionOpcode::LessOrEqual: *value = speed <= number ? 1.0 : 0.0; return true;
    default: return false;
    }
}
// AdvanceTemporalHistory for a history that is with the car.
__device__ __noinline__ void AdvanceShortHistory(
        const CudaSearchEvaluatorConfiguration &evaluator, const CudaSearchConditionInstruction *condition, const CudaCandidatePhysicsState &state, std::int64_t publicTime,
        std::uint32_t tickDurationMs, bool observeTarget, const double *previous, std::int64_t stuntPoints, experimental::TemporalHistory &history) {
    history.ticks.Begin(publicTime, tickDurationMs, evaluator.temporalPredicateCount);
    if (evaluator.temporalScalarCount != 0u) history.scalars.Begin(publicTime, tickDurationMs, evaluator.temporalScalarCount);
    const std::uint32_t ofCondition = evaluator.temporalConditionReads, count = ofCondition + (observeTarget ? evaluator.temporalScriptedReads : 0u);
    for (std::uint32_t i = 0u; i < count; ++i) {
        const auto &instruction = (i < ofCondition ? condition : evaluator.scriptedInstructions)[evaluator.temporalReads[i]];
        const auto slot = static_cast<std::uint32_t>(instruction.value), length = static_cast<std::uint32_t>(instruction.z);
        double value = 0.0;
        bool valid = true, holds = false;
        if (instruction.opcode != CudaSearchConditionOpcode::SumTicks && instruction.opcode != CudaSearchConditionOpcode::MaxTicks && instruction.opcode != CudaSearchConditionOpcode::TickAgo &&
            SpeedComparison(&instruction + 1, length, state, &holds)) {
            value = holds ? 1.0 : 0.0;
        } else if (!ShortExpression(&instruction + 1, length, state, &value)) {
            const auto sample = EvaluateExpression(&instruction + 1, length, state, 0u, 0.0, 0.0, 0.0, static_cast<double>(publicTime), previous, &evaluator, stuntPoints, &history);
            valid = sample.valid;
            value = sample.value;
        }
        if (instruction.opcode == CudaSearchConditionOpcode::TicksAtLeast) history.ticks.Record(slot, valid, valid && value != 0.0);
        else if (instruction.opcode == CudaSearchConditionOpcode::FirstTick) history.ticks.RecordFirst(slot, valid && value != 0.0);
        else history.scalars.Record(slot, valid, value);
    }
}

// The inputs of a candidate that begins with another's record, as if it had driven up to there itself.
__device__ __noinline__ bool TakeOwnInputs(
        const CoreArguments &a, std::uint32_t slot, std::uint32_t tickIndex, CandidateInputCursor &inputCursor, CudaSearchInputEvent &nextEvent, DeviceControlState &controlState, DeviceSample &localBest) {
    const std::uint32_t eventCount = a.eventCounts[slot];
    bool hasNextEvent = eventCount != 0u && inputCursor.Next(&nextEvent);
    if (tickIndex == 0u) return hasNextEvent;
    const std::int64_t doneTime = a.branchTimeMs + static_cast<std::int64_t>(tickIndex) * a.tickDurationMs - a.mutableFromTimeMs;
    // (its inputs so far move the car as the other's, but need not be the same ones: what is held under them shows later)
    controlState = *a.mutableBoundaryControls;
    while (hasNextEvent && nextEvent.timeMs <= doneTime) {
        ApplyControlEvent(controlState, nextEvent, a.mutableFromTimeMs);
        hasNextEvent = inputCursor.Next(&nextEvent);
    }
    if (localBest.valid) {
        localBest.candidateId = a.firstCandidateId + slot;
        localBest.candidateSlot = slot;
        localBest.eventCount = eventCount;
        localBest.logicalOrder = 1u + static_cast<std::uint64_t>(slot) * a.evaluationTickCount + localBest.evaluationTick;
        localBest.mutation = true;
    }
    return hasNextEvent;
}
__device__ __forceinline__ CandidateInputCursor OwnInputs(const CoreArguments &a, std::uint32_t slot) {
    return CandidateInputCursor(
            a.baselineInputs, a.baselineInputCount, a.candidateEvents == nullptr ? nullptr : a.candidateEvents + static_cast<std::uint64_t>(slot) * a.eventCapacity,
            a.candidateInputValues, a.compactInputOffsets, a.compactRandomSteeringPipeline, a.compactEditPipeline, a.sparseMutationPipeline,
            a.candidateEdits, a.sparseCandidateEvents, a.eventCounts[slot], slot, a.candidateCount);
}

// The tick in which the car at hand is next to leave its record to another attempt.
__device__ __forceinline__ std::uint32_t NextFork(const CoreArguments &a, std::uint32_t slot) {
    const std::uint32_t next = a.firstForks[slot];
    if (next >= a.candidateCount) return UINT32_MAX;
    const std::uint64_t fork = a.forks[next];
    return fork >> (ForkSlotBits + ForkTickBits) == slot ? static_cast<std::uint32_t>(fork >> ForkSlotBits) & ((1u << ForkTickBits) - 1u) : UINT32_MAX;
}
// (who gives or takes a number writes or finds the lane behind it at once: nobody waits long)
__device__ __forceinline__ std::uint32_t WrittenBy(const std::uint32_t *at) {
    std::uint32_t it = UINT32_MAX;
    while (it == UINT32_MAX) it = *reinterpret_cast<const volatile std::uint32_t *>(at);
    return it;
}
// The next number below 'end', which may grow meanwhile (none: UINT32_MAX).
__device__ __forceinline__ std::uint32_t Counted(std::uint32_t &count, const std::uint32_t &end) {
    std::uint32_t next = *reinterpret_cast<volatile std::uint32_t *>(&count);
    for (;;) {
        if (next >= *reinterpret_cast<const volatile std::uint32_t *>(&end)) return UINT32_MAX;
        const std::uint32_t was = atomicCAS(&count, next, next + 1u);
        if (was == next) return next;
        next = was;
    }
}
__device__ __forceinline__ std::uint32_t FreeLane(const CoreArguments &a) {   // (none: UINT32_MAX)
    const std::uint32_t next = Counted(a.freeLanes[0], a.freeLanes[1]);
    return next != UINT32_MAX ? WrittenBy(a.freeLanes + 2u + next) : UINT32_MAX;
}
__device__ __forceinline__ void GiveLane(const CoreArguments &a, std::uint32_t lane) {
    *reinterpret_cast<volatile std::uint32_t *>(a.resumeWords + lane) = ResumeLater;
    __threadfence();
    *reinterpret_cast<volatile std::uint32_t *>(a.freeLanes + 2u + atomicAdd(a.freeLanes + 1u, 1u)) = lane;
}
__device__ __forceinline__ bool HasKeptLane(const CoreArguments &a, std::uint32_t slot) { return HasForks(a) && a.parents[slot] < DrivesAlone; }
// Leaves the record, which is as the car is now, to those that do something else from this tick on.
__device__ __noinline__ std::uint32_t LeaveToOthers(const CoreArguments &a, const std::uint32_t *its, std::uint32_t slot, std::uint32_t tickIndex, std::uint32_t flagsAt) {
    std::uint32_t next = NextFork(a, slot);
    while (next == tickIndex) {
        const std::uint32_t fork = a.firstForks[slot]++, lane = FreeLane(a), other = static_cast<std::uint32_t>(a.forks[fork]) & ((1u << ForkSlotBits) - 1u);
        next = NextFork(a, slot);
        a.drivers[other] = other;
        a.driving[other] = true;
        *a.goesOn = 1u;
        if (lane == UINT32_MAX) {
            a.parents[other] = DrivesAlone;
            __threadfence();
            *reinterpret_cast<volatile std::uint32_t *>(a.alone + atomicAdd(a.more, 1u)) = other;
            continue;
        }
        std::uint32_t *const to = CoreRecordAt(a.resumeWords, a.lanes, a.recordWords, lane);
        CopyQuads(its, to, (CoreStunts && a.stunts ? CoreStuntsNow : a.recordWords) / 4u);   // (what the ticks of a turn push is no part of it)
        to[flagsAt] |= CoreForked;
        if (a.finishCheckpointTicks != nullptr) a.finishCheckpointTicks[other] = FinishCheckpointInvalidTick;
        a.who[lane] = other;
        __threadfence();
        *reinterpret_cast<volatile std::uint32_t *>(a.resumeWords + lane) = ResumePaused;
    }
    return next;
}
// How many lines a program as the target has in an attempt's best.
__device__ __forceinline__ std::uint32_t LinesInBest(const CoreArguments &a) {
    return CoreJudges && a.evaluator->kind == CudaSearchEvaluatorKind::Scripted ? scripted_lines::InSample(a.evaluator->scriptedObjectiveCount) : 0u;
}
// The first turn of such an attempt.
__device__ __noinline__ void GoOnFromFork(const CoreArguments &a, std::uint32_t *its, std::uint32_t slot) {
    CandidateInputCursor before = OwnInputs(a, slot), inputCursor = before;
    CudaSearchInputEvent nextEvent{};
    DeviceControlState controlState;
    DeviceSample localBest;
    experimental::VelocityHold velocityHold;
    std::uint32_t evaluationIndex = 0u, flags = 0u;
    MoveCoreRest<false>(its, LinesInBest(a), before, nextEvent, controlState, localBest, velocityHold, evaluationIndex, flags);
    nextEvent = CudaSearchInputEvent{};
    const bool hasNextEvent = TakeOwnInputs(a, slot, its[1], inputCursor, nextEvent, controlState, localBest);
    its[2u + offsetof(CudaCandidatePhysicsState, candidateId) / 4u] = static_cast<std::uint32_t>(a.firstCandidateId + slot);
    flags = (flags & ~(1u | CoreForked)) | (hasNextEvent ? 1u : 0u);
    MoveCoreRest<true>(its, LinesInBest(a), inputCursor, nextEvent, controlState, localBest, velocityHold, evaluationIndex, flags);
}

// A candidate's record as it begins (as SimulateSearchCandidatesKernel's): the branch or one of the baseline's snapshots, its own
// inputs, nothing scored. False: it can't be driven at all.
// cuda::finish::RefineTransition by the core's own substeps: the tick with the finish is driven again and again from its begin, each time up to another place
// within the substep that has the finish, which the bisection asks for next. What it knows is in the attempt's Refinement (the substep's begin, and
// between which two times the finish is), so that it goes on in the next launch.
struct FinishTry { float step; bool goesOn, found; };   // (the substep's length; neither: the attempt has no finish that counts)
__device__ __noinline__ FinishTry MeasureFinish(const CoreArguments &a, std::uint32_t slot, std::uint32_t tickTimeMs, std::uint32_t substeps, float split, float last, bool tried, bool finished) {
    const auto real = [](std::uint64_t bits) { double value; __builtin_memcpy(&value, &bits, 8u); return value; };
    const auto bits = [](double value) { std::uint64_t bits; __builtin_memcpy(&bits, &value, 8u); return bits; };
    const DeviceSample &incumbent = a.candidateBestSamples[0];
    const std::uint64_t before = static_cast<std::uint64_t>(a.prestartDurationMs) * 1000000u, least = incumbent.preciseFinish ? before + static_cast<std::uint64_t>(incumbent.score) : ~std::uint64_t{0};
    const cuda::finish::EarlierFinishes earlier{a.finishBests, cuda::finish::EarlierFinishes::GroupOf(slot, a.candidateCount)};
    auto &kept = a.finishRefinements[slot].estimate;
    double begin = real(kept.estimatedNs), lower = real(kept.lowerBoundNs), upper = real(kept.upperBoundNs);
    const auto late = [&] { return lower >= static_cast<double>(least) || lower >= static_cast<double>(earlier.Bound()); };
    const FinishTry none{0.0f, false, false};
    if (!tried && kept.upperBoundNs == 0u) {
        double elapsed = 0.0;
#pragma unroll 1
        for (std::uint32_t k = 0u; k < substeps; ++k) elapsed += static_cast<double>(split);
        begin = lower = static_cast<double>(cuda::finish::TickStartNanoseconds(tickTimeMs)) + elapsed * 1000000000.0;
        upper = lower + static_cast<double>(last) * 1000000000.0;
        if (late()) return none;
        earlier.Finishes(static_cast<std::uint64_t>(ceil(upper)));
    }
    float step = 0.0f;
    for (;;) {
        const std::uint64_t from = static_cast<std::uint64_t>(floor(lower)), to = static_cast<std::uint64_t>(ceil(upper));
        if ((to >= from && to - from <= 1u) || to == 0u || from + 1u >= to) {
            if (upper > static_cast<double>(least)) return none;   // (at the very time it can still win with fewer inputs)
            // (what cannot be: the refinement's kernel says it)
            if (from >= to || to - from > 1u || from < before || to < before) return {0.0f, true, true};
            kept.lowerBoundNs = from; kept.upperBoundNs = kept.estimatedNs = to;
            a.finishRefinements[slot].present = true;
            return {0.0f, false, true};
        }
        const std::uint64_t at = from + 1u + (to - 1u - (from + 1u)) / 2u;
        if (!tried) {
            step = static_cast<float>((static_cast<double>(at) - begin) / 1000000000.0);
            if (step > 0.0f) break;
            finished = false;
        }
        if (finished) {
            upper = static_cast<double>(at);
            earlier.Finishes(at);
        } else {
            lower = static_cast<double>(at);
        }
        if (late()) return none;
        tried = false;
    }
    kept.estimatedNs = bits(begin); kept.lowerBoundNs = bits(lower); kept.upperBoundNs = bits(upper);
    return {step, true, false};
}

__device__ __noinline__ bool BeginCoreCandidate(const CoreArguments &a, std::uint32_t lane, std::uint32_t slot, double lastImprovingTimeMs) {
    if (!ValidPackedInputs(a.scene, Constants().any.configuration) || a.branchState->schemaVersion != CudaCandidateState::SchemaVersion ||
        a.branchState->vehicle.wheels.count != cuda::facts::WheelCount(a.branchState->vehicle)) {
        a.statuses[slot] = DeviceCandidateStatus::UnsupportedPhysicsTransition;
        return false;
    }
    constexpr std::uint32_t StateWords = ResumeWords<CudaCandidatePhysicsState>();
    const std::uint64_t candidateId = a.firstCandidateId + slot;
    std::uint32_t *const to = CoreRecordAt(a.resumeWords, a.lanes, a.recordWords, lane);
    const std::uint32_t snapshot = a.snapshots.count == 0u ? 0u : a.snapshots.At(slot);
    const std::uint32_t *const there = a.snapshots.words + static_cast<std::size_t>(snapshot) * a.snapshots.recordWords;
    const std::uint32_t tickIndex = snapshot != 0u ? there[1] : 0u;
    if constexpr (CoreJudges) if (a.temporalWords != nullptr) {
        if (snapshot != 0u) a.snapshots.CopyHistory(snapshot, a.temporalStride / 2u, HistoryOf(a, slot));
        else HistoryOf(a, slot)->Clear();
    }
    if (a.finishCheckpointTicks != nullptr) a.finishCheckpointTicks[slot] = FinishCheckpointInvalidTick;
    // (it begins too late for a better time than the best one)
    if (tickIndex != 0u && a.evaluator->conditionWindowCount == 0u &&
        static_cast<double>(a.branchTimeMs + static_cast<std::int64_t>(tickIndex) * a.tickDurationMs) >= lastImprovingTimeMs) {
        a.candidateBestSamples[slot + 1u] = DeviceSample{};
        return false;
    }
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
    cuda::core::StartScripts(a.scripts, a.snapshots.ScriptsAt(snapshot, a.scripts.start), slot);
#endif
    if (snapshot == 0u) {
        const auto *const state = reinterpret_cast<const std::uint32_t *>(static_cast<const CudaCandidatePhysicsState *>(a.branchState));
        for (std::uint32_t w = 0u; w + 1u < StateWords; w += 2u) *reinterpret_cast<std::uint64_t *>(to + 2u + w) = *reinterpret_cast<const std::uint64_t *>(state + w);
        if (StateWords % 2u != 0u) to[1u + StateWords] = state[StateWords - 1u];
    } else if constexpr (CoreWide) {
        CopyQuads(there, to, CoreStateQuads);
    } else {
#if defined(CORE_SAYS_SAMPLES)   // (whoever reads there what is not the car's own shall be seen)
        CoreFill(to, 16u * CoreStateQuads);
#endif
        CoreLoads quads;
        CopyOwnQuads<0u>(there, to, quads);
    }
    to[1] = tickIndex;
    to[2u + offsetof(CudaCandidatePhysicsState, candidateId) / 4u] = static_cast<std::uint32_t>(candidateId);
    CandidateInputCursor inputCursor = OwnInputs(a, slot);
    CudaSearchInputEvent nextEvent{};
    DeviceControlState controlState = *a.mutableBoundaryControls;
    DeviceSample localBest;
    experimental::VelocityHold velocityHold;
    std::uint32_t evaluationIndex = 0u, flags = (a.evaluator->conditionWindowsMetBefore & 0xffffu) << 8u;
    if (snapshot != 0u) {
        CandidateInputCursor its = inputCursor;
        MoveCoreRest<false>(const_cast<std::uint32_t *>(there), LinesInBest(a), its, nextEvent, controlState, localBest, velocityHold, evaluationIndex, flags);
    }
    const bool hasNextEvent = TakeOwnInputs(a, slot, tickIndex, inputCursor, nextEvent, controlState, localBest);
    flags = (flags & ~1u) | (hasNextEvent ? 1u : 0u) | (!CoreWide && snapshot != 0u ? CorePartial : 0u);
    MoveCoreRest<true>(to, LinesInBest(a), inputCursor, nextEvent, controlState, localBest, velocityHold, evaluationIndex, flags);
    if (CoreStunts && a.stunts) {
        const std::uint32_t *const from = snapshot != 0u ? there + CoreStuntsAt : reinterpret_cast<const std::uint32_t *>(&a.branchState->stunts);
        cuda::race::LoadWords(from, to + CoreStuntsAt, CoreStuntWords - 1u);
        to[CoreStuntsAt + CoreStuntWords - 1u] = snapshot != 0u ? from[CoreStuntWords - 1u] : a.branchState->stuntEvents.count;
    }
    return true;
}

}  // namespace

// 0: a launch ends when all cars had their turn, with blocks that wait for the last ones.
#if !defined(FOREVERVALIDATOR_CORE_MORE)
#define FOREVERVALIDATOR_CORE_MORE 1
#endif
#if !defined(FOREVERVALIDATOR_CORE_FULL)
#define FOREVERVALIDATOR_CORE_FULL 24   // (such a second turn is for warps with so many cars)
#endif
// How many cars of a warp have to be missing before it takes new ones.
#if !defined(FOREVERVALIDATOR_CORE_REFILL)
#define FOREVERVALIDATOR_CORE_REFILL 1
#endif

// All cars at hand have their turn one warp after the other, in the order that puts neighbours together, until the launch's time is
// up; the next launch goes on behind the last one that had its turn, and makes a new order when all had theirs.
// The cars of a warp go through the loop together, one substep a round. Each has its own attempt; one whose attempt is over takes
// the next of the batch. When the turn is over the ticks that have begun are finished, and the cars wait in their records.
#if defined(__HIP_PLATFORM_AMD__)
#if !defined(FOREVERVALIDATOR_CORE_ENTRY_CALLS)
#define FOREVERVALIDATOR_CORE_ENTRY_CALLS __noinline__
#endif
static __device__ FOREVERVALIDATOR_CORE_ENTRY_CALLS void SearchCore(const CoreArguments &a) {
#else
#if FOREVERVALIDATOR_CORE_STEP != 1 && !defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR)
extern __shared__ __align__(16) unsigned char coreNears[];   // a nearlist::Block for each warp (given at the launch: a kernel's own may take 48 KB)
#endif
#if defined(FOREVERVALIDATOR_CORE_TABLE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
// (Cards before the RTX 30 never go by the table: the executor's PrepareCore. So there is nothing to compile for them.)
__global__ void SimulateSearchCoreKernel(const CoreArguments) {}
template <typename> __device__ void NoSearchCore(const CoreArguments a) {
#else
__global__ __launch_bounds__(CoreBlockSize * nearlist::StepWarps, FOREVERVALIDATOR_CORE_MINIMUM_BLOCKS) void SimulateSearchCoreKernel(const CoreArguments a) {
#endif
#endif
    constexpr std::uint32_t Everyone = 0xffffffffu;
    constexpr std::uint32_t StateWords = ResumeWords<CudaCandidatePhysicsState>();
    constexpr std::uint32_t BestAt = 2u + StateWords + ResumeWords<CandidateInputCursor>() + ResumeWords<CudaSearchInputEvent>() + ResumeWords<DeviceControlState>();
#if FOREVERVALIDATOR_CORE_STEP == 1
    __shared__ nearlist::Block near;
#else
#if defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR)
    __align__(16) __shared__ unsigned char coreNears[nearlist::SharedBytes];
#endif
    nearlist::Block &near = reinterpret_cast<nearlist::Block *>(coreNears)[threadIdx.x >> 5u];
#endif
    nearlist::Steps steps;
#if FOREVERVALIDATOR_CORE_STEP != 1
    nearlist::ClearCommon(reinterpret_cast<nearlist::Block *>(coreNears));
    // (fewer warps of cars than all blocks have places: every block gets as many)
    if ((threadIdx.x >> 5u) * gridDim.x + blockIdx.x >= a.lanes / CoreBlockSize) { nearlist::Steps::Rest(); return; }
#endif
    constexpr std::uint32_t stride = 1u;   // (of a record's words)
    const std::uint32_t warps = a.order != nullptr ? *a.warps : a.lanes / CoreBlockSize;
    const std::uint64_t started = a.limits.time != 0u ? SliceTimer() : 0u;
    const auto *scene = static_cast<const CudaPackedSceneHeader *>(a.scene);
    const auto *const configuration = reinterpret_cast<const CudaPackedStaticConfigurationHeader *>(Constants().configuration);
    [[maybe_unused]] const auto *const whole = static_cast<const CudaPackedStaticConfigurationHeader *>(Constants().any.configuration);
    const CudaSearchEvaluatorKind kind = a.evaluator->kind;
    const bool maximize = MaximizesScore(kind, a.evaluator->optionFlags);
    const bool holdVelocity = kind == CudaSearchEvaluatorKind::Velocity && (a.evaluator->optionFlags & experimental::kVelocityHoldOptionFlag) != 0u;
    // (a finish is the present kernel's, a checkpoint is looked at when the car takes one)
    const bool judges = kind != CudaSearchEvaluatorKind::FinishTime && kind != CudaSearchEvaluatorKind::CheckpointEvent;
    const bool entersOnce = kind == CudaSearchEvaluatorKind::VolumeEntry || kind == CudaSearchEvaluatorKind::CustomVolumeEntry ||
            kind == CudaSearchEvaluatorKind::ConditionTimeEarliest || kind == CudaSearchEvaluatorKind::ConditionTimeLatest || (CoreJudges && kind == CudaSearchEvaluatorKind::GateEntry);
    const std::int64_t evaluationEndTimeMs = a.evaluationStartTimeMs + static_cast<std::int64_t>(a.evaluationTickCount - 1u) * a.tickDurationMs;
    const DeviceSample incumbent = a.candidateBestSamples[0];
    const double lastImprovingTimeMs = LastImprovingTimeMs(*a.evaluator, incumbent);
    const cuda::core::NearMemory memory{a.nearScene, a.nearBack, CoreWide ? &Constants().any : nullptr, CoreWide ? static_cast<const CudaPackedStaticConfigurationHeader *>(Constants().any.configuration) : nullptr, CoreRich || CoreClips || CoreScripted ? a.kinds : nullptr, CoreRich || CoreClips || CoreScripted ? Constants().clipCars : nearlist::ClipCars{}
#if defined(FOREVERVALIDATOR_CORE_MOVES)
        , nearlist::Moved{a.movers, a.movedSurfaces, a.movedPlaces, a.moverCount, a.movedCount, a.moverFirstMs, a.moverStepMs, a.movedPlaces != nullptr ? a.moverRows : 0u, a.moverReach}
#endif
#if defined(FOREVERVALIDATOR_CORE_TABLE)
        , a.map
#endif
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
        , a.sizes, a.kindCount
#if !defined(FOREVERVALIDATOR_CORE_OTHERS)
        , warps != 0u && whole->scripts.looksClosely != 0u   // (a launch without cars comes before the constants, TakeCoreStack: what they point to is not there)
#endif
#endif
    };

    bool over = false;    // the time is up
    bool empty = false;   // the batch has no more
    // The time is up when another tick as long as the last one would end behind it: on a few maps a warp's tick takes some milliseconds.
    std::uint32_t lookedAt = static_cast<std::uint32_t>(started), lastTook = 0u;
    const auto late = [&](bool ticked) {
        if (a.limits.time == 0u) return false;
        const std::uint64_t now = SliceTimer();
        if (ticked) lastTook = static_cast<std::uint32_t>(now) - lookedAt;
        lookedAt = static_cast<std::uint32_t>(now);
        return static_cast<bool>(__any_sync(Everyone, now - started + lastTook >= a.limits.time));
    };
    std::uint32_t warp = warps, idle = 0u, again = 0u;   // again: the warp had a turn in this round already
    std::uint32_t barren = 0u;   // turns, one after the other, in which all cars waited for blocks
    for (;;) {
    nearlist::Depart(near, steps);
    __threadfence();   // (what this warp wrote is there before another may take its cars)
    __syncwarp();
    if (nearlist::WarpLane() == 0u) {
        if (warp < warps) *reinterpret_cast<volatile std::uint32_t *>(a.busy + warp) = 2u * a.goesOn[1];
        warp = warps;
        // When all had their turn and there is time left, they have another one in the same order, those that are not at it still:
        // a launch's blocks end together. (Not when there is little left to do: a new order fills the warps then.)
        const bool more = FOREVERVALIDATOR_CORE_MORE != 0 && a.limits.time != 0u && idle < 2u && (!CoreByTable || barren < 2u);
        for (std::uint32_t tries = 0u; !over && warps != 0u && tries < 8u && warp == warps; ++tries) {
            const std::uint32_t turn = *reinterpret_cast<volatile std::uint32_t *>(a.turns) < warps || more ? atomicAdd(a.turns, 1u) : UINT32_MAX;
            if (turn == UINT32_MAX || (turn >= warps && !more)) break;
            const std::uint32_t one = static_cast<std::uint32_t>((turn + static_cast<std::uint64_t>(a.goesOn[1]) * 0x9e3779b1u) % warps);
            // (its lowest bit: a block is at it; above: the round of its last turn. A block on a further turn may come before the one with the first)
            const std::uint32_t was = *reinterpret_cast<volatile std::uint32_t *>(a.busy + one), round = 2u * a.goesOn[1];
            if ((was & 1u) == 0u && atomicCAS(a.busy + one, was, round | 1u) == was) { warp = one; again = was == round ? 1u : 0u; }
        }
    }
    warp = __shfl_sync(Everyone, warp, 0u);
    again = __shfl_sync(Everyone, again, 0u);
    __threadfence();
    if (warp >= warps) break;
    // (the record of the car at hand)
    const std::uint32_t place = warp * CoreBlockSize + nearlist::WarpLane(), lane = a.order != nullptr ? a.order[place] : place;

    // The car at hand.
    cuda::core::LaneState itsState;
    CudaCandidatePhysicsState &state = itsState.state;
#if defined(CORE_SAYS_SAMPLES)   // (a lane that gets no car in this turn has nothing there: whoever reads it all the same shall be seen)
    CoreFill(&state, sizeof state);
#endif
    // What its target and its rules are judged by. Those that read all of a car have a copy of it, so that the state stays in registers (scripts change the car's
    // race too: none with them); the others read its place and its race: the state itself, as the copy would be 4 KB of each thread's stack.
    constexpr bool JudgedApart = CoreJudges && !CoreScripted;
    SearchStateStorage<std::conditional_t<JudgedApart, CudaCandidatePhysicsState, NoSearchStateStorage>> judgedStorage;
    CudaCandidatePhysicsState &judged = JudgedApart ? reinterpret_cast<CudaCandidatePhysicsState &>(judgedStorage) : state;
#if defined(CORE_SAYS_SAMPLES)
    if (JudgedApart) CoreFill(&judged, sizeof judged);
#endif
    std::uint32_t *const its = CoreRecordAt(a.resumeWords, a.lanes, a.recordWords, lane), *const words = its + 2u;
    SearchStateStorage<CandidateInputCursor> cursorStorage;
    CandidateInputCursor &inputCursor = cursorStorage.value;
    CudaSearchInputEvent nextEvent{};
    DeviceControlState controlState;
    DeviceSample localBest;
    experimental::VelocityHold velocityHold;
    std::uint32_t slot = 0u, evaluationIndex = 0u, flags = 0u, tickIndex = 0u, firstTick = 0u, eventCount = 0u;
    std::int64_t nextEventTimeMs = 0;
    CudaCarKept kept;
    struct { std::uint32_t replacementOverflowCount; float replacementSumX, replacementSumY, replacementSumZ; } sums;
    cuda::race::CoreTriggers triggers;
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
    cuda::core::ScriptsAtHand scriptsAtHand;
    cuda::core::ScriptRun scripts;
    ReplayScriptInputs scriptInputs;
    cuda::core::Lane<decltype(sums)> car{state, sums, kept, triggers, scripts, scriptInputs};
#else
    cuda::core::Lane<decltype(sums)> car{state, sums, kept, triggers};
#endif
    car.Empty();
#if defined(FOREVERVALIDATOR_CORE_WIDE) && (!defined(FOREVERVALIDATOR_CORE_OTHERS) || defined(FOREVERVALIDATOR_CORE_SCRIPTED))
    car.firstConfiguration = whole;
    car.clipDrives = a.clipDrives;
    car.clipBodies = a.clipBodies;
#endif
    // The tick at hand.
    GmVec3 previousPosition{}, previousVelocity{};
    [[maybe_unused]] GmMat3 begunRotation;   // (with race clips)
    double checkDistance = 1e300;
    std::uint32_t checks = 0u;
    DistanceCheckObserver observer;
    const bool looksLater = !CoreScripted && !CoreClips && a.distancesLater;
    DistancesLater later;
    std::uint32_t windowsMet = 0u;   // (the wide core's: the conditions' windows met so far)
    [[maybe_unused]] CheckpointProgressBefore progressBefore{};   // (with scripts, which may take checkpoints too: before the tick)
    [[maybe_unused]] CudaCheckpointSlots slotsBefore;   // (the same, for a distance)
    double previousValues[CoreJudges ? CudaSearchMaximumPreviousValues : 1u];
    const std::uint32_t windowCount = CoreJudges ? a.evaluator->conditionWindowCount : 0u;
    // (a program, a condition, a history or the stunts may read all of a car; the other targets only its place and its race)
    const bool judgesAll = CoreJudges && !CoreScripted && (windowCount != 0u || a.conditionInstructionCount != 0u || kind == CudaSearchEvaluatorKind::Scripted || kind == CudaSearchEvaluatorKind::GateEntry || a.evaluator->previousValueCount != 0u ||
                                                         a.temporalWords != nullptr || a.stunts);

    // Plain rules with a target that keeps nothing from tick to tick but its best (or that the car went in): its score comes first, and
    // the rules, which cost far more, only where it would count.
    const bool rulesLast = CoreJudges && a.conditionInstructionCount != 0u && !holdVelocity &&
            (kind == CudaSearchEvaluatorKind::Velocity || kind == CudaSearchEvaluatorKind::Point || kind == CudaSearchEvaluatorKind::Pose ||
             kind == CudaSearchEvaluatorKind::StuntPoints || kind == CudaSearchEvaluatorKind::VolumeEntry || kind == CudaSearchEvaluatorKind::CustomVolumeEntry);
    // The car's speed is all that is asked for, and the fastest counts: on most ticks floats say that it is slower than the best one before this batch, or than
    // it was itself, and then nothing of the tick is judged. (A card does doubles at a 64th of their rate.) fastest: the square that it has to come up to.
    const CudaSearchConditionInstruction *const program = CoreJudges && kind == CudaSearchEvaluatorKind::Scripted && a.evaluator->scriptedObjectiveCount == 1u && a.evaluator->scriptedObjectives[0].kind == 1u
            ? &a.evaluator->scriptedInstructions[a.evaluator->scriptedObjectives[0].firstInstruction] : nullptr;
    const std::uint32_t programLength = program != nullptr ? a.evaluator->scriptedObjectives[0].instructionCount : 0u;
    const bool inKilometersPerHour = programLength == 2u && program[1].opcode == CudaSearchConditionOpcode::KilometersPerHour;
    const bool speedAlone = program != nullptr ? (programLength == 1u || inKilometersPerHour) && program[0].opcode == CudaSearchConditionOpcode::Scalar && program[0].value == CudaSearchConditionValue::Speed
                                               : kind == CudaSearchEvaluatorKind::Velocity && (a.evaluator->optionFlags & 3u) == 0u && !holdVelocity;
    const auto squareOf = [&](const DeviceSample &best) {
        const double speed = (program != nullptr ? best.objectiveScores[0] : best.score) * (inKilometersPerHour ? 1.0 / 3.6 : 1.0);
        return best.valid && speed > 0.0 ? static_cast<float>(speed * speed) * (1.0f - 2.0e-6f) : -1.0f;
    };
    const float fastestBefore = speedAlone && a.betterOnly ? squareOf(incumbent) : -1.0f;
    float fastest = fastestBefore;
    const auto isSlower = [&]() {
        const GmVec3 &speed = state.body.current.linearSpeed;
        return speedAlone && (speed.x * speed.x + speed.y * speed.y + speed.z * speed.z) * (1.0f + 2.0e-6f) < fastest;
    };
    // (and what only they read of the car as well)
    const bool previousStay = !CoreScripted && PreviousValuesStay(a.evaluator->previousValues, a.evaluator->previousValueCount);
    const bool copiesLast = rulesLast && !CoreScripted && windowCount == 0u && previousStay && a.temporalWords == nullptr && !a.stunts;
    const bool speedFirst = program != nullptr && speedAlone && !CoreScripted && windowCount == 0u && previousStay && a.temporalWords == nullptr && !a.stunts;
    const std::uint32_t lines = LinesInBest(a);
    const std::uint32_t reads = CoreJudges ? a.reads : static_cast<std::uint32_t>(ReadsAll);
    [[maybe_unused]] cuda::stunts::StuntsAtHand stunts;
    [[maybe_unused]] std::uint32_t stuntKeys[6], stuntFlags = 0u;   // (the six keys' last changes as the stunts have them, the actions of the tick at hand)
    const auto keysChanged = [&]() {
        const ReplayStuntInputState keys = StuntsFromState(controlState, a.prestartDurationMs);
        static_assert(sizeof keys.lastChangeTimeMs == sizeof stuntKeys);
        __builtin_memcpy(stuntKeys, &keys.lastChangeTimeMs, sizeof stuntKeys);
    };
    // (the points are all that is asked for)
    [[maybe_unused]] const bool pointsAlone = CoreStunts && kind == CudaSearchEvaluatorKind::StuntPoints && windowCount == 0u && a.conditionInstructionCount == 0u;
    [[maybe_unused]] ShortHistory pastHere;
    const bool shortPast = CoreJudges && a.temporalWords != nullptr && a.temporalStride <= 2u * ShortHistoryWords && scripted_lines::More(a.evaluator->scriptedObjectiveCount) == 0u;
    const std::uint32_t pastValues = shortPast ? a.evaluator->temporalScalarCount : 0u;
    const auto pastOf = [&](std::uint32_t of) { return shortPast ? reinterpret_cast<experimental::TemporalHistory *>(pastHere.words) : HistoryOf(a, of); };
    const auto stateBool = [&](const std::uint32_t *of, std::size_t offset) { return (of[offset / 4u] >> (8u * (offset & 3u)) & 0xffu) != 0u; };
    [[maybe_unused]] constexpr std::uint32_t FlagsAt = BestAt + ResumeWords<DeviceSample>() + ResumeWords<experimental::VelocityHold>() + 1u;
    // Once on the stack, for all that is called. (The kernel's own arguments are constants only as long as nobody takes their address, and a lambda that the
    // compiler does not write out where it is called takes it: then all of the kernel reads them from the stack, in the card's memory.)
    const CoreArguments passed = a;
    const auto ends = [&](const DeviceSample &best) {
        a.candidateBestSamples[slot + 1u] = best;
        a.resumeWords[lane] = ResumeOver;
        car.has = false;
        if (HasKeptLane(a, slot)) { GiveLane(a, lane); car.waits = true; }   // (for the next one of its kind)
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
        cuda::core::SaveScripts(scriptsAtHand);
#endif
    };
    // The nearest check of the ticks so far, for which nobody had to know how near it was, becomes the attempt's best. Before anything of the car's race changes.
    const auto settle = [&]() {
        const CoreArguments &a = passed;
        if (!later.kept.there) return;
        const double distance = observer.Settle(judged, later.kept);
        bool reported = false;
        DeviceSample sample = EvaluateState(*a.evaluator, judged, judged.body.current.position, judged.body.current.position, static_cast<double>(later.kept.timeMs - a.tickDurationMs),
                                            static_cast<double>(later.kept.timeMs), 0u, &reported, &distance);
        sample.candidateId = a.firstCandidateId + slot;
        sample.candidateSlot = slot;
        sample.evaluationTick = later.kept.evaluationTick;
        sample.eventCount = eventCount;
        sample.logicalOrder = 1u + static_cast<std::uint64_t>(slot) * a.evaluationTickCount + later.kept.evaluationTick;
        sample.mutation = true;
        if (StrictlyBetter(sample, localBest, maximize)) localBest = sample;
        later.kept.there = false;
    };
    // A program that asks for the least distance to triggers and nothing else: of ticks that come nearer and nearer each is the best so far, and only the
    // last one of them counts. So it is remembered with what floats say of it, and measured when that no longer tells which tick is nearer.
    const bool nearestLater = CoreJudges && !CoreRich && kind == CudaSearchEvaluatorKind::Scripted && a.evaluator->scriptedObjectiveCount == 1u && a.temporalWords == nullptr &&
            a.evaluator->scriptedObjectives[0].kind == 0u && a.evaluator->scriptedObjectives[0].instructionCount == 1u &&
            a.evaluator->scriptedInstructions[a.evaluator->scriptedObjectives[0].firstInstruction].opcode == CudaSearchConditionOpcode::CarTriggerDistance;
    // (An attempt that comes no nearer than the best one before this batch does not count: most ticks are farther away than that, and the first look says so.)
    const double nearEnough = nearestLater && a.betterOnly && incumbent.valid ? -incumbent.objectiveScores[0] * 1.000001 + 1.0e-6 : DBL_MAX;
    // (a distance of 0, or the very number that is asked for: nothing is better)
    const bool bounded = CoreJudges && kind == CudaSearchEvaluatorKind::Scripted && windowCount == 0u && a.evaluator->scriptedObjectiveCount == 1u &&
            (nearestLater || a.evaluator->scriptedObjectives[0].kind == 2u);
    struct {
        bool there;
        float least, most, wheels[4];
        GmVec3 position;
        GmQuat rotation;
        std::uint32_t evaluationTick;
        std::int64_t timeMs;
    } nearest;
    nearest.there = false;
    // The square of how far the nearest box was from the car's place at the last look that found the whole car far away from it, and that place: until the car has come
    // so much nearer nobody looks again. (0: not known)
    float away = 0.0f;
    GmVec3 awayFrom{};
    // The program's lines for one tick of the car as 'judged' has it.
    const auto scores = [&](std::int64_t timeMs, std::uint32_t evaluationTick, std::int64_t stuntPoints, const experimental::TemporalHistory *history) {
        const bool hadWinner = localBest.valid;
        const double previousBestTimeMs = localBest.timeMs;
        if (UpdateScriptedSample(*a.evaluator, judged, a.firstCandidateId + slot + 1u, a.lastImprovementTimeSeconds, a.lastRestartTimeSeconds, a.currentTimeSeconds,
                                 static_cast<double>(timeMs), &localBest, previousValues, stuntPoints, history)) {
            localBest.mutation = true;
            localBest.candidateId = a.firstCandidateId + slot;
            localBest.candidateSlot = slot;
            // (a later equal score must not move the scoring pose to that tick)
            if (!hadWinner || localBest.timeMs != previousBestTimeMs) localBest.evaluationTick = evaluationTick;
            localBest.eventCount = eventCount;
            localBest.logicalOrder = 1u + static_cast<std::uint64_t>(slot) * a.evaluationTickCount + localBest.evaluationTick;
        }
    };
    const auto settleNearest = [&]() {
        if constexpr (CoreJudges && !CoreRich) {
            if (!nearest.there) return;
            nearest.there = false;
            judged.body.current.position = nearest.position;
            judged.body.current.rotationQuat = nearest.rotation;
            for (std::uint32_t w = 0u; w < 4u; ++w) judged.vehicle.wheels.values[w].currentPose.translation.y = nearest.wheels[w];
            scores(nearest.timeMs, nearest.evaluationTick, -1, nullptr);
            CopyJudged(state, judged, reads);
        }
    };
    const auto looksNearest = [&](std::int64_t timeMs) {
        if constexpr (CoreJudges && !CoreRich) {
            const double best = localBest.valid ? fmin(-localBest.objectiveScores[0], nearEnough) : nearEnough;
            const double matters = nearest.there && static_cast<double>(nearest.most) < best ? static_cast<double>(nearest.most) : best;
            const GmVec3 &at = judged.body.current.position;
            if (away > 0.0f) {
                const float x = at.x - awayFrom.x, y = at.y - awayFrom.y, z = at.z - awayFrom.z, reach = ReachWithWheels(*a.evaluator, judged);
                if (reach >= 0.0f && IsFarFromCar(away, reach + sqrtf(x * x + y * y + z * z) * 1.00001f, RoughlyAtMost(matters))) return;
            }
            TriggerBounds now;
            CarTriggerDistanceAtState(*a.evaluator, judged, a.evaluator->scriptedInstructions[a.evaluator->scriptedObjectives[0].firstInstruction].x, matters, false, &now);
            away = now.square;
            awayFrom = at;
            if (now.known && static_cast<double>(now.least) >= matters) return;   // (no nearer, for sure)
            if (nearest.there && !(now.known && now.most < nearest.least)) settleNearest();
            if (!now.known || !(now.most < FLT_MAX)) { nearest.there = false; scores(timeMs, evaluationIndex, -1, nullptr); return; }
            nearest.there = true;
            nearest.least = now.least; nearest.most = now.most;
            for (std::uint32_t w = 0u; w < 4u; ++w) nearest.wheels[w] = judged.vehicle.wheels.values[w].currentPose.translation.y;
            nearest.position = judged.body.current.position;
            nearest.rotation = judged.body.current.rotationQuat;
            nearest.evaluationTick = evaluationIndex;
            nearest.timeMs = timeMs;
        }
    };
    // The attempt's run is over: what it found counts if it has met its conditions.
    const auto finishes = [&]() {
        if (looksLater) settle();
        if (nearestLater) settleNearest();
        if (CoreJudges && windowCount != 0u && !ConditionWindowsMet(*a.evaluator, windowsMet)) ends(DeviceSample{}); else ends(localBest);
    };
    std::uint32_t forkAt = UINT32_MAX;   // where it leaves its record to another attempt
    std::uint32_t until = UINT32_MAX;   // the car goes on up to this tick only, which the present kernel has to make
    [[maybe_unused]] std::uint32_t coldFor = 1u;   // so many ticks from there on (near a block that moves)
    const auto coldUntil = [&](std::uint32_t first) { if constexpr (CoreRich && !CoreScripted) { const std::uint32_t end = first + coldFor; return (end < a.timelineTickCount ? end : a.timelineTickCount) - 1u; } else return first; };
    const bool movers = CoreRich && !CoreScripted && a.moverCount != 0u;
    std::uint32_t pauses = 0u;          // (or one that waits for a later launch: CoreWaited, CoreRefused)
#if !defined(FOREVERVALIDATOR_CORE_SCRIPTED)
    // The ticks that begin with a respawn. (Not among moving blocks: the car is at another place then than the one that was asked about.)
#if defined(FOREVERVALIDATOR_CORE_WIDE)
    const CudaPackedStaticConfigurationHeader *const first = whole;
#else
    const CudaPackedStaticConfigurationHeader *const first = configuration;
#endif
    const bool respawnsHere = !movers && first->blockClock == CudaBlockClock::Still;
    [[maybe_unused]] bool respawned = false;   // (KeepRespawn is to come)
    [[maybe_unused]] std::uint32_t respawnChanged[(CoreCarWords + 31u) / 32u];
#endif
    const auto save = [&]() {
        if (looksLater) settle();
        if (nearestLater) settleNearest();
#if !defined(FOREVERVALIDATOR_CORE_SCRIPTED)
        if (respawned) { KeepRespawn(its, judged, respawnChanged); respawned = false; }
#endif
        constexpr std::uint32_t CursorAt = offsetof(CudaCandidatePhysicsState, controlCursor) / 4u;
        std::uint64_t made = words[static_cast<std::size_t>(CursorAt) * stride] | static_cast<std::uint64_t>(words[static_cast<std::size_t>(CursorAt + 1u) * stride]) << 32u;
        made += tickIndex - firstTick;
        MoveCoreState<true>(its, state);
        if constexpr (CoreJudges) if (shortPast) MoveShortHistory<true>(reinterpret_cast<std::uint64_t *>(HistoryOf(a, slot)), pastHere, pastValues);
        words[static_cast<std::size_t>(CursorAt) * stride] = static_cast<std::uint32_t>(made);
        words[static_cast<std::size_t>(CursorAt + 1u) * stride] = static_cast<std::uint32_t>(made >> 32u);
        its[1] = tickIndex;
        if constexpr (CoreJudges) {
            flags = (flags & ~0xffff04u) | (car.targetDone ? 4u : 0u) | (windowsMet & 0xffffu) << 8u;
        }
        if (car.triggers.Here()) { car.triggers.Save(words); flags |= CoreOwnRace; }
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
        cuda::core::SaveScripts(scriptsAtHand);
#endif
        flags = (flags & ~3u) | (car.hasNextEvent ? 1u : 0u) | (car.evaluatorReported ? 2u : 0u);
        {
        CudaSearchInputEvent event = nextEvent; std::uint32_t index = evaluationIndex, bits = flags;   // (copies: what has no address stays in registers)
        MoveCoreRest<true>(its, lines, inputCursor, event, controlState, localBest, velocityHold, index, bits);
        }
        if constexpr (CoreStunts) if (a.stunts) stunts.Save();
    };
    const auto complete = [&]() {   // whoever reads the record next reads all of it
        if (!CoreWide && (flags & CorePartial) != 0u) {   // (it reads whole records)
            const std::uint32_t *const rest = a.snapshots.words + static_cast<std::size_t>(a.snapshots.At(slot)) * a.snapshots.recordWords;
            constexpr std::uint32_t RaceAt = 2u + offsetof(CudaCandidatePhysicsState, race) / 4u, RaceEnd = RaceAt + sizeof(state.race) / 4u;
#pragma unroll 1
            for (std::uint32_t w = 0u; w < 4u * CoreStateQuads; ++w) {
                if (!CoreOwnWord(w) && ((flags & CoreOwnRace) == 0u || w < RaceAt || w >= RaceEnd)) its[w] = rest[w];
            }
            flags &= ~(CorePartial | CoreOwnRace);
            its[FlagsAt] = its[FlagsAt] & ~(CorePartial | CoreOwnRace);
        }
    };
    const auto cold = [&](std::uint32_t last) {   // the present kernel goes on with the record, up to the end of this tick
#if defined(CORE_SAYS_SAMPLES)
        ++coreCounts.why[car.why & 15u];
#endif
        atomicAdd(a.whys + (car.why < CoreDrove ? car.why : 0u), 1u);
        complete();
        a.resumeWords[lane] = ResumeCold | (last + 1u);
        a.cold[1u + atomicAdd(a.cold, 1u)] = lane;
        car.has = false;
        car.waits = true;
    };
    // The car finishes in the tick after its record, and nothing but its time is asked for: the refinement drives that tick from here.
    const bool takesFinishes = kind == CudaSearchEvaluatorKind::FinishTime && !CoreScripted && !a.stunts && a.finishCheckpointStates != nullptr && windowCount == 0u && a.conditionInstructionCount == 0u;
    bool finishesHere = false;   // ('until' is that tick)
    // (or the core measures that itself: where cars take 20 of its ticks, the refinement waits for a few cars that hardly any others are in step with)
    constexpr bool TimesFinishes = decltype(car)::TimesFinishes;
    const bool measures = TimesFinishes && takesFinishes && a.finishRefinements != nullptr;
    const auto finishOf = [&]() {
        DeviceSample sample{};
        sample.score = sample.timeMs = static_cast<double>(a.baselineTicks[tickIndex].timeMs);
        sample.candidateId = a.firstCandidateId + slot;
        sample.candidateSlot = slot;
        sample.evaluationTick = evaluationIndex;
        sample.eventCount = eventCount;
        sample.logicalOrder = 1u + static_cast<std::uint64_t>(slot) * a.evaluationTickCount + evaluationIndex;
        sample.mutation = true;
        sample.valid = true;
        return sample;
    };
    const auto takeFinish = [&]() {
        complete();
        const std::uint64_t *const from = reinterpret_cast<const std::uint64_t *>(words);
        std::uint64_t *const to = reinterpret_cast<std::uint64_t *>(a.finishCheckpointStates + slot);
        static_assert(sizeof(CudaCandidatePhysicsState) % 8u == 0u && alignof(CudaCandidatePhysicsState) >= 8u);
#pragma unroll 1
        for (std::uint32_t w = 0u; w < sizeof(CudaCandidatePhysicsState) / 8u; ++w) to[w] = from[w];
        a.finishCheckpointTicks[slot] = tickIndex;
        ends(finishOf());
    };
    // Whether the core measures the finish from the car's record on, which is at the tick's begin.
    const auto isMeasured = [&]() -> bool {
        if (!measures || flags >> CoreLeftAt == 0u) return false;
        if ((flags & CoreMeasures) == 0u) {
            firstTick = tickIndex;
            flags = (flags & ~CoreComes) | CoreMeasures;
            car.measures = 1u;
            its[FlagsAt] = flags;
            a.finishRefinements[slot] = {};
        }
        return true;
    };
    const auto measured = [&]() {
        DeviceSample sample = finishOf();
        sample.score = static_cast<double>(a.finishRefinements[slot].estimate.upperBoundNs - static_cast<std::uint64_t>(a.prestartDurationMs) * 1000000u);
        sample.timeMs = sample.score / 1000000.0;
        sample.preciseFinish = true;
        ends(sample);
    };
    const auto left = [&]() {
        const auto now = [](const std::uint32_t *of) { return *reinterpret_cast<const volatile std::uint32_t *>(of); };
        return now(a.taken) < a.candidateCount || (HasForks(a) && now(a.more + 1u) < now(a.more));
    };
    // The batch's next attempt, into this lane's record.
    const auto take = [&]() -> bool {
        while (!empty) {   // (one that begins with another's record has its lane)
            std::uint32_t next = *reinterpret_cast<volatile std::uint32_t *>(a.taken) < a.candidateCount ? atomicAdd(a.taken, 1u) : UINT32_MAX;
            const bool alone = next >= a.candidateCount;
            if (alone) {
                next = HasForks(a) ? Counted(a.more[1], a.more[0]) : UINT32_MAX;
                if (next == UINT32_MAX) { empty = true; break; }
            }
            slot = alone ? WrittenBy(a.alone + next) : a.snapshots.count == 0u ? next : a.snapshots.order[next];
            if ((!alone && HasForks(a) && a.parents[slot] != UINT32_MAX) || !a.activeCandidates[slot] || !BeginCoreCandidate(passed, lane, slot, lastImprovingTimeMs)) continue;
            a.who[lane] = slot;
            a.resumeWords[lane] = ResumePaused;
            return true;
        }
        return false;
    };
    // The car's record is read at one place only and written at one, at a round's begin: whoever wants it read says so here. (Called from four places each, they became
    // functions of their own, which had the address of all that they change: the tick's indices, the flags and the car's limits stayed on the stack, in the card's memory.)
    std::uint32_t wants = 0u;   // 1: a car that begins or goes on; 2: some ticks were made after the record was written, which do not count
    std::uint32_t readAt = 0u;  // (the tick that it was read at)
    [[maybe_unused]] std::uint32_t foretold = 0u;   // (the flags that say in which tick it finishes, TimesFinishes)
    const auto load = [&]() {
        [[maybe_unused]] const bool again = wants == 2u;
        wants = 0u;
        tickIndex = firstTick = readAt = its[1];
#if !defined(FOREVERVALIDATOR_CORE_SCRIPTED)
        respawned = false;
#endif
        later.kept.there = later.here.there = false;
        nearest.there = false;
        away = 0.0f;
        {
            CudaSearchInputEvent event{}; std::uint32_t index = 0u, bits = 0u;
            MoveCoreRest<false>(its, lines, inputCursor, event, controlState, localBest, velocityHold, index, bits);
            nextEvent = event; evaluationIndex = index; flags = bits;
        }
        if (speedAlone) fastest = fmaxf(fastestBefore, squareOf(localBest));
        // (the quads that are not the car's own, and its race)
        const bool partial = !CoreWide && (flags & CorePartial) != 0u;
        const std::uint32_t *const rest = partial ? a.snapshots.words + static_cast<std::size_t>(a.snapshots.At(slot)) * a.snapshots.recordWords : its;
        const std::uint32_t *const race = (flags & CoreOwnRace) != 0u ? its : rest;
        const auto moveState = [&]() {
#if defined(CORE_SAYS_SAMPLES)   // (whoever reads a member that is not loaded shall be seen)
            if (JudgedApart || CoreScripted || kind != CudaSearchEvaluatorKind::Distance) CoreFill(&state, sizeof state);
#endif
            MoveCoreState<false>(its, state, rest);
        };
        if (JudgedApart || CoreScripted) moveState();
        if constexpr (CoreStunts) if (a.stunts) keysChanged();
        if constexpr (CoreStunts) if (a.stunts) stunts.Load(reinterpret_cast<CudaStuntState *>(its + CoreStuntsAt), reinterpret_cast<cuda::stunts::StuntsPushed *>(its + CoreStuntsNow));
        if constexpr (CoreStunts && !CoreRich) {   // (of the tick at hand alone, and only stunts ask: the plain core's cars do not have them)
            state.vehicle.contacts.bodyContactCount = state.vehicle.contacts.wheelContactCount = 0u;
            state.vehicle.contacts.bodyContactNormalSum = {};
        }
        if constexpr (CoreJudges) {
            car.targetDone = (flags & 4u) != 0u;
            windowsMet = flags >> 8u & 0xffffu;
        }
        if (!CoreScripted && (judgesAll || kind == CudaSearchEvaluatorKind::Distance)) {
            // (Read are the car's place, where its wheels are on it, its race and all behind that, and what CopyJudged has, which is at hand. The rest of a record,
            // five times as much, would push out of the caches what the warp's cars drive with. Values of the tick before that do not stay with the car: all of it)
            constexpr std::uint32_t Race = offsetof(CudaCandidatePhysicsState, race) / 4u, After = Race + sizeof judged.race / 4u;
#if defined(CORE_SAYS_SAMPLES)
            CoreFill(&judged, sizeof judged);   // (the state itself: its own members come below)
#endif
            auto *const to = reinterpret_cast<std::uint32_t *>(&judged);
            if (judgesAll && !previousStay) {
                cuda::race::LoadWords(rest + 2u, to, StateWords);
                if (partial) {   // (it changes the same ones as the plain core; those that a program may read are at hand)
                    cuda::race::LoadWords(race + 2u + Race, to + Race, After - Race);
                    CopyJudged(state, judged);
                }
            } else {
                using Wheel = std::remove_reference_t<decltype(judged.vehicle.wheels.values[0])>;
                constexpr std::uint32_t Count = offsetof(CudaCandidatePhysicsState, vehicle.wheels.count) / 4u,
                                        Pose = (offsetof(CudaCandidatePhysicsState, vehicle.wheels.values) + offsetof(Wheel, currentPose)) / 4u;
                to[Count] = rest[2u + Count];
                for (std::uint32_t w = 0u; w < 4u; ++w) cuda::race::LoadWords(rest + 2u + Pose + w * sizeof(Wheel) / 4u, to + Pose + w * sizeof(Wheel) / 4u, sizeof(GmIso4) / 4u);
                cuda::race::LoadWords(race + 2u + Race, to + Race, After - Race);
                cuda::race::LoadWords(rest + 2u + After, to + After, StateWords - After);
                if (judgesAll) CopyJudged(state, judged, reads);
            }
        }
        if (!JudgedApart && !CoreScripted) moveState();   // (what is the car's own over what the rest of the record says)
        if constexpr (CoreJudges) if (shortPast) MoveShortHistory<false>(reinterpret_cast<std::uint64_t *>(HistoryOf(a, slot)), pastHere, pastValues); else if (a.temporalWords != nullptr) CopyHistory(passed, slot, again);
        car.mine = nearlist::Mine{};   // (other cars had their turn there)
        car.hasNextEvent = (flags & 1u) != 0u;
        car.evaluatorReported = (flags & 2u) != 0u;
        car.raceCompleted = stateBool(race + 2u, offsetof(CudaCandidatePhysicsState, race.progress.raceCompleted));
        eventCount = a.eventCounts[slot];
        nextEventTimeMs = nextEvent.timeMs;
        car.left = 0u;
        forkAt = HasForks(a) ? NextFork(a, slot) : UINT32_MAX;
        const bool forCheckpoint = kind == CudaSearchEvaluatorKind::CheckpointEvent || kind == CudaSearchEvaluatorKind::Distance;
        car.triggers.Reset(race + 2u, forCheckpoint ? AwaitedEvent(*a.evaluator, race[2u + offsetof(CudaCandidatePhysicsState, race.progress.requiredCheckpointCount) / 4u]) : 0u);
        car.finishes = kind == CudaSearchEvaluatorKind::FinishTime;
        kept = CudaCarKept{};   // (another car's)
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
        cuda::core::OpenScripts(scriptsAtHand, car.scripts, state, whole, a.scene, passed.scripts, slot, a.sizes, a.launch);
#endif
        car.has = true;
        car.measures = measures && (flags & CoreMeasures) != 0u;
        if (measures && (flags & (CoreMeasures | CoreComes)) != 0u) {
            if (!again) until = (flags & CoreMeasures) != 0u ? tickIndex : static_cast<std::uint32_t>(a.finishRefinements[slot].estimate.estimatedNs);
            finishesHere = true;
        }
        if constexpr (TimesFinishes) if (foretold != 0u) { its[FlagsAt] = flags = (flags & (1u << CoreLeftAt) - 1u) | foretold; foretold = 0u; }
        if (!stateBool(rest + 2u, offsetof(CudaCandidatePhysicsState, body.dynamicActive)) || (car.finishes && car.raceCompleted)) cold(tickIndex);
    };
    // This tick is not one for the core. Its beginning is gone: the car drives up to there again from its record.
    const auto drivesAgain = [&]() { wants = 2u; until = tickIndex; car.has = true; car.left = 0u; };
    const auto leaves = [&]() {
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
        cuda::core::TakeBackScripts(scriptsAtHand, car.scripts);
#endif
        drivesAgain();
        if constexpr (CoreRich && !CoreScripted) coldFor = 1u;
    };
    const auto leavesMovers = [&]() {   // (this one is near what moves: so are the next ones)
        car.why = 0u;
        pauses = 0u;
        finishesHere = false;
        leaves();
        coldFor = a.timelineTickCount - until;
        if (coldFor > a.moverTicks) coldFor = a.moverTicks;
        atomicAdd(a.whys + CoreNearMovers, coldFor);
    };

    {
        const std::uint32_t progress = a.resumeWords[lane];
        const bool waited = IsCold(progress), paused = progress == ResumePaused;
        if (HasForks(a)) {
            if (paused && (its[FlagsAt] & CoreForked) != 0u) GoOnFromFork(passed, its, a.who[lane]);
            if (progress == ResumeOver && HasKeptLane(a, a.who[lane])) { GiveLane(a, lane); car.waits = true; }   // (its run ended in the present kernel)
            if (progress == ResumeLater) car.waits = true;   // (it is kept for one that begins with another's record)
        }
        if (__any_sync(Everyone, *reinterpret_cast<volatile const std::uint32_t *>(a.cancellation) != 0u)) {   // (the warp as one: the host writes the word at any time)
            // (what each had found so far)
            slot = a.who[lane];
            for (bool one = waited || paused || take(); one; one = take()) {
                ResumeRecord<false> record(its, 1u, 0u, BestAt);
                DeviceSample best;
                record.Transfer(best);
                a.statuses[slot] = DeviceCandidateStatus::Cancelled;
                a.candidateBestSamples[slot + 1u] = best;
                a.resumeWords[lane] = ResumeOver;
            }
            idle = 2u;   // (every warp once: with time left they would go round for ever)
            continue;
        }
        if (waited) {   // (the present kernel had no time for it. In the round's further turns it is on the list already: twice there, two threads would make its ticks)
            if (again == 0u) a.cold[1u + atomicAdd(a.cold, 1u)] = lane;
            car.waits = true;
        }
        if (paused) { slot = a.who[lane]; wants = 1u; }
        // (warps with many places empty: a new order makes full ones of them)
        idle = __popc(__ballot_sync(Everyone, paused)) >= FOREVERVALIDATOR_CORE_FULL || left() ? 0u : idle + 1u;
    }

    car.stops = 0u;
    std::uint32_t ticks = 0u, timed = 0u, drove = 0u;   // (timed: of them, when it last looked at the time)
    bool ended = false;   // the car's tick is over and not judged yet
#if defined(LANE_SAYS)
    std::uint32_t said[4]{};
#endif
    for (std::uint32_t round = 0u;; ++round) {
        if (wants != 0u) load();
        // Between two ticks of the warp. (Its cars begin their ticks together: what a tick does once, at its begin and in its first substep, costs the warp a round's time
        // for one car as for 32. In the rounds between, nothing of this is to be done, and nothing it wants is loaded.)
        [[maybe_unused]] bool asks = false;   // (a tick begins near a trigger that moves)
        const bool between = !__any_sync(Everyone, car.has && car.left != 0u) || static_cast<std::uint32_t>(__popc(__ballot_sync(Everyone, car.has && car.left == 0u))) >= a.beginsAt;
        if (between && ticks != 0u) {   // (a turn makes one tick at the least: a launch whose time is up before the first one would be repeated for ever)
            car.stops = late(ticks != timed) || car.stops;
            timed = ticks;
        }
        [[maybe_unused]] bool respawnsNow = false;
#if !defined(FOREVERVALIDATOR_CORE_SCRIPTED)
        respawnsNow = respawnsHere && between && car.has && car.left == 0u && tickIndex < a.timelineTickCount && a.baselineTicks[tickIndex].respawnAtCheckpointCount != 0u;
#endif
        if (between && car.has && car.left == 0u && tickIndex != firstTick && (car.stops || tickIndex == until || respawnsNow || (HasForks(a) && tickIndex == forkAt))) { save(); firstTick = tickIndex; }
        // (the turn goes on behind a respawn's save: a tick that is taken back later finds the history of this one as well)
        if constexpr (CoreJudges) if (respawnsNow && !shortPast && a.temporalWords != nullptr) CopyHistory(passed, slot, false);
        if (between && !car.stops) {
            const std::uint32_t missing = __popc(__ballot_sync(Everyone, !car.has && !car.waits && !empty));
            if (missing != 0u && (missing >= FOREVERVALIDATOR_CORE_REFILL || !__any_sync(Everyone, car.has))) {
                nearlist::Depart(near, steps);
                if (!car.has && !car.waits && take()) { until = UINT32_MAX; pauses = 0u; finishesHere = false; wants = 1u; }
                if (__any_sync(Everyone, wants != 0u)) continue;
            }
            if (car.has && car.left == 0u && tickIndex == until) {
                if (CoreByTable && pauses != 0u) { atomicAdd(a.whys + pauses, 1u); *a.goesOn = 1u; car.has = false; car.waits = true; } else
                if (finishesHere) { if (!isMeasured()) takeFinish(); } else cold(coldUntil(tickIndex));
            }
            if (car.has && car.left == 0u && tickIndex >= a.timelineTickCount) finishes();
            const std::int64_t publicTime = a.branchTimeMs + static_cast<std::int64_t>(tickIndex + 1u) * a.tickDurationMs;
            if (car.has && !car.targetDone && car.left == 0u && tickIndex != 0u && static_cast<double>(publicTime - a.tickDurationMs) >= lastImprovingTimeMs) ends(DeviceSample{});
            if (HasForks(a) && car.has && car.left == 0u && tickIndex == forkAt) {
                forkAt = LeaveToOthers(passed, its, slot, tickIndex, FlagsAt);
            }
            const bool ready = car.has && car.left == 0u;
            bool begins = __any_sync(Everyone, ready);
            if (begins) {
                car.stops = ticks >= a.limits.ticks || (ticks >= a.turnTicks && round >= a.turnRounds);
                begins = !car.stops;
                ++ticks;
            }
            if (ready && begins) {
                car.moves = 0u;
                [[maybe_unused]] bool respawns = false;
#if !defined(FOREVERVALIDATOR_CORE_SCRIPTED)
                if (respawnsNow) {
                    respawns = true;
                    complete();
                }
#endif
                const std::int64_t suffixTime = publicTime - a.mutableFromTimeMs;
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
                car.scriptInputs = ReplayScriptInputs{};
#endif
                [[maybe_unused]] const bool keys = CoreStunts && car.hasNextEvent && nextEventTimeMs <= suffixTime;
                while (car.hasNextEvent && nextEventTimeMs <= suffixTime) {
                    ApplyControlEvent(controlState, nextEvent, a.mutableFromTimeMs);
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
                    cuda::race_scripts::AddInput(car.scriptInputs, nextEvent.action, cuda_search_detail::IsActiveSwitch(nextEvent), nextEvent.value);
#endif
                    car.hasNextEvent = inputCursor.Next(&nextEvent);
                    nextEventTimeMs = nextEvent.timeMs;
                }
                if constexpr (CoreStunts) if (keys && a.stunts) keysChanged();
                CudaControlTick tick = a.baselineTicks[tickIndex];
                if constexpr (CoreStunts) stuntFlags = tick.actionFlags;
                tick.controls = ControlsFromState(controlState);
                if ((!CoreScripted && ((tick.respawnAtCheckpointCount != 0u && !respawns) || (tick.actionFlags & (CudaControlActionResetAtRaceStart | CudaControlActionEstablishRaceSpawn)) != 0u))
                    || (CoreStunts && a.stunts && (tick.actionFlags & CudaControlActionSuppressVehicleForceCallbacks) != 0u)
#if defined(FOREVERVALIDATOR_CORE_TEST_LEAVES)
                    || (tickIndex + slot) % FOREVERVALIDATOR_CORE_TEST_LEAVES == 5u   // (a test of the way over the present kernel)
#endif
                    ) {
                    car.why = 0u;
                    pauses = 0u;
                    finishesHere = false;
                    leaves();
                } else if (movers && ((a.movedPlaces == nullptr && a.moverTicks >= a.timelineTickCount) ||
                                      NearMovers(passed, state.raceClips.blockClockMs, state.body.current.position, a.moverReach + FarthestInTick(state.body.current.linearSpeed, a.tickDurationMs))) &&
                           !(a.movedPlaces != nullptr && (car.moves = 1u) != 0u)) {
                    if constexpr (CoreRich && !CoreScripted) leavesMovers();
                } else {
                    car.judging = judges && !car.targetDone && publicTime >= a.evaluationStartTimeMs;
                    if constexpr (CoreJudges) ReadPreviousValues(*a.evaluator, previousStay ? state : judged, previousValues);
                    previousPosition = state.body.current.position;
                    previousVelocity = state.body.current.linearSpeed;
                    if constexpr (CoreJudges) if (kind == CudaSearchEvaluatorKind::GateEntry) KeepRotationForGates(state.body.current.rotationQuat, velocityHold);
                    checks = 0u;
                    checkDistance = 1e300;
                    car.looks = 0u;
                    later.here.there = false;
                    if (car.judging && kind == CudaSearchEvaluatorKind::Distance && publicTime <= evaluationEndTimeMs) {
                        car.looks = 1u;
                        observer = {a.evaluator, car.Own(configuration), &judged.race.checkpointSlotsPassed, &checkDistance, &checks, a.distanceBounds,
                                    a.distanceBounds == nullptr || CoreScripted ? 1e300 : DistanceCutoff(*a.evaluator, judged, localBest, incumbent)};
                    }
                    if constexpr (CoreScripted) {
                        progressBefore = ProgressOf(state);
                        cuda::race::AwaitEvent(state.race, AwaitedEvent(*a.evaluator, state.race.progress.requiredCheckpointCount));
                    }
#if !defined(FOREVERVALIDATOR_CORE_SCRIPTED)
                    if (respawns) {
                        for (std::uint32_t count = RespawnAtBegin(its, judged, first, tick, respawnChanged); count != 0u; --count) if constexpr (CoreStunts) if (a.stunts) cuda::stunts::ApplyRespawnPenalty(stunts);
                        TakeRespawned(judged, state);
                        respawned = true;
                        kept = CudaCarKept{};
                        car.mine = nearlist::Mine{};
                        if (car.looks != 0u) observer = {a.evaluator, car.Own(configuration), &judged.race.checkpointSlotsPassed, &checkDistance, &checks, a.distanceBounds, 1e300};   // (what is known of it is of the place before)
                    }
#endif
                    car.Begin(configuration, tick, respawns, memory.closely);
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
                    car.Size(memory);
#endif
#if defined(FOREVERVALIDATOR_CORE_MOVES)
                    if (car.moves != 0u && a.movedTriggers) {   // (MeetMovingTriggers)
                        const GmVec3 &speed = state.body.current.linearSpeed;
                        if (speed.y * speed.y + speed.x * speed.x + speed.z * speed.z > 1.0e-5f) car.moves = 3u;
                        asks = true;
                    }
#endif
                    if constexpr (CoreScripted) if (car.looks != 0u) {   // (what the tick's scripts made of the car)
                        slotsBefore = state.race.checkpointSlotsPassed;
                        observer = {a.evaluator, car.Own(configuration), &slotsBefore, &checkDistance, &checks, a.distanceBounds, 1e300};
                    }
                    if (TimesFinishes && car.measures != 0u) {
                        const std::uint32_t whole = car.left - (flags >> CoreLeftAt);
                        const FinishTry next = MeasureFinish(passed, slot, tick.timeMs, whole, car.split, flags >> CoreLeftAt == 1u ? car.remaining : car.split, false, false);
                        car.left = 0u;
                        if (next.step > 0.0f) { car.left = whole + 1u; car.remaining = next.step; } else if (next.goesOn) takeFinish(); else if (next.found) measured(); else ends(DeviceSample{});
                    }
                    if constexpr (CoreJudges && !CoreScripted) if ((reads & ReadsBefore) != 0u) CopyMotion(state.body.current, judged.body.temporary);
                    if constexpr (CoreClips) begunRotation = state.body.current.rotation;
                }
            }
        }
#if defined(FOREVERVALIDATOR_CORE_MOVES)
        if (a.movedTriggers && between && __any_sync(Everyone, asks)) {
            nearlist::Arrive(near, steps);
            if (car.InMovedTrigger(scene, Constants().car, memory, near, asks)) {
                if (car.measures != 0u) takeFinish(); else {   // (that tick is the refinement's then)
                    car.why = 0u;
                    pauses = 0u;
                    finishesHere = false;
                    leaves();
                    coldFor = 8u;
                }
            }
        }
#endif
        car.goes = car.has && car.left != 0u;
        if (!__any_sync(Everyone, car.goes != 0u)) {
            if (!__any_sync(Everyone, wants != 0u || (car.has && tickIndex != firstTick)) && (car.stops || !__any_sync(Everyone, car.has || (!car.waits && !empty)))) break;
            continue;
        }
#if defined(LANE_SAYS)
        ++said[0]; said[1] += __popc(__ballot_sync(Everyone, car.goes != 0u)); said[2] += __popc(__ballot_sync(Everyone, car.has != 0u)); said[3] += between ? 1u : 0u;
#endif
        nearlist::Arrive(near, steps);
        const CoreLook<decltype(car)> look{observer, judged, car, looksLater ? &later : nullptr};
        car.Pass(scene, configuration, Constants().car, Constants().answer, Constants().drive, memory, near, steps, look);
        bool gone = car.goes && !car.has;
        std::uint32_t leftThere = 0u;
        if constexpr (TimesFinishes) if (gone) { leftThere = car.why >> 8u; car.why &= 255u; }
        const bool measuring = TimesFinishes && car.measures != 0u && car.goes;
        bool tooFar = false;   // (among moving blocks: did it get farther than was thought?)
        if constexpr (CoreRich && !CoreScripted) if (movers && car.moves == 0u && car.goes && (gone ? car.why == cuda::core::EventHere : car.left == 0u)) {
            const GmVec3 &at = state.body.current.position;
            const float x = at.x - previousPosition.x, y = at.y - previousPosition.y, z = at.z - previousPosition.z;
            tooFar = !(sqrtf(x * x + y * y + z * z) <= FarthestInTick(previousVelocity, a.tickDurationMs));
        }
        if (tooFar) {
            if (measuring) takeFinish(); else leavesMovers();
            gone = !measuring;
        } else if (measuring && (gone ? car.why == cuda::core::EventHere : car.left == 0u)) {
            const FinishTry next = MeasureFinish(passed, slot, 0u, 0u, 0.0f, 0.0f, true, gone);
            car.has = true;
            if (next.step > 0.0f) drivesAgain(); else if (next.goesOn) takeFinish(); else if (next.found) measured(); else ends(DeviceSample{});
            gone = false;
        } else if (gone && measuring && !(CoreByTable && (car.why == cuda::core::NoBlockYet || car.why == cuda::core::NoListHere))) {
            takeFinish();   // (the present kernel measures it)
            gone = false;
        } else if (gone) { if constexpr (CoreByTable) pauses = car.why == cuda::core::NoBlockYet ? CoreWaited : car.why == cuda::core::NoListHere ? CoreRefused : 0u;
            finishesHere = (TimesFinishes && car.measures != 0u) || takesFinishes && car.why == cuda::core::EventHere && a.branchTimeMs + static_cast<std::int64_t>(tickIndex + 1u) * a.tickDurationMs >= a.evaluationStartTimeMs;
            leaves();
            if (measures && (finishesHere || (flags & CoreComes) != 0u) && car.measures == 0u && leftThere < 256u) {
                // (remembered, or a turn that ends on that tick would come to it again and again)
                foretold = CoreComes | leftThere << CoreLeftAt;
                a.finishRefinements[slot] = {};
                a.finishRefinements[slot].estimate.estimatedNs = until;
            }
        }
        // A car whose tick is over waits here for those that are within theirs still: judging a tick (a program's instructions, what it reads of the car)
        // costs the warp as much for one car as for 32, and none of them can begin its next tick before the others anyway.
        ended = ended || (car.goes && !gone && !measuring && car.left == 0u);
        if (__any_sync(Everyone, car.has && car.left != 0u) && static_cast<std::uint32_t>(__popc(__ballot_sync(Everyone, car.has && car.left == 0u))) < a.beginsAt) continue;
        const bool judge = ended;
        ended = false;
        std::int64_t stuntPoints = -1;
        [[maybe_unused]] bool noMorePoints = false;   // (and they are all that is asked for)
        if constexpr (CoreStunts) {
            if (judge) {
                if (a.stunts) {
                    const std::uint32_t flags = stuntFlags, timeMs = state.world.tickTimeMs, wheels = state.vehicle.contacts.wheelContactCount, bodies = state.vehicle.contacts.bodyContactCount;
                    const bool guarded = state.vehicle.controls.noGroundFrictionGuard;
                    bool over = false;
                    if (!cuda::stunts::UpdateQuickly(stunts, flags, timeMs, (wheels | bodies) != 0u, guarded, judged.body.temporary.rotation, stuntKeys, over, stuntPoints)) {
                        const GmMat3 &its = state.body.current.rotation;
                        const StuntsTick ended{its.basisX, its.basisZ, state.body.current.linearSpeed, state.vehicle.contacts.bodyContactNormalSum, wheels, bodies, timeMs, state.world.schemePeriodMs, flags,
                                               {stuntKeys[0], stuntKeys[1], stuntKeys[2], stuntKeys[3], stuntKeys[4], stuntKeys[5]}, guarded};
                        if (!EndTickWithStunts(stunts, {judged.body.temporary.rotation, judged.body.temporary.position}, ended)) {
                            a.statuses[slot] = DeviceCandidateStatus::CapacityExceeded;
                            ends(localBest);
                        }
                        if (stunts.replayStuntsEnabled) stuntPoints = stunts.stuntsScore;
                        over = cuda::stunts::NoMorePoints(stunts);
                    }
                    if (over) noMorePoints = pointsAlone;
                }
                state.vehicle.contacts.bodyContactCount = state.vehicle.contacts.wheelContactCount = 0u;
                state.vehicle.contacts.bodyContactNormalSum = {};
            }
        }
#if !defined(FOREVERVALIDATOR_CORE_SCRIPTED)
        // (the programs read where the tick began, before a respawn in it; the stunts above, as in the present kernel, where the respawn has put the car. In the ticks after that one until the next save both are the same place)
        if constexpr (CoreJudges) if (judge && respawned) { judged.body.temporary.position = previousPosition; judged.body.temporary.linearSpeed = previousVelocity; }
#endif
        if (judge && car.has) {   // its tick is over
            ++drove;
#if defined(CORE_SAYS_SAMPLES)
            SayCoreTick("core", slot, tickIndex, state);
            SayUnsaved(words, stride, state);
            ++coreCounts.ticks;
#endif
            const std::int64_t publicTime = a.branchTimeMs + static_cast<std::int64_t>(tickIndex + 1u) * a.tickDurationMs;
            bool reached = false;   // (the target's checkpoint)
            if (car.triggers.Took()) {   // (rare)
                if (looksLater) {
                    if (later.here.there) checkDistance = fmin(checkDistance, observer.Settle(judged, later.here));
                    later.here.there = false;
                    settle();
                }
                car.raceCompleted = car.triggers.Race().progress.raceCompleted;
                if (kind == CudaSearchEvaluatorKind::Distance) {
                    // (such a tick is measured at its end, as in the present kernel)
                    if (!SameSlots(judged.race.checkpointSlotsPassed, car.triggers.Race().checkpointSlotsPassed)) checks = 0u;
                }
                judged.race = car.triggers.Race();
                const auto &before = car.triggers.Before();
                reached = publicTime >= a.evaluationStartTimeMs && (kind == CudaSearchEvaluatorKind::Distance || kind == CudaSearchEvaluatorKind::CheckpointEvent) &&
                        CheckpointEventAccepted(*a.evaluator, judged, {before.lapCheckpoints, before.events, before.laps, before.finishes});
            }
            bool goesOn = false;   // nothing of this tick is judged any more
            [[maybe_unused]] bool reachesAll = false;   // (no later tick can be better)
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
            cuda::core::EndTickWithScripts(car.scripts, state, previousPosition, previousVelocity, memory.closely);
            if (car.scripts.Failed()) {
                a.statuses[slot] = car.scripts.unsupported ? DeviceCandidateStatus::CapacityExceeded : DeviceCandidateStatus::ScriptMemoryExceeded;
                ends(localBest);
                continue;
            }
            {
                const CheckpointProgressBefore now = ProgressOf(state);
                if (kind == CudaSearchEvaluatorKind::Distance && car.looks != 0u && !SameSlots(slotsBefore, state.race.checkpointSlotsPassed)) checks = 0u;   // (such a tick is measured at its end, as in the present kernel)
                if (!SameProgress(now, progressBefore)) {
                    reached = publicTime >= a.evaluationStartTimeMs && (kind == CudaSearchEvaluatorKind::Distance || kind == CudaSearchEvaluatorKind::CheckpointEvent) &&
                            CheckpointEventAccepted(*a.evaluator, state, progressBefore);
                }
                car.raceCompleted = state.race.progress.raceCompleted;
                if (state.race.progress.raceGivenUp) {   // (this tick and all later ones count for nothing)
                    finishes();
                    continue;
                }
            }
#endif
            if constexpr (CoreClips) {
                EndTickWithClips(whole, state, begunRotation, car.raceCompleted);
                if (kind == CudaSearchEvaluatorKind::Distance) judged.raceClips = state.raceClips;
            }
            if constexpr (CoreJudges) {
                if (!CoreRich || CoreScripted) {
                } else if (whole->raceClips.setupCount != 0u || whole->blockClock != CudaBlockClock::Still) {
                    EndTickWithClips(whole, state, judged.body.temporary.rotation, car.raceCompleted);
                    judged.raceClips = state.raceClips;
                }
                const bool slower = program != nullptr && isSlower();   // (then a program that is asked for nothing else, and the conditions with it, need not be read)
                if (!CoreScripted && !copiesLast && !(slower && speedFirst) && (judgesAll || kind == CudaSearchEvaluatorKind::Distance)) CopyJudged(state, judged, reads);
                const std::uint64_t iteration = a.firstCandidateId + slot + 1u;
                experimental::TemporalHistory *const history = a.temporalWords != nullptr ? pastOf(slot) : nullptr;
                if (shortPast) {
                    AdvanceShortHistory(*a.evaluator, a.condition, judged, publicTime, a.tickDurationMs, !car.targetDone && publicTime >= a.evaluationStartTimeMs && publicTime <= evaluationEndTimeMs, previousValues, stuntPoints, *history);
                } else if (history != nullptr) {
                    AdvanceTemporalHistory(*a.evaluator, a.condition, judged, publicTime, a.tickDurationMs, !car.targetDone && publicTime >= a.evaluationStartTimeMs && publicTime <= evaluationEndTimeMs,
                                           previousValues, stuntPoints, *history);
                }
                if (windowCount != 0u) {
                    if (!ConditionWindowsTick(*a.evaluator, a.condition, judged, iteration, a.lastImprovementTimeSeconds, a.lastRestartTimeSeconds, a.currentTimeSeconds, publicTime, &windowsMet, previousValues, stuntPoints, history)) {
                        ends(DeviceSample{});
                        goesOn = true;
                    } else if (car.targetDone || publicTime > evaluationEndTimeMs) {
                        // (it goes on for the conditions alone: not when they cannot change any more, nor for an attempt that is no better than the best one)
                        const DeviceSample &best = a.candidateBestSamples[0];
                        if (looksLater) settle();
                        if (nearestLater) settleNearest();
                        if (!localBest.valid || (a.betterOnly && (kind != CudaSearchEvaluatorKind::Scripted ? !StrictlyBetter(localBest, best, maximize)
                                                                  : best.valid && a.evaluator->scriptedObjectiveCount == 1u && localBest.objectiveScores[0] < best.objectiveScores[0]))) {
                            ends(DeviceSample{});
                        } else if (publicTime >= a.evaluator->conditionWindowsEndMs || car.raceCompleted || !ConditionWindowsOpen(*a.evaluator, windowsMet, publicTime)) finishes();
                        goesOn = true;
                    }
                }
                if (!goesOn && publicTime >= a.evaluationStartTimeMs) {
                    if (slower) {
                        goesOn = true;
                    } else if (a.conditionInstructionCount != 0u && !rulesLast &&
                        !EvaluateCondition(a.condition, a.conditionInstructionCount, judged, iteration, a.lastImprovementTimeSeconds, a.lastRestartTimeSeconds, a.currentTimeSeconds,
                                           static_cast<double>(publicTime), previousValues, a.evaluator, stuntPoints, history)) {
                        goesOn = true;
                    } else if (kind == CudaSearchEvaluatorKind::Scripted) {
                        goesOn = true;
                        if (nearestLater) looksNearest(publicTime); else scores(publicTime, evaluationIndex, stuntPoints, history);
                        if (speedAlone) fastest = fmaxf(fastest, squareOf(localBest));
                        reachesAll = bounded && localBest.valid && localBest.objectiveScores[0] >= 0.0;
                    }
                    if (goesOn) {
                        ++evaluationIndex;
                        if (car.raceCompleted || reachesAll) finishes();
                    }
                }
            }
            // (with windows of conditions the run goes on until their end, only to judge them)
            const bool stays = CoreJudges && windowCount != 0u && publicTime < a.evaluator->conditionWindowsEndMs;
            if (goesOn) {
            } else if (reached) {
                DeviceSample sample{};
                sample.score = sample.timeMs = static_cast<double>(publicTime);
                sample.candidateId = a.firstCandidateId + slot;
                sample.candidateSlot = slot;
                sample.evaluationTick = evaluationIndex;
                sample.eventCount = eventCount;
                sample.logicalOrder = 1u + static_cast<std::uint64_t>(slot) * a.evaluationTickCount + evaluationIndex;
                sample.mutation = true;
                sample.valid = true;
                if (kind == CudaSearchEvaluatorKind::CheckpointEvent || StrictlyBetter(sample, localBest, maximize)) localBest = sample;
                if (car.raceCompleted) finishes(); else if (stays) car.targetDone = true; else ends(localBest);
            } else if (publicTime >= a.evaluationStartTimeMs) {
                if (looksLater && car.judging && later.here.there) {   // (better than all before it)
                    later.kept = later.here;
                    later.kept.evaluationTick = evaluationIndex;
                    later.kept.timeMs = publicTime;
                } else if (looksLater && car.judging && checks != 0u && !(checkDistance < 1e300)) {   // (no better)
                } else if (CoreStunts && kind == CudaSearchEvaluatorKind::StuntPoints && localBest.valid && static_cast<double>(stuntPoints < 0 ? 0 : stuntPoints) <= localBest.score) {
                    // (no more points than an earlier tick had, as in all ticks but those of a landing)
                } else if (car.judging && !isSlower()) {
                    if (looksLater) { if (later.kept.known || checks == 0u) settle(); else later.kept.there = false; }
                    if (!CoreJudges || kind != CudaSearchEvaluatorKind::StuntPoints) look.Place(state);
                    bool reported = car.evaluatorReported != 0u;
                    DeviceSample sample;
                    if (CoreJudges && kind == CudaSearchEvaluatorKind::GateEntry) {
                        if constexpr (CoreJudges) sample = EvaluateGates(*a.evaluator, judged, previousPosition, previousVelocity, static_cast<double>(publicTime - a.tickDurationMs), static_cast<double>(publicTime),
                                                                       car.raceCompleted, velocityHold, &reported);
                    } else {
                        std::uint32_t stuntsScore = 0u;
                        if constexpr (CoreStunts) if (a.stunts) stuntsScore = stunts.stuntsScore;
                        sample = EvaluateState(*a.evaluator, judged, previousPosition, previousVelocity, static_cast<double>(publicTime - a.tickDurationMs),
                                               static_cast<double>(publicTime), stuntsScore, &reported, checks != 0u ? &checkDistance : nullptr);
                    }
                    if (!rulesLast) car.evaluatorReported = reported;
                    if (holdVelocity && sample.valid) {
                        sample.valid = velocityHold.Observe(tickIndex, static_cast<std::uint32_t>(a.evaluator->values[7]), a.evaluator->values[8], sample.score);
                    }
                    sample.candidateId = a.firstCandidateId + slot;
                    sample.candidateSlot = slot;
                    sample.evaluationTick = evaluationIndex;
                    sample.eventCount = eventCount;
                    sample.logicalOrder = 1u + static_cast<std::uint64_t>(slot) * a.evaluationTickCount + evaluationIndex;
                    sample.mutation = true;
                    if constexpr (CoreJudges) if (rulesLast) {
                        const bool counts = entersOnce ? sample.valid || reported != (car.evaluatorReported != 0u)
                                                                  : StrictlyBetter(sample, localBest, maximize) && (!a.betterOnly || StrictlyBetter(sample, a.candidateBestSamples[0], maximize));
                        if (counts) {
                            if (copiesLast) CopyJudged(state, judged, reads);
                            const bool broken = !EvaluateCondition(a.condition, a.conditionInstructionCount, judged, a.firstCandidateId + slot + 1u, a.lastImprovementTimeSeconds, a.lastRestartTimeSeconds, a.currentTimeSeconds,
                                                                      static_cast<double>(publicTime), previousValues, a.evaluator, stuntPoints, a.temporalWords != nullptr ? pastOf(slot) : nullptr);
                            if (broken) sample.valid = false; else car.evaluatorReported = reported;
                        } else sample.valid = false;
                    }
                    if (StrictlyBetter(sample, localBest, maximize)) { localBest = sample; if (speedAlone) fastest = fmaxf(fastest, squareOf(localBest)); }
                }
                ++evaluationIndex;
                if (car.raceCompleted) finishes();   // (its finish ends an attempt for every target)
                else if (entersOnce && car.evaluatorReported) {
                    if (stays) car.targetDone = true; else ends(localBest);
                } else if (noMorePoints) finishes();
            }
            ++tickIndex;
        }
    }
    if (drove != 0u) atomicAdd(a.whys + CoreDrove, drove);
#if defined(LANE_SAYS)
    if (nearlist::WarpLane() == 0u) for (std::uint32_t k = 0u; k < 4u; ++k) atomicAdd(a.whys + CoreRounds + k, said[k]);
#endif
    nearlist::Depart(near, steps);
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
    if (car.has && tickIndex == readAt) cuda::core::SaveScripts(scriptsAtHand);   // (no tick was made: 'save' was not there. What opening them did is kept all the same)
#endif
    // (no time was left to drive up to that tick once more: or it might never come to it)
    if (car.has && until != UINT32_MAX && !(CoreByTable && pauses != 0u)) {
        if (finishesHere && tickIndex == until) { if (!isMeasured()) takeFinish(); }   // (that goes on in the next launch)
        else if (!finishesHere || (tickIndex == readAt && !(measures && (flags & CoreComes) != 0u))) cold(coldUntil(until));   // (or it waits as any other, nearer to its finish now)
    }
    if constexpr (CoreByTable) barren = __any_sync(Everyone, drove != 0u) ? 0u : barren + 1u;
    if (car.has || (!car.waits && !empty && left())) *a.goesOn = 1u;
    over = a.limits.ticks != 0u && late(false);
    }
    // (what the launches before this one left to do in the same round of turns counts too)
    if (nearlist::WarpLane() == 0u && (*reinterpret_cast<volatile std::uint32_t *>(a.goesOn) != 0u || *reinterpret_cast<volatile std::uint32_t *>(a.cold) != 0u ||
                              *reinterpret_cast<volatile std::uint32_t *>(a.turns) < warps)) *a.running = 1u;
    nearlist::Arrive(near, steps);
    nearlist::Steps::Rest();
}

#if defined(__HIP_PLATFORM_AMD__)
__global__ __launch_bounds__(CoreBlockSize, FOREVERVALIDATOR_CORE_MINIMUM_BLOCKS) void SimulateSearchCoreKernel(const CoreArguments a) { SearchCore(a); }
// (hip_scratch_guard.h; null: the kernel there was takes the search)
const void *CudaCoreSearchKernel() {
    const void *const kernel = reinterpret_cast<const void *>(&SimulateSearchCoreKernel);
    return hip_scratch::Safe({{"search core", kernel}}, nullptr) ? kernel : nullptr;
}
#else
const void *CudaCoreSearchKernel() { return reinterpret_cast<const void *>(SimulateSearchCoreKernel); }
#endif

cudaError_t SetCudaCoreConstants(const void *constants, std::size_t bytes) {
    return cudaMemcpyToSymbolAsync(coreConstants, constants, bytes, 0u, cudaMemcpyHostToDevice, nullptr);
}
