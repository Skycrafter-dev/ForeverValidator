#ifndef FOREVERVALIDATOR_GPU_MEMORY_BUDGET_H
#define FOREVERVALIDATOR_GPU_MEMORY_BUDGET_H
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <string>

namespace forevervalidator::simulation {
// The card's own count of its free memory, where its driver gives one (Linux
// amdgpu, by the card's PCI bus id). HIP's free memory leaves out what
// graphics hold (the desktop, a game, a browser): a batch sized by it alone
// can overfill the card, and the card then runs searches many times slower.
inline std::optional<std::uint64_t> CardFreeMemoryBytes(
        std::string pciBusId, const std::string &devices = "/sys/bus/pci/devices") {
    for (char &c : pciBusId) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const auto read = [&](const char *name) -> std::optional<std::uint64_t> {
        std::ifstream file(devices + "/" + pciBusId + "/" + name);
        std::uint64_t value = 0;
        if (!(file >> value)) return std::nullopt;
        return value;
    };
    const auto total = read("mem_info_vram_total");
    const auto used = read("mem_info_vram_used");
    if (!total || !used || *used > *total) return std::nullopt;
    return *total - *used;
}

// How a GPU search's diagnostic begins when the card's memory held too little
// for its batch (a smaller one may fit): the sandbox reports it as an
// allocation failure.
inline constexpr char kGpuMemoryShortfall[] = "not enough GPU memory: ";
// In the diagnostic of a batch whose results are garbage: the card's driver
// reset it, and nothing on it is what it was (ForeverTAS looks for it too).
inline constexpr char kGpuReset[] = "its driver probably reset it";

// What a search leaves free: 15% of the card. Where others hold most of the card (ours: what is free now and what the searches hold) a quarter
// of what they leave, at least 64 MiB. (It was 512 MiB at the least: with 1.5 GB free the kernels' stacks take 0.9 to 1.3 of them, and a search
// waited for ever for memory that nobody else had.)
inline std::uint64_t GpuMemoryKeptFree(std::uint64_t total, std::uint64_t ours) {
    return std::max<std::uint64_t>(64ull * 1024 * 1024,
            std::min<std::uint64_t>(total / 100 * 15 + (total % 100 * 15 + 99) / 100, ours / 4));
}
// NVIDIA's driver takes a stack for every thread that the card can hold when a kernel is launched, be it for one attempt, as large as the largest
// kernel so far wants it, and keeps it. (frame: a kernel's bytes a thread; threads: as the driver counts them, 30 x 1,536 on an RTX 5060, where 0.95 to
// 0.98 of the product was gone.)
inline std::uint64_t GpuStackBytes(std::uint64_t frame, std::uint64_t threads) { return frame * threads; }
// Whether a kernel with such a frame leaves enough of the free memory to search with. taken: the largest frame launched so far; always: the
// frame of a kernel that runs in any case.
inline bool GpuStacksLeaveRoom(std::uint64_t frame, std::uint64_t taken, std::uint64_t always, std::uint64_t threads, std::uint64_t available) {
    if (frame <= std::max(taken, always)) return true;
    return available >= GpuStackBytes(frame - taken, threads) + (std::uint64_t{48} << 20);
}
// What this process's searches hold of the cards' memory.
inline std::atomic<std::uint64_t> &GpuSearchMemoryHeld() {
    static std::atomic<std::uint64_t> held{0};
    return held;
}

inline bool GpuAllocationFitsBudget(std::uint64_t bytes, std::uint64_t available,
                                    std::uint64_t total, std::uint64_t ours = std::numeric_limits<std::uint64_t>::max()) {
    if (total == 0 || available > total) return false;
    const auto headroom = GpuMemoryKeptFree(total, ours);
    const auto margin = bytes / 100 * 15 + (bytes % 100 * 15 + 99) / 100;
    return available > headroom && bytes <= available - headroom &&
            margin <= available - headroom - bytes;
}
inline bool GpuAllocationFitsNow(std::uint64_t bytes, std::uint64_t available, std::uint64_t total) {
    return GpuAllocationFitsBudget(bytes, available, total, available + GpuSearchMemoryHeld());
}
}  // namespace forevervalidator::simulation
#endif
