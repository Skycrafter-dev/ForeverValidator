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

// What a search leaves free: 15% of the card, at least 512 MiB. Where others hold most of the card (mostFree: the most this process has seen
// free) a quarter of what they left, at least those 512 MiB: 15% of an 8 GB card would be all that the kernels' stacks leave of 2 GB.
inline std::uint64_t GpuMemoryKeptFree(std::uint64_t total, std::uint64_t mostFree) {
    return std::max<std::uint64_t>(512ull * 1024 * 1024,
            std::min<std::uint64_t>(total / 100 * 15 + (total % 100 * 15 + 99) / 100, mostFree / 4));
}
// The most memory that this process has seen free on a card, now included.
inline std::uint64_t MostGpuMemoryFree(std::uint64_t available) {
    static std::atomic<std::uint64_t> most{0};
    std::uint64_t seen = most.load();
    while (seen < available && !most.compare_exchange_weak(seen, available)) {}
    return std::max(seen, available);
}

inline bool GpuAllocationFitsBudget(std::uint64_t bytes, std::uint64_t available,
                                    std::uint64_t total, std::uint64_t mostFree = std::numeric_limits<std::uint64_t>::max()) {
    if (total == 0 || available > total) return false;
    const auto headroom = GpuMemoryKeptFree(total, mostFree);
    const auto margin = bytes / 100 * 15 + (bytes % 100 * 15 + 99) / 100;
    return available > headroom && bytes <= available - headroom &&
            margin <= available - headroom - bytes;
}
inline bool GpuAllocationFitsNow(std::uint64_t bytes, std::uint64_t available, std::uint64_t total) {
    return GpuAllocationFitsBudget(bytes, available, total, MostGpuMemoryFree(available));
}
}  // namespace forevervalidator::simulation
#endif
