#include "format/pack/installed/installed_pack_image.h"

#include <array>
#include <cstring>
#include <mutex>
#include <string>

InstalledPackImage InstalledPackImage::ShareVerified(
        InstalledPackImage input, std::string_view packName, const std::vector<std::byte> &catalog) {
    // Don't retain failed/unknown artifacts or unbounded metadata.
    if (!input.Size() || packName.empty() || packName.size() > 256u ||
        catalog.empty() || catalog.size() > 1u << 20u) return input;
    struct Publication {
        std::shared_ptr<const Storage> payload;
        std::string name;
        std::vector<std::byte> catalog;
    };
    struct Bucket {
        std::mutex mutex;
        std::array<std::weak_ptr<const Publication>, 8> records;
    };
    // Indexing is only an optimization. A match always requires the complete
    // name, catalog and exact byte sequence. No cached authorization or decode.
    static std::array<Bucket, 8> buckets;
    std::size_t hint = input.Size();
    for (unsigned char c : packName) hint = hint * 31u + c;
    auto &bucket = buckets[hint % buckets.size()];
    const std::lock_guard<std::mutex> lock(bucket.mutex);
    std::weak_ptr<const Publication> *available = nullptr;
    for (auto &slot : bucket.records) {
        const auto candidate = slot.lock();
        if (!candidate) {
            if (!available) available = &slot;
            continue;
        }
        if (candidate->payload->size() == input.Size() && candidate->name == packName &&
            candidate->catalog == catalog &&
            std::memcmp(candidate->payload->data(), input.Data(), input.Size()) == 0) {
            return InstalledPackImage(std::shared_ptr<const Storage>(candidate, candidate->payload.get()));
        }
    }
    // A cold or unusually diverse workload is always correct without pooling.
    // The index owns no pack or catalog, and cannot grow without bound.
    if (!available) return input;
    auto publication = std::make_shared<const Publication>(
            Publication{input.data_, std::string(packName), catalog});
    *available = publication;
    return InstalledPackImage(std::shared_ptr<const Storage>(publication, publication->payload.get()));
}
