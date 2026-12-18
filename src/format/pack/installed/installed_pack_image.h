#pragma once

#include <cstddef>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

// The opaque input of a pack, not a reader or a catalog. Once published
// the vector itself is const; opening/closing one reader cannot affect any
// other reader. No global cache, decoder or mutable view lives here.
class InstalledPackImage {
public:
    InstalledPackImage() = default;

    static InstalledPackImage Take(std::vector<std::byte> &&bytes) {
        return InstalledPackImage(std::make_shared<const Storage>(std::move(bytes)));
    }

    // Intern only bytes which the caller has fetched and successfully opened
    // using its own provider and catalog. Readers and their caches stay local.
    static InstalledPackImage ShareVerified(InstalledPackImage input,
                                            std::string_view packName,
                                            const std::vector<std::byte> &catalog);

    // Compatibility for callers which retain ownership of their input.
    static InstalledPackImage Copy(const void *source, std::size_t size) {
        if (source == nullptr || size == 0u) return {};
        const auto *first = static_cast<const std::byte *>(source);
        return InstalledPackImage(std::make_shared<const Storage>(first, first + size));
    }

    std::size_t Size() const noexcept { return data_ ? data_->size() : 0u; }
    const unsigned char *Data() const noexcept {
        return Size() ? reinterpret_cast<const unsigned char *>(data_->data()) : nullptr;
    }

private:
    using Storage = std::vector<std::byte>;
    explicit InstalledPackImage(std::shared_ptr<const Storage> data) : data_(std::move(data)) {}
    std::shared_ptr<const Storage> data_;
};
