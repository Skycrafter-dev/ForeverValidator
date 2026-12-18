#include "format/pack/installed/installed_pack_image.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>

namespace {
using Bytes = std::vector<std::byte>;
InstalledPackImage Publish(const Bytes &bytes, const char *name, const Bytes &catalog) {
    return InstalledPackImage::ShareVerified(InstalledPackImage::Copy(bytes.data(), bytes.size()), name, catalog);
}
bool IdentityAndLifetime() {
    Bytes bytes(8192u, std::byte{12}); const Bytes cat{std::byte{31},std::byte{3}};
    auto a = Publish(bytes,"test-asset",cat);
    auto b = Publish(bytes,"test-asset",cat);
    if (!a.Data() || a.Data()!=b.Data()) return false;
    auto c = Publish(bytes,"other-test-asset",cat);
    if (c.Data()==a.Data()) return false;
    Bytes otherCat=cat; otherCat.back()=std::byte{4};
    auto d = Publish(bytes,"test-asset",otherCat);
    if (d.Data()==a.Data()) return false;
    Bytes other=bytes; other[4071]=std::byte{14};
    auto e = Publish(other,"test-asset",cat);
    if (e.Data()==a.Data() || e.Data()[4071]!=14 || a.Data()[4071]!=12) return false;
    // Reserve the next allocation before releasing the two holders, so address
    // reuse by malloc cannot make a process-lifetime leak pass this assertion.
    auto next=InstalledPackImage::Copy(bytes.data(),bytes.size());
    const auto *fresh=next.Data();
    a={}; b={};
    auto after=InstalledPackImage::ShareVerified(std::move(next),"test-asset",cat);
    return after.Data()==fresh;
}
bool Threaded() {
    constexpr std::size_t n=8;
    const Bytes bytes(128u*1024u,std::byte{93}); const Bytes cat{std::byte{1}};
    std::array<InstalledPackImage,n> images;
    std::array<std::thread,n> threads; std::atomic<std::size_t> ready{0};
    for (std::size_t i=0;i<n;++i) {
        threads[i]=std::thread([&,i]{
            ++ready;
            while (ready.load()!=n) std::this_thread::yield();
            images[i]=Publish(bytes,"parallel-test",cat);
        });
    }
    for (auto &t:threads) t.join();
    for (const auto &im:images) if (im.Data()!=images[0].Data() || im.Data()[79000]!=93) return false;
    return true;
}
}
int main() {
    const bool identity=IdentityAndLifetime();
    const bool threads=Threaded();
    std::cout << "exact-scoped-identity-and-release=" << identity
              << " independent-thread-publications=" << threads << '\n';
    return !(identity && threads);
}
