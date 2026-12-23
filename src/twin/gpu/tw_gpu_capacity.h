// A capacity and the buffers it stands for (host).
#ifndef TW_GPU_CAPACITY_H
#define TW_GPU_CAPACITY_H

namespace tw::gpu {

// `capacity` = `needed` once `allocate` has made every buffer it stands for, 0 when one of them failed: the buffers that
// failed are gone (DevBuffer::Alloc frees first), and a capacity kept or raised would make the next call skip them.
template <class T, class Allocate>
bool GrowCapacity(T &capacity, T needed, Allocate &&allocate) {
    capacity = T{};
    if (!allocate()) return false;
    capacity = needed;
    return true;
}

}  // namespace tw::gpu

#endif
