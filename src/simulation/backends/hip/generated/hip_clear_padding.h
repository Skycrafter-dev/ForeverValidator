// Generated from src/simulation/backends/cuda/cuda_clear_padding.h by tools/hipify_backend.py. Do not edit.
#pragma once

namespace forevervalidator::simulation {

// The bytes between a value's fields, so that equal values have equal hashes.
// GCC 11 has the builtin too, but counts wrong behind an array of structures and
// clears bytes of other fields: there, and where there is no builtin, the
// padding stays as it is, and a configuration may be uploaded once more.
template<typename T>
void ClearPadding(T &value) {
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
    __builtin_clear_padding(&value);
#else
    static_cast<void>(value);
#endif
}

}  // namespace forevervalidator::simulation
