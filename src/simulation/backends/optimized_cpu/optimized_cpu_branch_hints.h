#pragma once

// What a branch of a hot kernel nearly always does. The compiler moves the
// other side out of the way; both sides stay correct.
#if defined(__GNUC__) || defined(__clang__)
#define FV_LIKELY(condition) __builtin_expect(static_cast<bool>(condition), 1)
#define FV_UNLIKELY(condition) __builtin_expect(static_cast<bool>(condition), 0)
#else
#define FV_LIKELY(condition) (condition)
#define FV_UNLIKELY(condition) (condition)
#endif
