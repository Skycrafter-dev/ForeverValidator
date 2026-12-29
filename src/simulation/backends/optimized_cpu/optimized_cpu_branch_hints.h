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

// Before the declaration of a function that the tick calls again and again. On
// Windows a function has to give the caller xmm6 to xmm15 back as they were:
// each of these would store and load all ten, for a caller that keeps nothing in
// them. This is the convention of the other systems, where they are free and
// vectors go in registers. All in a chain of calls need it: one without it stores
// the ten for those that it calls. The definition takes it from the declaration.
//
// None of them may catch an exception or have something to destroy when one goes
// through: Windows calls that part by itself, expecting its own convention, and
// the compiler does not see to it there. FV_TICK_CALL_APART goes before what has
// such a part and is called from them; it is not to be inlined there.
//
// The CMake option FOREVERVALIDATOR_WINDOWS_TICK_CALL=OFF leaves all this out.
#if defined(_WIN32) && defined(__x86_64__) && defined(__clang__) && \
    !defined(FOREVERVALIDATOR_NO_WINDOWS_TICK_CALL)
#define FV_TICK_CALL __attribute__((sysv_abi))
#define FV_TICK_CALL_APART __attribute__((noinline))
#else
#define FV_TICK_CALL
#define FV_TICK_CALL_APART
#endif
