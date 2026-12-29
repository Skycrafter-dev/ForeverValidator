#ifndef TMNF_REPLAY_DETERMINISTIC_EXECUTION_H
#define TMNF_REPLAY_DETERMINISTIC_EXECUTION_H

#include <cfenv>
#include <cstdint>

class CMwCmdBufferCore;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define TMNF_ASKS_X87_DIRECTLY 1
#else
#define TMNF_ASKS_X87_DIRECTLY 0
#endif

namespace tmnf::simulation {

// std::fegetround() == FE_TONEAREST for the unit that the C library asks. Its
// call takes longer than many a part of a tick.
inline bool X87RoundsToNearest() noexcept {
#if TMNF_ASKS_X87_DIRECTLY
    std::uint16_t control;
    __asm__ __volatile__("fnstcw %0" : "=m"(control));
    return (control & 0x0c00u) == 0u;
#else
    return std::fegetround() == FE_TONEAREST;
#endif
}

class DeterministicExecutionScope {
public:
    DeterministicExecutionScope();
    ~DeterministicExecutionScope();

    DeterministicExecutionScope(const DeterministicExecutionScope &) = delete;
    DeterministicExecutionScope &operator=(
            const DeterministicExecutionScope &) = delete;

    bool Established() const noexcept;
    bool Restore() noexcept;
    static bool IsActive() noexcept;

private:
    std::fenv_t savedEnvironment_{};
    CMwCmdBufferCore *savedCommandBuffer_ = nullptr;
    std::uint32_t savedRandomState_ = 1u;
#if defined(__i386__) || defined(__x86_64__)
    unsigned int savedMxcsr_ = 0u;
#endif
    // The flags that x87 calculations raise.
    int savedFlags_ = 0;
    bool onlyFlagsChange_ = false;
    bool environmentCaptured_ = false;
    bool established_ = false;
    bool restored_ = false;
    bool ownsActiveScope_ = false;
};

}  // namespace tmnf::simulation

#endif
