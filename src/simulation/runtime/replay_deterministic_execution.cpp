#include "simulation/runtime/replay_deterministic_execution.h"
#include "engine/game/game_random_sequence.h"
#include "engine/core/mw_cmd_buffer_core.h"
#include "engine/resources/system_fid_parameters.h"
#if defined(__i386__) || defined(__x86_64__)
#include <xmmintrin.h>
#endif

namespace tmnf::simulation {
namespace {

constexpr unsigned int DeterministicMxcsr = 0x1f80u;
constexpr unsigned int MxcsrFlags = 0x3fu;
thread_local unsigned int ActiveExecutionScopeCount = 0u;

#if defined(__x86_64__)
int X87Flags() noexcept {
#if TMNF_ASKS_X87_DIRECTLY
    std::uint16_t status;
    __asm__ __volatile__("fnstsw %0" : "=a"(status));
    return status & 0x3f;
#else
    return std::fetestexcept(FE_ALL_EXCEPT);
#endif
}
#endif

}  // namespace

DeterministicExecutionScope::DeterministicExecutionScope() {
    if (ActiveExecutionScopeCount != 0u ||
        CSystemFidParameters::ActiveScopeCount() != 0u) {
        return;
    }

#if defined(__x86_64__)
    // Mostly the environment is the deterministic one already, but for flags.
    // To load one waits for all calculations before.
    savedMxcsr_ = _mm_getcsr();
    if ((savedMxcsr_ & ~MxcsrFlags) == DeterministicMxcsr &&
        X87RoundsToNearest()) {
        savedCommandBuffer_ = CMwCmdBufferCore::Current();
        savedRandomState_ = CaptureGameRandomState();
        savedFlags_ = X87Flags();
        onlyFlagsChange_ = true;
        environmentCaptured_ = true;
        ResetGameRandomSequence();
        ++ActiveExecutionScopeCount;
        ownsActiveScope_ = true;
        established_ = true;
        return;
    }
#endif
    if (std::fegetenv(&savedEnvironment_) != 0) {
        return;
    }
    environmentCaptured_ = true;
    savedCommandBuffer_ = CMwCmdBufferCore::Current();
    savedRandomState_ = CaptureGameRandomState();
#if defined(__i386__) || defined(__x86_64__)
    savedMxcsr_ = _mm_getcsr();
#endif

    if (std::fesetround(FE_TONEAREST) != 0) {
        Restore();
        return;
    }
#if defined(__i386__) || defined(__x86_64__)
    _mm_setcsr(DeterministicMxcsr);
    if (_mm_getcsr() != DeterministicMxcsr) {
        Restore();
        return;
    }
#endif
    if (std::fegetround() != FE_TONEAREST) {
        Restore();
        return;
    }

    ResetGameRandomSequence();
    ++ActiveExecutionScopeCount;
    ownsActiveScope_ = true;
    established_ = true;
}

DeterministicExecutionScope::~DeterministicExecutionScope() {
    Restore();
}

bool DeterministicExecutionScope::Established() const noexcept {
    return established_ && !restored_;
}

bool DeterministicExecutionScope::Restore() noexcept {
    if (restored_) {
        return true;
    }
    restored_ = true;

    if (!environmentCaptured_ && !ownsActiveScope_) {
        return true;
    }

    bool success = true;
    if (CSystemFidParameters::ActiveScopeCount() != 0u) {
        CSystemFidParameters::StaticRelease();
        success = false;
    }

    if (environmentCaptured_) {
        RestoreGameRandomState(savedRandomState_);
        CMwCmdBufferCore::RestoreCurrent(savedCommandBuffer_);
        if (onlyFlagsChange_) {
#if defined(__x86_64__)
            if (_mm_getcsr() != savedMxcsr_) {
                _mm_setcsr(savedMxcsr_);
            }
            if ((X87Flags() & ~savedFlags_) != 0) {
                const int raised =
                        std::fetestexcept(FE_ALL_EXCEPT) & ~savedFlags_;
                if (std::feclearexcept(raised) != 0) {
                    success = false;
                }
                if (_mm_getcsr() != savedMxcsr_) {
                    _mm_setcsr(savedMxcsr_);
                }
            }
#endif
        } else if (std::fesetenv(&savedEnvironment_) != 0) {
            success = false;
        }
#if defined(__i386__) || defined(__x86_64__)
        if (!onlyFlagsChange_) {
            _mm_setcsr(savedMxcsr_);
            if (_mm_getcsr() != savedMxcsr_) {
                success = false;
            }
        }
#endif
    }

    if (ownsActiveScope_) {
        if (ActiveExecutionScopeCount == 0u) {
            success = false;
        } else {
            --ActiveExecutionScopeCount;
        }
        ownsActiveScope_ = false;
    }
    established_ = false;
    return success;
}

bool DeterministicExecutionScope::IsActive() noexcept {
    return ActiveExecutionScopeCount != 0u;
}

}  // namespace tmnf::simulation
