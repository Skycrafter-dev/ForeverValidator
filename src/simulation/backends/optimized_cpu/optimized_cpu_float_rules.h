#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_FLOAT_RULES_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_FLOAT_RULES_H

// First include of a file of the tick, so that it covers the headers after it,
// the intrinsics' too. clang-cl is called with /fp:strict: every operation could
// then read the rounding mode and raise a flag, and the optimizer may move, join
// or drop none. The tick runs in DeterministicExecutionScope (round to nearest,
// nothing trapped) and none of these files reads a flag that an operation left.
// So they get the rules of the Linux builds, up to the end of the file. No value
// changes: no reassociation, no reciprocals, no contraction, denormals as ever.
// Files that read flags (optimized_cpu_compiled_tuning_curve.cpp) stay without.
#if defined(__clang__)
#pragma float_control(except, off)
#pragma STDC FENV_ACCESS OFF
#pragma clang fp exceptions(ignore) contract(off)
#endif

#endif
