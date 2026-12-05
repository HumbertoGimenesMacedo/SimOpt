#include "simopt/core/solve.hpp"

#include <chrono>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define SIMOPT_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#include <x86intrin.h>
#endif
#endif

namespace simopt::clock {

namespace {

std::uint64_t steadyNs() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

bool invariantTsc() {
#ifdef SIMOPT_X86
#if defined(_MSC_VER)
    int r[4];
    __cpuid(r, 0x80000000);
    if (static_cast<unsigned>(r[0]) < 0x80000007u) return false;
    __cpuid(r, 0x80000007);
    return (r[3] >> 8) & 1;
#else
    unsigned a, b, c, d;
    if (!__get_cpuid(0x80000007, &a, &b, &c, &d)) return false;
    return (d >> 8) & 1;
#endif
#else
    return false;
#endif
}

bool tsc() {
    static const bool v = invariantTsc();
    return v;
}

double calibratePeriod() {
    if (!tsc()) return 1e-9;
    // count TSC ticks over ~10 ms of steady_clock; the two readings at each end bracket the window
    const std::uint64_t n0 = steadyNs(), t0 = ticks();
    std::uint64_t n1 = n0;
    while (n1 - n0 < 10'000'000) n1 = steadyNs();
    const std::uint64_t t1 = ticks();
    return static_cast<double>(n1 - n0) * 1e-9 / static_cast<double>(t1 - t0);
}

double& period() {
    static double p = calibratePeriod();
    return p;
}

}  // namespace

std::uint64_t ticks() {
#ifdef SIMOPT_X86
    if (tsc()) return __rdtsc();
#endif
    return steadyNs();
}

double secondsPerTick() { return period(); }

void calibrate() { (void)period(); }

}  // namespace simopt::clock
