/// @file
/// Portable deterministic randomness. std::mt19937_64's output sequence is fixed by the C++
/// standard, but std::uniform_int_distribution and std::shuffle are not, so we implement the
/// bounded draw and the shuffle ourselves: the same seed gives the same samples on every platform.
#pragma once

#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace simopt {

class PortableRng {
public:
    explicit PortableRng(std::uint64_t seed) : eng_(seed) {}

    /// Uniform integer in [0, n) by rejection (no modulo bias).
    std::uint64_t below(std::uint64_t n) {
        const std::uint64_t limit = UINT64_MAX - (UINT64_MAX % n);
        std::uint64_t r;
        do r = eng_(); while (r >= limit);
        return r % n;
    }

    template <class T>
    void shuffle(std::vector<T>& v) {  // Fisher-Yates
        for (std::size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[below(i)]);
    }

private:
    std::mt19937_64 eng_;
};

}  // namespace simopt
