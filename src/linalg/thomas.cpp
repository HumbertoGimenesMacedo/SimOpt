#include "simopt/linalg/thomas.hpp"

#include <cmath>
#include <stdexcept>

namespace simopt::linalg {

ToeplitzThomas::ToeplitzThomas(int n, double sub, double diag, double sup)
    : n_(n), sub_(sub), inv_(static_cast<std::size_t>(n)), cp_(static_cast<std::size_t>(n)) {
    if (n < 1) throw std::invalid_argument("ToeplitzThomas: n must be >= 1");
    double cprev = 0.0;
    for (int i = 0; i < n; ++i) {
        const double pivot = diag - sub * cprev;
        if (!std::isfinite(pivot) || std::abs(pivot) < 1e-300)
            throw std::invalid_argument("ToeplitzThomas: zero or non-finite pivot");
        inv_[i] = 1.0 / pivot;
        cp_[i] = (i == n - 1) ? 0.0 : inv_[i] * sup;
        cprev = cp_[i];
    }
}

void ToeplitzThomas::solveBatchedAccumulate(double* x, int count, std::ptrdiff_t ld, double* acc,
                                            std::ptrdiff_t ldAcc) const {
    const double a = sub_;
    {
        const double inv0 = inv_[0];
        for (int s = 0; s < count; ++s) x[s] = inv0 * (x[s] - a * 0.0);
    }
    for (int i = 1; i < n_; ++i) {
        double* __restrict xi = x + i * ld;
        const double* __restrict xm = x + (i - 1) * ld;
        const double inv = inv_[i];
        for (int s = 0; s < count; ++s) xi[s] = inv * (xi[s] - a * xm[s]);
    }
    {
        double* __restrict xl = x + (n_ - 1) * ld;
        double* __restrict al = acc + (n_ - 1) * ldAcc;
        for (int s = 0; s < count; ++s) al[s] += xl[s];
    }
    for (int i = n_ - 2; i >= 0; --i) {
        double* __restrict xi = x + i * ld;
        const double* __restrict xp = x + (i + 1) * ld;
        double* __restrict ai = acc + i * ldAcc;
        const double c = cp_[i];
        for (int s = 0; s < count; ++s) {
            xi[s] = xi[s] - c * xp[s];
            ai[s] += xi[s];
        }
    }
}

}  // namespace simopt::linalg
