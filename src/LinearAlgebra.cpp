#include "LinearAlgebra.hpp"

#include <cassert>
#include <stdexcept>
#include <cmath>


void LinearAlgebra::scalarThomas(double aBar,
                           double bBar,
                           double cBar,
                           const arma::vec& dBar,
                           arma::vec& u)
{
    // Infer system size
    int n = static_cast<int>(dBar.n_elem);

    // --- [0] Preconditions (debug only) ---
    // Must have at least two unknowns for a tridiagonal system
    assert(n >= 2 &&
           "Thomas solver: system size n must be >= 2");
    // RHS must be finite
    assert(dBar.is_finite() &&
           "Thomas solver: dBar contains NaN or Inf");
    // Coefficients must be finite
    assert(std::isfinite(aBar) && std::isfinite(bBar) && std::isfinite(cBar) &&
           "Thomas solver: coefficients must be finite");
    // (Optional) strict diagonal dominance for stability
    assert(std::abs(bBar) > std::abs(aBar) + std::abs(cBar) &&
           "Thomas solver may be unstable: main diagonal not strictly dominant");

    // --- [1] Preallocate working arrays ---
    arma::vec cPrime(n + 1, arma::fill::zeros);
    arma::vec dPrime(n + 1, arma::fill::zeros);

    // --- [2] Forward sweep (i = 1..n) ---
    for (int i = 1; i <= n; ++i) {
        double denom = bBar - aBar * cPrime[i - 1];
        if (!std::isfinite(denom) || std::abs(denom) < 1e-14) {
            throw std::runtime_error(
                "Thomas solver failed: zero or non‐finite pivot at i=" +
                std::to_string(i));
        }
        double invDen = 1.0 / denom;

        cPrime[i]   = (i == n ? 0.0 : invDen * cBar);
        dPrime[i]   = invDen * (dBar[i - 1] - aBar * dPrime[i - 1]);

        if (!std::isfinite(cPrime[i]) || !std::isfinite(dPrime[i])) {
            throw std::runtime_error(
                "Thomas solver failed: non‐finite intermediate at i=" +
                std::to_string(i));
        }
    }

    // --- [3] Back substitution (j = n-1..0) ---
    u.set_size(n);
    double next = 0.0;
    for (int j = n - 1; j >= 0; --j) {
        u[j] = dPrime[j + 1] - cPrime[j + 1] * next;
        next = u[j];
        if (!std::isfinite(u[j])) {
            throw std::runtime_error(
                "Thomas solver failed: non‐finite solution at j=" +
                std::to_string(j));
        }
    }
}