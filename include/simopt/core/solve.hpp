// Contracts between the oracle layer and the solvers (value objects).
#pragma once

#include <chrono>
#include <cstdint>
#include <limits>
#include <string>

namespace simopt {

/// Starting point of an iterative solve. It never changes the method, only the iteration count.
enum class InitialGuess {
    Zero,                   ///< interior set to zero (pseudocode of the thesis, Alg. 1 and 2)
    BoundaryInterpolation,  ///< linear interpolation of the Dirichlet data (ODE state only)
    Previous                ///< continue from the last approximation of the same equation
};

inline const char* toString(InitialGuess g) {
    switch (g) {
        case InitialGuess::Zero: return "zero";
        case InitialGuess::BoundaryInterpolation: return "boundary";
        case InitialGuess::Previous: return "previous";
    }
    return "?";
}

struct SolveControl {
    double tol = 1e-9;                 ///< stop when ||residual||_2 < tol
    long maxIters = 10'000'000;        ///< hard cap per call
};

enum class SolveStatus : std::uint8_t { Converged, MaxIterations, Stagnated, Diverged };

inline const char* toString(SolveStatus s) {
    switch (s) {
        case SolveStatus::Converged: return "converged";
        case SolveStatus::MaxIterations: return "max_iterations";
        case SolveStatus::Stagnated: return "stagnated";
        case SolveStatus::Diverged: return "diverged";
    }
    return "?";
}

struct SolveReport {
    double residual = std::numeric_limits<double>::quiet_NaN();  ///< final ||residual||_2 (thesis definition)
    double initialResidual = std::numeric_limits<double>::quiet_NaN();
    long iters = 0;                                              ///< solver iterations (sweeps / matvecs)
    SolveStatus status = SolveStatus::Converged;
    double seconds = 0.0;

    bool converged() const { return status == SolveStatus::Converged; }
    bool usable() const { return status != SolveStatus::Diverged; }
};

class Stopwatch {
public:
    Stopwatch() : t0_(std::chrono::steady_clock::now()) {}
    double seconds() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    }
    void reset() { t0_ = std::chrono::steady_clock::now(); }

private:
    std::chrono::steady_clock::time_point t0_;
};

}  // namespace simopt
