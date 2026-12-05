// The reduced-space problem of the thesis (Sec. 2.2): R(z, u) = 0, F(z) = f(z, u(z)).
//
// A Problem is immutable and reentrant: all mutable state (u, psi, buffers, warm starts) lives in
// a Workspace created by the problem itself (Factory Method). Several workspaces (threads, or a
// separate one for reference gradients) can share one Problem.
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "simopt/core/solve.hpp"
#include "simopt/core/types.hpp"

namespace simopt::problems {

enum class Equation { State, Adjoint };

class Workspace {
public:
    virtual ~Workspace() = default;
};

/// Grid field for output (fields are written by the app layer, never by algorithms).
struct Field {
    std::string name;
    int rows = 0, cols = 0;   ///< cols = 1 for 1-D fields; column-major
    std::vector<double> x;    ///< 1-D node coordinates (per axis)
    Vec values;
};

/// Reference data used by the objective (for plots and checks).
struct Measurements {
    std::vector<int> index;   ///< linear index into the state vector
    std::vector<double> x, y; ///< physical coordinates (y empty in 1-D)
    Vec target;               ///< u*_i
};

class Problem {
public:
    virtual ~Problem() = default;

    virtual std::string name() const = 0;
    virtual std::size_t designDim() const = 0;
    virtual std::size_t stateDim() const = 0;
    virtual std::unique_ptr<Workspace> makeWorkspace() const = 0;

    /// Solves R(z, u) = 0 until ||R||_2 < ctl.tol (residual as defined in the thesis).
    virtual SolveReport solveState(const Vec& z, const SolveControl& ctl, Workspace& ws) const = 0;
    /// Solves the adjoint equation at the state currently held by `ws`.
    virtual SolveReport solveAdjoint(const Vec& z, const SolveControl& ctl, Workspace& ws) const = 0;
    /// Reduced gradient grad_z F - (dR/dz)^T psi with the current (u, psi) of `ws`.
    virtual void reducedGradient(const Vec& z, const Workspace& ws, Vec& grad) const = 0;
    /// F(z) evaluated with the current state of `ws` (no solve).
    virtual double objective(const Vec& z, const Workspace& ws) const = 0;
    /// True when the reduced objective is quadratic in z (state linear in z, least-squares
    /// misfit), so its Hessian is constant and a Lipschitz constant estimated at one point is
    /// exact everywhere (used by the theory step rule).
    virtual bool constantHessian() const { return false; }

    /// Forget the warm start of one equation (its next solve starts from zero).
    virtual void resetWarmStart(Workspace& ws, Equation eq) const = 0;
    void resetWarmStart(Workspace& ws) const {
        resetWarmStart(ws, Equation::State);
        resetWarmStart(ws, Equation::Adjoint);
    }

    virtual Field stateField(const Workspace& ws) const = 0;
    virtual Measurements measurements() const = 0;
    /// Parameters for the run record (key, value as text).
    virtual std::vector<std::pair<std::string, std::string>> describe() const = 0;
};

}  // namespace simopt::problems
