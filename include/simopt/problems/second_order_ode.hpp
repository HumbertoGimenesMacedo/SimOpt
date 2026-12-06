/// @file
/// Parameter estimation for a second-order linear ODE (thesis, Sec. 2.2.3 and 7.2):
///
///     z0 y'' + z1 y' + z2 y = z3 + z4 x + z5 x^2,  x in (0,1),  y(0) = z6, y(1) = z7,
///     F(z) = sum_{i in I} (u_i(z) - u*_i)^2  [+ lambda (z0 - target)^2, see Options::lambda]
///
/// State and adjoint equations are solved by SOR with the relaxation factor of eq. (2.48).
#pragma once

#include "simopt/linalg/sor.hpp"
#include "simopt/problems/problem.hpp"

namespace simopt::problems {

class SecondOrderOde final : public Problem {
public:
    enum class OmegaFormula {
        Thesis,  ///< eq. (2.48): rho_J = 2 sqrt(a c) cos(pi/(M+1)) / |b|
        Legacy   ///< original code: rho_J = |a + c| cos(pi/(M+1)) / |b| (kept for regression)
    };
    struct Options {
        int M = 64;                                  ///< interior grid points
        int nP = 12;                                 ///< number of measurements
        Vec zRef = {1, -3, -4, 1, 1, 5, 0, 0};       ///< generates u* (Sec. 7.2.1)
        /// Tikhonov term lambda (z0 - lambdaTarget)^2. The objective (2.18) of the thesis has no
        /// such term, but the code that produced Ch. 7 used lambda = 10: without it z0..z5 are
        /// only determined up to a common scale (the ODE is homogeneous in them).
        double lambda = 10.0;
        double lambdaTarget = 1.0;
        OmegaFormula omega = OmegaFormula::Thesis;
        InitialGuess stateGuess = InitialGuess::Previous;
        InitialGuess adjointGuess = InitialGuess::Previous;
        linalg::SorSafeguards sor{};
    };

    explicit SecondOrderOde(Options opt);

    std::string name() const override { return "ode"; }
    std::size_t designDim() const override { return 8; }
    std::size_t stateDim() const override { return static_cast<std::size_t>(P_); }
    std::unique_ptr<Workspace> makeWorkspace() const override;

    SolveReport solveState(const Vec& z, const SolveControl& ctl, Workspace& ws) const override;
    SolveReport solveAdjoint(const Vec& z, const SolveControl& ctl, Workspace& ws) const override;
    void reducedGradient(const Vec& z, const Workspace& ws, Vec& grad) const override;
    /// Constants of ||g~ - grad F(z)|| <= dR ||R|| + dPsi ||r|| + q ||R|| (2a ||R|| + ||r||) at z:
    /// exact state and adjoint by Thomas (O(M), only for the constants), the 8 x M maps of the
    /// linearized error, their spectral norms, and a = ||A(z)^-1||_2 for the quadratic term.
    std::optional<ErrorConstants> errorConstants(const Vec& z) const override;
    bool providesErrorConstants() const override { return true; }
    double objective(const Vec& z, const Workspace& ws) const override;
    void resetWarmStart(Workspace& ws, Equation eq) const override;
    using Problem::resetWarmStart;

    Field stateField(const Workspace& ws) const override;
    Measurements measurements() const override;
    std::vector<std::pair<std::string, std::string>> describe() const override;

    /// Closed-form solution of the BVP (thesis, App. A.1); requires z1^2 - 4 z0 z2 >= 0.
    static double analyticalSolution(const Vec& z, double x);
    const Options& options() const { return opt_; }
    /// Relaxation factor used for parameters z.
    double relaxation(const Vec& z) const;

private:
    /// relaxation(z), cached in the workspace for repeated solves at the same z
    double cachedRelaxation(const Vec& z, Workspace& w) const;
    struct Coeffs {
        double a, b, c;  // sub, diag, super of T_M(a, b, c), eq. (2.33)
    };
    Coeffs coeffs(const Vec& z) const;

    Options opt_;
    int M_, P_;
    double dx_, invDx2_, inv2Dx_, cosPi_;
    Vec x_, x2_;
    std::vector<int> I_;  ///< measured grid indices (sorted, unique)
    Vec uStar_;
};

}  // namespace simopt::problems
