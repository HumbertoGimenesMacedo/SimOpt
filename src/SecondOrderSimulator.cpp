#include "SecondOrderSimulator.hpp"
#include "Utils.hpp"
#include "LinearAlgebra.hpp"

#include <stdexcept>

SecondOrderSimulator::SecondOrderSimulator(int M, double L, int nP,
                                           const arma::vec& zRef,
                                           AdjointMethod method)
    : M_(M), P_(M + 2), L_(L), nP_(nP), zRef_(zRef), method_(method) {
    initialize();
}

void SecondOrderSimulator::initialize() {
    // === Step 1: Compute uniform grid spacing ===
    dx_ = L_ / (M_ + 1);  // M interior points ⇒ (M + 1) intervals

    // === Step 2: Generate grid vector with P = M + 2 points ===
    // Grid points: x = [0, dx, 2dx, ..., L]
    x_ = arma::regspace(0, M_ + 1) * dx_;

    // === Step 3: Compute squared grid points (x_i^2) ===
    xS_ = arma::square(x_);

    // === Step 4: Precompute finite difference constants ===
    dxSquare_    = dx_ * dx_;            // dx²
    invDxSquare_ = 1.0 / dxSquare_;      // 1 / dx²
    inv2Dx_      = 1.0 / (2.0 * dx_);    // 1 / (2·dx)

    // === Step 5: Compute sampled indices using hypercube sampling ===
    S_ = Utils::hypercubeSample(M_, nP_, L_, false);

    // === Step 6: Compute reference coordinates and their analytical values ===
    xRef_ = arma::vec(nP_, arma::fill::zeros);
    uRef_ = arma::vec(nP_, arma::fill::zeros);

    for (arma::uword i = 0; i < S_.n_elem; ++i) {
        xRef_(i) = x_(S_(i));
        uRef_(i) = analyticalSolution(zRef_, xRef_(i));
    }

    // === Step 7: Initialize solver-related vectors for warm start ===
    phi_  = arma::vec(P_, arma::fill::zeros);  // Steady-state solution
    lPhi_ = arma::vec(P_, arma::fill::zeros);  // Residual
    c_    = arma::vec(P_, arma::fill::zeros);  // Correction

    // === Step 8: Compute spectral factor for tuning (e.g., SOR) ===
    spectralFactor_ = std::cos(M_PI / (M_ + 1));
}

double SecondOrderSimulator::analyticalSolution(const arma::vec& z, double x) const {
    // === Input validation ===
    if (z.n_elem != 8) {
        throw std::invalid_argument("[SecondOrderSimulator] analyticalSolution: expected z to have size 8.");
    }

    // Check for division by zero in z(0) and z(2)
    if (std::abs(z(0)) < 1e-14) {
        throw std::runtime_error("[SecondOrderSimulator] analyticalSolution: z(0) is too close to zero (division by zero).");
    }
    if (std::abs(z(2)) < 1e-14) {
        throw std::runtime_error("[SecondOrderSimulator] analyticalSolution: z(2) is too close to zero (division by zero).");
    }

    // === Check discriminant ===
    double discriminant = z(1) * z(1) - 4.0 * z(0) * z(2);
    if (discriminant < 0.0) {
        throw std::runtime_error("[SecondOrderSimulator] analyticalSolution: discriminant is negative (complex roots).");
    }

    double sqrt_discriminant = std::sqrt(discriminant);
    double exp_pos = std::exp(0.5 * ((-z(1) + sqrt_discriminant) / z(0)));
    double exp_neg = std::exp(0.5 * ((-z(1) - sqrt_discriminant) / z(0)));
    double denom   = exp_pos - exp_neg;

    // === Compute coefficients k1 and k2 ===
    double k1_num = (z(6) - z(3) / z(2) + z(1) * z(4) / std::pow(z(2), 2)
                     + 2 * z(0) * z(5) / std::pow(z(2), 2)
                     - 2 * std::pow(z(1), 2) * z(5) / std::pow(z(2), 3)) * exp_pos
                    - (z(7) - z(5) / z(2) - z(4) / z(2)
                       + 2 * z(1) * z(5) / std::pow(z(2), 2)
                       - z(3) / z(2)
                       + z(1) * z(4) / std::pow(z(2), 2)
                       + 2 * z(0) * z(5) / std::pow(z(2), 2)
                       - 2 * std::pow(z(1), 2) * z(5) / std::pow(z(2), 3));

    double k1 = k1_num / denom;

    double k2_num = (z(7) - z(5) / z(2) - z(4) / z(2)
                     + 2 * z(1) * z(5) / std::pow(z(2), 2)
                     - z(3) / z(2)
                     + z(1) * z(4) / std::pow(z(2), 2)
                     + 2 * z(0) * z(5) / std::pow(z(2), 2)
                     - 2 * std::pow(z(1), 2) * z(5) / std::pow(z(2), 3))
                    - (z(6) - z(3) / z(2)
                       + z(1) * z(4) / std::pow(z(2), 2)
                       + 2 * z(0) * z(5) / std::pow(z(2), 2)
                       - 2 * std::pow(z(1), 2) * z(5) / std::pow(z(2), 3)) * exp_neg;

    double k2 = k2_num / denom;

    // === Final result ===
    double result =
        k1 * std::exp(0.5 * ((-z(1) - sqrt_discriminant) / z(0)) * x) +
        k2 * std::exp(0.5 * ((-z(1) + sqrt_discriminant) / z(0)) * x) +
        z(5) * std::pow(x, 2) / z(2) +
        (z(4) / z(2) - 2 * z(1) * z(5) / std::pow(z(2), 2)) * x +
        z(3) / z(2) -
        z(1) * z(4) / std::pow(z(2), 2) -
        2 * z(0) * z(5) / std::pow(z(2), 2) +
        2 * std::pow(z(1), 2) * z(5) / std::pow(z(2), 3);

    return result;
}

void SecondOrderSimulator::evaluateObjective(const arma::mat& u, const arma::vec& /*z*/, double& f) const {
    arma::vec diff = u.elem(S_) - uRef_;
    f = arma::dot(diff, diff);  // equivalent to sum of squares
}

void SecondOrderSimulator::solvePrimal(const arma::vec& z, double tol,
                                       arma::mat& u, SolverStatus& status) {

    // === [1] Set boundary conditions ===
    phi_(0)      = z(6);      // Left BC
    phi_(P_ - 1) = z(7);      // Right BC

    if (std::abs(z(6) - z(7)) < 1e-12) {
        phi_.subvec(1, P_ - 2).fill(z(6));  // flat interior
    } else {
        phi_.subvec(1, P_ - 2) = arma::linspace(z(6), z(7), P_).subvec(1, P_ - 2);
    }

    // === [2] Precompute finite difference coefficients ===
    const double a = z(0) / dxSquare_;
    const double b = z(1) / (2.0 * dx_);
    const double c = z(2);

    const double aBar = a - b;
    const double bBar = c - 2.0 * a;
    const double cBar = a + b;

    // === [2b] Compute relaxation factor ===
    const double rho_J = std::abs((aBar + cBar) / std::abs(bBar)) * spectralFactor_;
    double r           = 2.0 / (1.0 + std::sqrt(1.0 - rho_J * rho_J));
    const double invB  = r / bBar;

    // === [2c] RHS coefficients ===
    const double alpha = z(3);
    const double beta  = z(4);
    const double gamma = z(5);

    int iter            = 0;
    int stagnationCount = 0;
    double residualNorm = 0.0;
    double bestResidual = std::numeric_limits<double>::infinity();

    const auto t0 = std::chrono::steady_clock::now();
    while (true) {
        // === [2d] Compute px_j = α + β·x + γ·x² for interior points ===
        arma::vec pxj = alpha + beta * x_.subvec(1, M_) + gamma * xS_.subvec(1, M_);

        // === [2e] Residual at interior points ===
        arma::vec lPhiVec = aBar * phi_.subvec(0, M_ - 1)
                          + bBar * phi_.subvec(1, M_)
                          + cBar * phi_.subvec(2, M_ + 1)
                          - pxj;
        lPhi_.subvec(1, M_) = lPhiVec;

        // === [2f] Forward correction sweep ===
        for (int j = 1; j <= M_; ++j)
            c_(j) = (-lPhi_(j) - aBar * c_(j - 1)) * invB;

        // === [3] Compute residual norm ===
        residualNorm = arma::norm(lPhi_, 2);

        // === [3a] Divergence check ===
        if (!std::isfinite(residualNorm) || residualNorm > 1e20) {
            u.set_size(P_);
            u.fill(std::numeric_limits<double>::quiet_NaN());
            status.setStopReason(SolverStatus::StopReason::DivergedResidual);
            status.setNumIterations(iter);
            status.setFinalResidualNorm(residualNorm);
            status.setValidSolution(false);
            status.setIsConverged(false);
            status.setSolveTime(std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count());
            return;
        }

        // === [3b] Track improvement and stagnation ===
        if (residualNorm < IMPROV_THRESHOLD * bestResidual) {
            bestResidual = residualNorm;
            stagnationCount = 0;
        }

        // === [3c] Stopping criteria ===
        if (residualNorm < tol) {
            status.setStopReason(SolverStatus::StopReason::Converged);
            status.setValidSolution(true);
            status.setIsConverged(true);
            break;
        }
        if (stagnationCount >= MAX_STAGNATION) {
            status.setStopReason(SolverStatus::StopReason::Stagnation);
            status.setValidSolution(true);
            status.setIsConverged(false);
            break;
        }
        if (iter >= MAX_SOLVER_ITERATIONS) {
            status.setStopReason(SolverStatus::StopReason::MaxIterations);
            status.setValidSolution(true);
            status.setIsConverged(false);
            break;
        }

        // === [4] Apply correction and continue ===
        phi_ += c_;
        ++iter;
    }

    // === [5] Finalize output ===
    status.setSolveTime(std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count());

    status.setNumIterations(iter);
    status.setFinalResidualNorm(residualNorm);
    
    u = phi_;
}

void SecondOrderSimulator::solveAdjointDirect(const arma::vec& z,
                                              const arma::vec& u,
                                              arma::vec& dFdz) {
    // === [1] Finite difference coefficients ===
    const double a = z(0) * invDxSquare_;
    const double b = z(1) * inv2Dx_;
    const double c = z(2);

    const double aBar = a - b;
    const double bBar = c - 2.0 * a;
    const double cBar = a + b;

    // === [2] Build dFdy vector at sampled points ===
    arma::vec dFdy = arma::zeros(P_);
    dFdy.elem(S_) = 2.0 * (u.elem(S_) - uRef_);

    // === [3] Solve adjoint system (interior only) ===
    arma::vec psiBar;
    LinearAlgebra::scalarThomas(cBar, bBar, aBar, dFdy.subvec(1, M_), psiBar);

    // === [4] Build full adjoint vector ===
    arma::vec psi(P_, arma::fill::zeros);
    psi(0)        = dFdy(0) - aBar * psiBar(0);
    psi.subvec(1, M_) = psiBar;
    psi(P_ - 1)   = dFdy(P_ - 1) - cBar * psiBar(M_ - 1);

    // === [5] Compute Jacobian-transpose vector product ===
    arma::mat dRdzT(8, P_, arma::fill::zeros);
    for (int j = 1; j <= M_; ++j) {
        const double ujm = u(j - 1);
        const double uj  = u(j);
        const double ujp = u(j + 1);
        const double xj  = x_(j);
        const double xj2 = xS_(j);

        dRdzT(0, j) = (ujp - 2.0 * uj + ujm) * invDxSquare_;
        dRdzT(1, j) = (ujp - ujm) * inv2Dx_;
        dRdzT(2, j) = uj;
        dRdzT(3, j) = -1.0;
        dRdzT(4, j) = -xj;
        dRdzT(5, j) = -xj2;
    }

    dRdzT(6, 0)      = -1.0;
    dRdzT(7, P_ - 1) = -1.0;

    // === [6] Final gradient ===
    dFdz = -dRdzT * psi;
}

void SecondOrderSimulator::solveAdjointIterative(const arma::vec& z,
                                                 const arma::vec& u,
                                                 double tauPsi,
                                                 arma::vec& dFdz,
                                                 double& adjRes)
{
    // === [1] Compute scaled coefficients ===
    const double a = z(0) * invDxSquare_;
    const double b = z(1) * inv2Dx_;
    const double c = z(2);

    const double aBar = a - b;
    const double bBar = c - 2.0 * a;
    const double cBar = a + b;

    // === [2] Build dFdy vector at sampled points ===
    arma::vec dFdy = arma::zeros(P_);
    dFdy.elem(S_) = 2.0 * (u.elem(S_) - uRef_);

    // === [3] Solve adjoint system (interior part) ===
    arma::vec psi(P_, arma::fill::zeros);
    tridiagonalSolver(cBar, bBar, aBar, dFdy.subvec(1, M_), tauPsi, psi, adjRes);

    // === [4] Fill boundary components of adjoint vector ===
    psi(0)      = dFdy(0) - aBar * psi(1);
    psi(P_ - 1) = dFdy(P_ - 1) - cBar * psi(P_ - 2);

    // === [5] Compute Jacobian-transpose-vector product ===
    arma::mat dRdzT(8, P_, arma::fill::zeros);
    for (arma::uword j = 1; j <= M_; ++j) {
        const double uj_minus = u(j - 1);
        const double uj       = u(j);
        const double uj_plus  = u(j + 1);
        const double xj       = x_(j);
        const double xj2      = xS_(j);

        dRdzT(0, j) = (uj_plus - 2.0 * uj + uj_minus) * invDxSquare_;
        dRdzT(1, j) = (uj_plus - uj_minus) * inv2Dx_;
        dRdzT(2, j) = uj;
        dRdzT(3, j) = -1.0;
        dRdzT(4, j) = -xj;
        dRdzT(5, j) = -xj2;
    }

    dRdzT(6, 0)       = -1.0;
    dRdzT(7, P_ - 1)  = -1.0;

    // === [6] Compute gradient ===
    dFdz = -dRdzT * psi;
}

void SecondOrderSimulator::tridiagonalSolver(double aBar, double bBar, double cBar,
                                             const arma::vec& dBar, double tol,
                                             arma::vec& sol, double& rb)
{
    const double rho_J = std::abs(aBar + cBar) / std::abs(bBar) * spectralFactor_;
    const double r = 2.0 / (1.0 + std::sqrt(1.0 - rho_J * rho_J));
    const double invB = r / bBar;

    // === Extract pointers and define views ===
    double* yPtr   = y_.memptr();
    double* cPtr   = cTri_.memptr();
    double* lYPtr  = lY_.memptr();

    arma::vec y0(yPtr,     M_, false, true);          // y[j - 1]
    arma::vec y1(yPtr + 1, M_, false, true);          // y[j]
    arma::vec y2(yPtr + 2, M_, false, true);          // y[j + 1]
    arma::subview_col<double> lYView = lY_.subvec(1, M_);

    double residualNorm = 0.0;

    for (int iter = 0; iter < MAX_SOLVER_ITERATIONS; ++iter) {
        // Compute residual
        lYView = aBar * y0 + bBar * y1 + cBar * y2 - dBar;
        residualNorm = arma::norm(lYView, 2);

        if (residualNorm < tol) {
            break;  // Do not apply correction
        }

        // Recurrence-based correction
        for (int j = 1; j <= M_; ++j) {
            cPtr[j] = (-lYPtr[j] - aBar * cPtr[j - 1]) * invB;
        }

        // Apply correction: y += c
        cblas_daxpy(static_cast<int>(y_.n_elem), 1.0, cPtr, 1, yPtr, 1);
    }

    rb = residualNorm;
    sol = y_;
}


void SecondOrderSimulator::solveAdjoint(const arma::mat& /*u*/,
                                        double /*tauPsi*/,
                                        arma::vec& /*lambda*/,
                                        double& /*residualNorm*/) {
    throw std::logic_error("solveAdjoint not implemented");
}

void SecondOrderSimulator::evaluateGradient(const arma::vec& /*z*/,
                                            double /*tauR*/,
                                            double /*tauPsi*/,
                                            arma::mat& /*u*/,
                                            arma::vec& /*grad*/,
                                            double& /*fitness*/,
                                            SolverStatus& /*status*/) {
    throw std::logic_error("evaluateGradient not implemented");
}

const arma::vec& SecondOrderSimulator::getZRef() const {
    return zRef_;
}

void SecondOrderSimulator::setZRef(const arma::vec& zRef) {
    if (zRef.n_elem != 8) {
        throw std::invalid_argument("[SecondOrderSimulator] zRef must have size 8.");
    }
    zRef_ = zRef;
}

const arma::vec& SecondOrderSimulator::getGrid() const {
    return x_;
}


arma::mat SecondOrderSimulator::createZeroState() const {
    return arma::vec(P_, arma::fill::zeros);
}

int SecondOrderSimulator::getGridSize() const {
    return M_;
}

int SecondOrderSimulator::getDesignDim() const {
    return 8;
}