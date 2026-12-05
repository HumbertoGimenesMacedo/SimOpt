#include "SecondOrderSimulator.hpp"
#include "Utils.hpp"
#include "LinearAlgebra.hpp"

#include <stdexcept>
#include <cblas.h>


SecondOrderSimulator::SecondOrderSimulator(int M, double L, int nP,
                                           const arma::vec& zRef,
                                           AdjointMethod method)
    : M_(M), P_(M + 2), L_(L), nP_(nP), zRef_(zRef), method_(method) {
    initialize();
    setAdjointMethod(method);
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

    xScale_         = L_;
    xScaleSquare_   = xScale_ * xScale_;

    xNormalized_         = x_ / xScale_;
    xNormalizedSquared_  = arma::square(xNormalized_.subvec(0, M_ + 1));

    dxNormalized_        = 1.0 / (M_ + 1);
    dxSquareNormalized_  = dxNormalized_ * dxNormalized_;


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

    // === Step 9: Initialize vectors for the iterative tridiagonal solver ===
    y_    = arma::vec(P_, arma::fill::zeros);
    cTri_ = arma::vec(P_, arma::fill::zeros);
    lY_   = arma::vec(P_, arma::fill::zeros);
}

void SecondOrderSimulator::setAdjointMethod(AdjointMethod method) {
    method_ = method;  // Optionally track the current method

    if (method == AdjointMethod::DIRECT) {
        adjointSolverFunc_ = [this](const arma::vec& z, const arma::vec& u,
                                    double /*tauPsi*/, arma::vec& dFdz, double& adjRes) {
            this->solveAdjointDirect(z, u, dFdz);
            adjRes = -1.0;  // Sentinel indicating adjoint residual is not applicable
        };
    } else {
        adjointSolverFunc_ = [this](const arma::vec& z, const arma::vec& u,
                                    double tauPsi, arma::vec& dFdz, double& adjRes) {
            this->solveAdjointIterative(z, u, tauPsi, dFdz, adjRes);
        };
    }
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

/*void SecondOrderSimulator::evaluateObjective(const arma::mat& u, const arma::vec& z, double& f) const {
    arma::vec diff = u.elem(S_) - uRef_;
    f = arma::dot(diff, diff);  // equivalent to sum of squares
}*/

void SecondOrderSimulator::evaluateObjective(const arma::vec& u, const arma::vec& z, double& f) const {
    arma::vec diff = u.elem(S_) - uRef_;
    f = arma::dot(diff, diff);  // Sum of squares difference term

    // Add regularization on z(0)
    f += lambda_ * std::pow(z(0) - 1.0, 2);
/*
      // === Conditioning penalty ===
    const double a = z(0) * invDxSquare_;
    const double b = z(1) * inv2Dx_;
    const double c = z(2);

    const double aBar = a - b;
    const double bBar = c - 2.0 * a;
    const double cBar = a + b;

    double dominanceGap = std::abs(aBar) + std::abs(cBar) - std::abs(bBar);
    if (dominanceGap > 0.0) {
        // Penalize when bBar is not dominant
        const double penaltyWeight = 100.0; // Tune this factor
        f += penaltyWeight * std::pow(dominanceGap, 2);
    }*/
}
/*
void SecondOrderSimulator::solvePrimal(const arma::vec& z, double tol,
                                       arma::vec& u, SolverStatus& status)
{
    const int M = M_;  // Assuming M_ is the number of interior points
    u.set_size(M + 2);
    //u.zeros();

    // Compute stencil coefficients
    const double a = z(0) / dxSquare_;
    const double b = z(1) / (2.0 * dx_);
    const double c = z(2);

    const double aBar = a - b;
    const double bBar = c - 2.0 * a;
    const double cBar = a + b;

    // Build RHS vector b
    arma::vec bVec(M);
    for (int i = 0; i < M; ++i) {
        double xi = x_(i + 1);  // x1 to xM
        bVec(i) = z(3) + z(4) * xi + z(5) * xi * xi;
    }

    // Solve interior system with GMRES
    arma::vec u_interior;
    double finalResidual = 0.0;
    const int maxRestart = 10000;

    LinearAlgebra::gmres1D(bVec, tol,0, maxRestart,
                           u_interior, finalResidual, aBar, bBar, cBar);

    // Set boundary conditions
    u(0) = z(6);
    u.tail(1) = z(7);
    u.subvec(1, M) = u_interior;

    // Fill solver status
    status.setStopReason(SolverStatus::StopReason::Converged);
    status.setValidSolution(true);
    status.setIsConverged(true);
    status.setFinalResidualNorm(finalResidual);

    //std::cout << "[SecondOrderSimulator] Primal solve complete. Final residual: " << finalResidual << std::endl;
}*/


void SecondOrderSimulator::solvePrimal(const arma::vec& z, double tol,
                                       arma::vec& u, SolverStatus& status) {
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
    double bBar = c - 2.0 * a;
    const double cBar = a + b;

    // === [2b] Compute relaxation factor ===
    const double rho_J = std::abs((aBar + cBar) / std::abs(bBar)) * spectralFactor_;
    double r = 2.0 / (1.0 + std::sqrt(1.0 - rho_J * rho_J));
    double invB  = r / bBar;

    // === [2c] RHS coefficients ===
    const double alpha = z(3);
    const double beta  = z(4);
    const double gamma = z(5);

    int iter            = 0;
    int stagnationCount = 0;
    int reductionCount = 0;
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
        }  else {
            ++stagnationCount;
        }

        // === [3c] Stopping criteria ===
        if (residualNorm < tol) {
            status.setStopReason(SolverStatus::StopReason::Converged);
            status.setValidSolution(true);
            status.setIsConverged(true);
            break;
        }

        if (stagnationCount >= MAX_STAGNATION) {
            if (++reductionCount >= MAX_REDUCTIONS) {
              //  std::cerr << "[Warning] Solver stagnated and reached max r reductions.\n";
                status.setStopReason(SolverStatus::StopReason::Stagnation);
                status.setValidSolution(true);
                status.setIsConverged(false);
                break;
            }
            r = std::max(1.0, r * 0.98);  // reduce r slightly but keep r >= 1
            invB = r / bBar;              // update invB accordingly
            stagnationCount = 0;          // reset stagnation count after reduction
            bestResidual = std::numeric_limits<double>::infinity();  // reset tracking
         //   std::cerr << "[Info] Stagnation detected. Reducing r to " << r << "\n";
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

/*
void SecondOrderSimulator::solvePrimal(const arma::vec& z, double tol,
                                       arma::vec& u, SolverStatus& status) {

    // === [0] Normalize the decision variables ===
    double uScale_ = (std::abs(z(3)) + std::abs(z(4)) + std::abs(z(5))) /
                 (std::abs(z(0)) + std::abs(z(1)) + std::abs(z(2)));
    double invUScale = 1.0 / uScale_;

    // Normalize the decision variables
    arma::vec zHat(8);
    zHat(0) = z(0) / xScaleSquare_;                 // like xRefSquare
    zHat(1) = z(1) / xScale_;                       // like xRef
    zHat(2) = z(2);
    zHat(3) = z(3) * invUScale;                     // invUScale = 1.0 / uScale_
    zHat(4) = xScale_ * invUScale * z(4);
    zHat(5) = xScaleSquare_ * invUScale * z(5);
    zHat(6) = invUScale * z(6);
    zHat(7) = invUScale * z(7);

    // === [1] Set boundary conditions ===
   phi_(0)      = zHat(6);      // Normalized left BC
    phi_(P_ - 1) = zHat(7);      // Normalized right BC

    if (std::abs(zHat(6) - zHat(7)) < 1e-12) {
        phi_.subvec(1, P_ - 2).fill(zHat(6));  // flat interior
    } else {
        phi_.subvec(1, P_ - 2) = arma::linspace(zHat(6), zHat(7), P_).subvec(1, P_ - 2);
    }

    arma::uvec nonzeroIdx = arma::find(zHat != 0);
const double logSum = arma::accu(arma::log(arma::abs(zHat.elem(nonzeroIdx))));
const double zRefNorm = std::exp(logSum / nonzeroIdx.n_elem);
zHat /= zRefNorm;

    // === [2] Precompute finite difference coefficients ===
    const double a = zHat(0) / dxSquareNormalized_;
    const double b = zHat(1) / (2.0 * dxNormalized_);
    const double aBar = a - b;
    double bBar       = zHat(2) - 2.0 * a;
    const double cBar = a + b;

    // Ensure diagonal dominance
   // if (std::abs(bBar) < (std::abs(aBar) + std::abs(cBar))) {
    //    bBar = (std::abs(aBar) + std::abs(cBar)) * 1.05;
     //   std::cerr << "[Correction] Adjusted bBar to enforce diagonal dominance: " << bBar << "\n";
   // }

    // === [2b] Compute relaxation factor ===
    const double rho_J = std::min(std::abs((aBar + cBar) / std::abs(bBar)) * spectralFactor_, 0.99);
   double r;
    if (rho_J < 1.0) {
        r = 2.0 / (1.0 + std::sqrt(1.0 - rho_J * rho_J));
    } else {
        const double alpha = 0.6;
        const double beta  = 1.0;
        r = 1.0 + alpha / (rho_J + beta);

        std::cerr << "[Info] rho_J = " << rho_J 
                << " >= 1.0, using empirical r = " << r << '\n';
    }
  //   double r = 2.08188 - 2.52909 / std::pow(static_cast<double>(M_), 0.59664);
//r = std::clamp(r, 1.0, 1.99);  // prevent overshooting near 2
    
    double invB  = r / bBar;

    // === [2c] RHS coefficients ===
    const double alpha = zHat(3);
    const double beta  = zHat(4);
    const double gamma = zHat(5);


    int iter            = 0;
    int stagnationCount = 0;
    int reductionCount = 0;
    double residualNorm = 0.0;
    double bestResidual = std::numeric_limits<double>::infinity();

    const auto t0 = std::chrono::steady_clock::now();
    while (true) {
        // === [2d] Compute px_j = α + β·x + γ·x² for interior points ===
       // arma::vec pxj = alpha + beta * x_.subvec(1, M_) + gamma * xS_.subvec(1, M_);
        arma::vec pxj = alpha + beta * xNormalized_.subvec(1, M_)
                      + gamma * xNormalizedSquared_.subvec(1, M_);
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
        //std::cout << "Iteration " << iter << ", residualNorm = " << residualNorm << "\n";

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
        }  else {
            ++stagnationCount;
        }

        // === [3c] Stopping criteria ===
        if (residualNorm < tol) {
            status.setStopReason(SolverStatus::StopReason::Converged);
            status.setValidSolution(true);
            status.setIsConverged(true);
            break;
        }

        if (stagnationCount >= MAX_STAGNATION) {
            if (++reductionCount >= MAX_REDUCTIONS) {
                std::cerr << "[Warning] Solver stagnated and reached max r reductions.\n";
                status.setStopReason(SolverStatus::StopReason::Stagnation);
                status.setValidSolution(true);
                status.setIsConverged(false);
                break;
            }
            r = std::max(1.0, r * 0.98);  // reduce r slightly but keep r >= 1
            invB = r / bBar;              // update invB accordingly
            stagnationCount = 0;          // reset stagnation count after reduction
            bestResidual = std::numeric_limits<double>::infinity();  // reset tracking
            std::cerr << "[Info] Stagnation detected. Reducing r to " << r << "\n";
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
    
   // u = phi_;
   u = phi_ * uScale_;

}*/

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
    //dFdz(0) += 2.0 * lambda_ * (z(0) - 1.0);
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
    //arma::vec psi(P_, arma::fill::zeros);
    arma::vec psi;
    tridiagonalSolver(cBar, bBar, aBar, dFdy.subvec(1, M_), tauPsi, psi, adjRes);

    // === [4] Fill boundary components of adjoint vector ===
    psi(0)      = dFdy(0) - aBar * psi(1);
    psi(P_ - 1) = dFdy(P_ - 1) - cBar * psi(P_ - 2);

    // === [5] Compute Jacobian-transpose-vector product ===
    arma::mat dRdzT(8, P_, arma::fill::zeros);
    for (int j = 1; j <= M_; ++j) {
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
    dFdz(0) += 2.0 * lambda_ * (z(0) - 1.0);
/*
    const double dominanceGap = std::abs(aBar) + std::abs(cBar) - std::abs(bBar);

    if (dominanceGap > 0.0) {
        const double penaltyWeight = 100.0;
        const double gradPenalty = 2.0 * penaltyWeight * dominanceGap;

        double sign_aBar = (aBar >= 0) ? 1.0 : -1.0;
        double sign_cBar = (cBar >= 0) ? 1.0 : -1.0;
        double sign_bBar = (bBar >= 0) ? 1.0 : -1.0;

        // Derivatives of aBar, bBar, cBar w.r.t z0, z1, z2
        const double daBar_dz0 = invDxSquare_;
        const double daBar_dz1 = -inv2Dx_;
        const double daBar_dz2 = 0.0;

        const double dbBar_dz0 = -2.0 * invDxSquare_;
        const double dbBar_dz1 = 0.0;
        const double dbBar_dz2 = 1.0;

        const double dcBar_dz0 = invDxSquare_;
        const double dcBar_dz1 = inv2Dx_;
        const double dcBar_dz2 = 0.0;

        dFdz(0) += gradPenalty * (
            sign_aBar * daBar_dz0
        + sign_cBar * dcBar_dz0
        - sign_bBar * dbBar_dz0
        );

        dFdz(1) += gradPenalty * (
            sign_aBar * daBar_dz1
        + sign_cBar * dcBar_dz1
        - sign_bBar * dbBar_dz1
        );

        dFdz(2) += gradPenalty * (
            sign_aBar * daBar_dz2
        + sign_cBar * dcBar_dz2
        - sign_bBar * dbBar_dz2
        );
    }*/
}

/*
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

    //std::cout << "aBar = " << aBar << ", bBar = " << bBar << ", cBar = " << cBar << "\n";


    // === [2] Build dFdy vector at sampled points ===
    arma::vec dFdy = arma::zeros(P_);
    dFdy.elem(S_) = 2.0 * (u.elem(S_) - uRef_);

    // === [3] Solve adjoint system interior using GMRES1D ===
    arma::vec psi_interior;
    double finalResidual = 0.0;
    const int dummy_m = 0;
    const int maxRestart = 10000;

    LinearAlgebra::gmres1D(dFdy.subvec(1, M_), tauPsi, dummy_m, maxRestart,
                           psi_interior, finalResidual, cBar, bBar, aBar);

    adjRes = finalResidual;

    // === [4] Assemble full adjoint vector including boundaries ===
    arma::vec psi(P_, arma::fill::zeros);
    psi.subvec(1, M_) = psi_interior;

    psi(0)      = dFdy(0) - aBar * psi(1);
    psi(P_ - 1) = dFdy(P_ - 1) - cBar * psi(P_ - 2);

    // === [5] Compute Jacobian-transpose-vector product ===
    arma::mat dRdzT(8, P_, arma::fill::zeros);
    for (int j = 1; j <= M_; ++j) {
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

    dRdzT(6, 0)      = -1.0;
    dRdzT(7, P_ - 1) = -1.0;

    // === [6] Compute gradient ===
    dFdz = -dRdzT * psi;
    dFdz(0) += 2.0 * lambda_ * (z(0) - 1.0);

    const double dominanceGap = std::abs(aBar) + std::abs(cBar) - std::abs(bBar);

    if (dominanceGap > 0.0) {
        const double penaltyWeight = 100.0;
        const double gradPenalty = 2.0 * penaltyWeight * dominanceGap;

        double sign_aBar = (aBar >= 0) ? 1.0 : -1.0;
        double sign_cBar = (cBar >= 0) ? 1.0 : -1.0;
        double sign_bBar = (bBar >= 0) ? 1.0 : -1.0;

        // Derivatives of aBar, bBar, cBar w.r.t z0, z1, z2
        const double daBar_dz0 = invDxSquare_;
        const double daBar_dz1 = -inv2Dx_;
        const double daBar_dz2 = 0.0;

        const double dbBar_dz0 = -2.0 * invDxSquare_;
        const double dbBar_dz1 = 0.0;
        const double dbBar_dz2 = 1.0;

        const double dcBar_dz0 = invDxSquare_;
        const double dcBar_dz1 = inv2Dx_;
        const double dcBar_dz2 = 0.0;

        dFdz(0) += gradPenalty * (
            sign_aBar * daBar_dz0
        + sign_cBar * dcBar_dz0
        - sign_bBar * dbBar_dz0
        );

        dFdz(1) += gradPenalty * (
            sign_aBar * daBar_dz1
        + sign_cBar * dcBar_dz1
        - sign_bBar * dbBar_dz1
        );

        dFdz(2) += gradPenalty * (
            sign_aBar * daBar_dz2
        + sign_cBar * dcBar_dz2
        - sign_bBar * dbBar_dz2
        );
    }
}*/

/*void SecondOrderSimulator::tridiagonalSolver(double aBar, double bBar, double cBar,
                                             const arma::vec& dBar, double tol,
                                             arma::vec& sol, double& rb)
{
    // === [1] Compute relaxation parameters for SOR ===
    const double rho_J = std::abs(aBar + cBar) / std::abs(bBar) * spectralFactor_;
    //const double r     = 2.0 / (1.0 + std::sqrt(1.0 - rho_J * rho_J));
     double r;
   if (rho_J >= 1.0) {
    r = 1.6; // e.g., 1.5 or configurable
    //std::cerr << "[Warning] rho_J = " << rho_J << " >= 1.0, setting r = " << r << '\n';
} else {
    r = 2.0 / (1.0 + std::sqrt(1.0 - rho_J * rho_J));
}
   double r = 2.08188 - 2.52909 / std::pow(static_cast<double>(M_), 0.59664);
r = std::clamp(r, 1.0, 1.99);  // prevent overshooting near 2
    const double invB  = r / bBar;

    // === [2] Extract raw pointers for efficiency ===
    double* yPtr  = y_.memptr();
    double* cPtr  = cTri_.memptr();
    double* lYPtr = lY_.memptr();

    // === [3] Define sliding window views for residual computation ===
    arma::vec y0(yPtr,     M_, false, true);  // y_{j-1}
    arma::vec y1(yPtr + 1, M_, false, true);  // y_j
    arma::vec y2(yPtr + 2, M_, false, true);  // y_{j+1}

    arma::subview_col<double> lYView = lY_.subvec(1, M_);  // residual on internal nodes

    double residualNorm = 0.0;

    // === [4] Iterative SOR loop ===
    for (int iter = 0; iter < MAX_SOLVER_ITERATIONS; ++iter) {
        // --- [4a] Compute residual: lY = A*y - dBar ---
        lYView = aBar * y0 + bBar * y1 + cBar * y2 - dBar;
        residualNorm = arma::norm(lYView, 2);
        std::cout << residualNorm << std::endl;
        // --- [4b] Convergence check ---
        if (residualNorm < tol) {
            break;  // Stop without applying further corrections
        }

        // --- [4c] Forward recurrence for correction ---
        for (int j = 1; j <= M_; ++j) {
            cPtr[j] = (-lYPtr[j] - aBar * cPtr[j - 1]) * invB;
        }

        // --- [4d] Apply correction: y += c ---
        cblas_daxpy(static_cast<int>(y_.n_elem), 1.0, cPtr, 1, yPtr, 1);
    }

    // === [5] Output final residual norm and solution ===
    rb  = residualNorm;
    sol = y_;
}*/

void SecondOrderSimulator::tridiagonalSolver(double aBar, double bBar, double cBar,
                                             const arma::vec& dBar, double tol,
                                             arma::vec& sol, double& rb)
{
    const double rho_J = std::abs(aBar + cBar) / std::abs(bBar) * spectralFactor_;
    double r = 2.0 / (1.0 + std::sqrt(1.0 - rho_J * rho_J));
    double invB = r / bBar;

    double* yPtr  = y_.memptr();
    double* cPtr  = cTri_.memptr();
    double* lYPtr = lY_.memptr();

    arma::vec y0(yPtr,     M_, false, true);
    arma::vec y1(yPtr + 1, M_, false, true);
    arma::vec y2(yPtr + 2, M_, false, true);

    arma::subview_col<double> lYView = lY_.subvec(1, M_);

    double residualNorm = 0.0;
    double bestResidual = std::numeric_limits<double>::infinity();
    int stagnationCount = 0;
    int reductionCount = 0;

    for (int iter = 0; iter < MAX_SOLVER_ITERATIONS; ++iter) {
        lYView = aBar * y0 + bBar * y1 + cBar * y2 - dBar;
        residualNorm = arma::norm(lYView, 2);

        if (residualNorm < tol) {
            break;
        }

        if (residualNorm < bestResidual * IMPROV_THRESHOLD) {
            bestResidual = residualNorm;
            stagnationCount = 0;
        } else {
            stagnationCount++;
        }

        if (stagnationCount >= MAX_STAGNATION) {
            if (++reductionCount >= MAX_REDUCTIONS) {
                rb = residualNorm;
                sol = y_;
                return;
            }
            r = std::max(1.0, r * 0.98);
            invB = r / bBar;
            stagnationCount = 0;
            bestResidual = std::numeric_limits<double>::infinity();
        }

        for (int j = 1; j <= M_; ++j) {
            cPtr[j] = (-lYPtr[j] - aBar * cPtr[j - 1]) * invB;
        }
        cblas_daxpy(static_cast<int>(y_.n_elem), 1.0, cPtr, 1, yPtr, 1);
    }

    rb  = residualNorm;
    sol = y_;
}

void SecondOrderSimulator::solveAdjoint(const arma::vec& z,
                                        const arma::vec& u,
                                        double tauPsi,
                                        arma::vec& dFdz,
                                        double& adjRes)
{
    adjointSolverFunc_(z, u, tauPsi, dFdz, adjRes);
}

void SecondOrderSimulator::evaluateGradient(const arma::vec& z,
                                        double tauR,
                                        double tauPsi,
                                        arma::vec& u,
                                        arma::vec& dFdz,
                                        double& adjRes,
                                        SolverStatus& status)
{
    // Step 1: Solve primal PDE system at current z
    solvePrimal(z, tauR, u, status);

    // Step 2: Solve adjoint system using converged primal solution
    solveAdjoint(z, u, tauPsi, dFdz, adjRes);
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

const arma::vec& SecondOrderSimulator::getXRef() const {
    return xRef_;
}

const arma::vec& SecondOrderSimulator::getURef() const {
    return uRef_;
}

arma::vec SecondOrderSimulator::createZeroState() const {
    return arma::vec(P_, arma::fill::zeros);
}

int SecondOrderSimulator::getGridSize() const {
    return M_;
}

int SecondOrderSimulator::getDesignDim() const {
    return 8;
}
    
void SecondOrderSimulator::plotComparison(const arma::vec& uOpt,
                                          const std::string& folder,
                                          const std::string& filename,
                                          Utils::PlotFormat format,
                                          bool verbose) const {
    if (format == Utils::PlotFormat::None) {
        if (verbose) {
            std::cerr << "⚠️  Skipping plot: PlotFormat::None specified." << std::endl;
        }
        return;
    }

    arma::vec grid  = getGrid();
    arma::vec xRef  = getXRef();
    arma::vec uRef  = getURef();

    std::string formatStr = Utils::plotFormatToString(format);

    std::string command = "python3 scripts/plot_second_order_comparison.py";
    command += " --grid \"" + Utils::vecToStringScientific(grid) + "\"";
    command += " --xRef \"" + Utils::vecToStringScientific(xRef) + "\"";
    command += " --uRef \"" + Utils::vecToStringScientific(uRef) + "\"";
    command += " --uOpt \"" + Utils::vecToStringScientific(uOpt) + "\"";
    command += " --folder \"" + folder + "\"";
    command += " --filename \"" + filename + "\"";
    command += " --format \"" + formatStr + "\"";
    command += verbose ? " --verbose" : "";

    int code = std::system(command.c_str());
    if (code != 0 && verbose) {
        std::cerr << "❌ Plotting script failed with code: " << code << std::endl;
    }
}
