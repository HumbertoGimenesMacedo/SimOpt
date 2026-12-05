#include "LaplaceSimulator.hpp"
#include "Utils.hpp"
#include <random>
#include <cassert>

LaplaceSimulator::LaplaceSimulator(double L, int M, int p, AdjointMethod method) {
    setDomainLength(L);
    setNumInteriorPoints(M);
    setPolynomialDegree(p);

    initialize();

    setAdjointMethod(method);

    nInterior_     = M_ * P_;
    startInterior_ = P_;
    endInterior_   = (M_ + 1) * P_;
    startBottom_   = endInterior_;
    endBottom_     = P_ * P_;
}

void LaplaceSimulator::initialize() {
    // === [1] Core problem parameters and mesh spacing ===
    P_ = M_ + 2;                                    // Total number of points (including boundaries)
    h_ = L_ / static_cast<double>(M_ + 1);          // Mesh spacing
    hSquared_ = h_ * h_;                            // Square of mesh spacing
    invHSquared_ = 1.0 / hSquared_;                 // Inverse of h²
    offDiag_ = -invHSquared_;                       // Off-diagonal for Laplacian stencil
    x_ = arma::regspace(0, M_ + 1) * h_;            // Physical grid coords [0, L]
    points_ = arma::regspace<arma::vec>(0.0, h_, L_); // 1D points for ADI


    // === [2] ADI method setup ===
    N_ = 10;                                        // Number of beta values
    betaL_ = 1.0;                                   // Min beta
    betaH_ = 4.0 * invHSquared_;                    // Max beta scales with 1/h²
    betaSequence_.set_size(N_);
    for (int i = 0; i < N_; ++i) {
        betaSequence_(i) = betaH_ * std::pow(betaL_/betaH_, double(i)/(N_-1));
    }

    // === [3] Mesh indexing spans ===
    interior_   = arma::span(1, M_);                        
    interiorp1_ = arma::span(interior_.a + 1, interior_.b + 1);
    interiorm1_ = arma::span(interior_.a - 1, interior_.b - 1);

    // === [4] ADI solver matrices and storage ===
    bandMatrix_ .zeros(M_, M_);
    f_          .zeros(P_, P_);
    phi_        .zeros(P_, P_);
    lPhi_       .zeros(P_, P_);
    c_          .zeros(P_, P_);

    // === [5] State and boundary condition storage ===
    Z_        .zeros(P_, P_);
    selected_ .zeros(P_, P_);
    generateCloud();  // fill Z_ and selected_

    // === [6] Laplacian matrix Tᵗ (dense and sparse) ===
    Tt_         .zeros(P_, P_);
    Tt_sparse_  = arma::sp_mat(P_, P_);
    // Dirichlet at corners
    Tt_(0,0) = 1.0;            Tt_sparse_.at(0,0) = 1.0;
    Tt_(P_-1,P_-1) = 1.0;      Tt_sparse_.at(P_-1,P_-1) = 1.0;
    // Interior stencil
    for (int i = 1; i <= M_; ++i) {
        Tt_(i-1, i) =  1.0;    Tt_sparse_.at(i-1, i) =  1.0;
        Tt_(i,   i) = -4.0;    Tt_sparse_.at(i,   i) = -4.0;
        Tt_(i+1, i) =  1.0;    Tt_sparse_.at(i+1, i) =  1.0;
    }

    // === [7] Identity matrix B (dense and sparse) ===
    B_         .zeros(P_, P_);
    B_sparse_  = arma::sp_mat(P_, P_);
    for (int i = 1; i <= M_; ++i) {
        B_(i, i)          = 1.0;
        B_sparse_.at(i, i) = 1.0;
    }

    // === [8] Relaxation factor omega ===
    omega_ = 2.08188 - 2.52909 / std::pow(double(M_), 0.59664);

    // === [9] Sensitivity matrix dR/dz for adjoint ===
    dRdz_.zeros(P_ * P_, p_ + 1);
    int j = M_ + 1;  // boundary row index
    for (int k = 0; k <= M_ + 1; ++k) {
        int idx = j * P_ + k;
        for (int deg = 0; deg <= p_; ++deg) {
            dRdz_(idx, deg) = -std::pow(k * h_, deg);
        }
    }
}

void LaplaceSimulator::generateCloud() {

    // === [1] Determine sample size and storage ===
    // S = number of bins along one axis (M_ interior intervals plus the last)
    const int S = M_ + 1;
    // V = number of corner samples per bin (we’ll pick 4 unique corners)
    const int V = 4;
    // 'points' will temporarily hold the concatenated sample coordinates
    arma::mat points(2, V * S);

    // === [2] Build the bin edges along each axis ===
    // 'bins' has two rows: lower and upper x-coordinate of each bin
    arma::mat bins(2, S);
    for (int i = 0; i <= M_; ++i) {
        bins(0, i) = x_(i);       // left edge of bin i
        bins(1, i) = x_(i + 1);   // right edge of bin i
    }
    

    // === [3] Randomly permute bin indices for Latin-Hypercube sampling ===
    arma::uvec idx = arma::linspace<arma::uvec>(0, M_, S);
    arma::uvec xIndices = arma::shuffle(idx);  // which x-bin to sample in each step
    arma::uvec yIndices = arma::shuffle(idx);  // which y-bin to sample

    // 'allPoints' will hold the four corner samples for each of the S bins
    arma::mat allPoints(2 * V, S);

    // === [4] For each bin, pick four distinct corners at random ===
    for (int i = 0; i <= M_; ++i) {
        arma::uword xi = xIndices(i);
        arma::uword yi = yIndices(i);

        // Retrieve the x and y bounds of the chosen bins
        double x0 = bins(0, xi), x1 = bins(1, xi);
        double y0 = bins(0, yi), y1 = bins(1, yi);

        // Define the four corner coordinates
        std::vector<std::pair<double,double>> vertices = {
            { x0, y0 }, { x1, y0 },
            { x0, y1 }, { x1, y1 }
        };
        // Indices 0–3 to pick corners without replacement
        std::vector<int> choices = {0,1,2,3};

        // Sample V=4 corners, each time removing the chosen one
        for (int j = 0; j < V; ++j) {
            int r = std::rand() % choices.size();
            int sel = choices[r];
            // Store the selected corner into allPoints
            allPoints(2*j,   i) = vertices[sel].first;
            allPoints(2*j+1, i) = vertices[sel].second;
            choices.erase(choices.begin() + r);
        }
    }

    // === [5] Reorganize samples into 'points' for analytic evaluation ===
    // Each block of S columns in 'points' corresponds to one corner across all bins
    for (int j = 0; j < V; ++j) {
        arma::uword start = S * j;
        arma::uword end   = S * (j + 1) - 1;
        points.cols(start, end)
              = allPoints.rows(2*j, 2*j+1);
    }

    // === [6] Evaluate the known analytic solution at each sample ===
    arma::vec values = analyticalSolution(points);
 
    // === [7] Map each sample back to its nearest grid index ===
    for (int k = 0; k < V * S; ++k) {
        double xs = points(0, k);
        double ys = points(1, k);
        // Convert physical coordinate → grid index (0..S)
        arma::uword col = static_cast<arma::uword>(std::round(xs * S));
        arma::uword row = static_cast<arma::uword>(std::round(ys * S));

        // Store the analytic value and mark as selected
        Z_(row, col)        = values(k);
        selected_(row, col) = 1.0;
    }

    // === [8] Always include the two corner boundary points ===
    // Top-left corner (row=0, col=S)
    Z_(0, S)            = 0.0;
    selected_(0, S)     = 1.0;
    // Top-right corner (row=S, col=S)
    Z_(S, S)            = 0.0;
    selected_(S, S)     = 1.0;

    // // --- Save the selected mask as physical coordinates ---
    // {
    //     std::ofstream fout("cloud_points.csv");
    //     fout << "x,y,row,col\n";

    //     // S already defined as M_ + 1
    //     for (arma::uword r = 0; r <= static_cast<arma::uword>(S); ++r) {
    //         for (arma::uword c = 0; c <= static_cast<arma::uword>(S); ++c) {
    //             if (selected_(r, c) != 0.0) {
    //                 double x = static_cast<double>(c) / static_cast<double>(S); // col -> x
    //                 double y = static_cast<double>(r) / static_cast<double>(S); // row -> y
    //                 fout << x << "," << y << "," << r << "," << c << "\n";
    //             }
    //         }
    //     }
    // }
}

// void LaplaceSimulator::generateCloud() {
//     // === [0] Local RNG only for this function (same M_ => same cloud) ===
//     // Knuth's constant helps spread seeds; xor with M_ to vary per grid size
//     std::mt19937 rng(0x9E3779B9u ^ static_cast<unsigned>(M_));

//     // === [1] Determine sample size and storage ===
//     const int S = M_ + 1;   // number of bins along each axis
//     const int V = 4;        // corners per bin
//     arma::mat points(2, V * S);

//     // === [2] Build the bin edges along each axis ===
//     arma::mat bins(2, S);
//     for (int i = 0; i <= M_; ++i) {
//         bins(0, i) = x_(i);       // left/lower edge
//         bins(1, i) = x_(i + 1);   // right/upper edge
//     }

//     // === [3] Randomly permute bin indices for Latin-Hypercube sampling ===
//     arma::uvec idx = arma::linspace<arma::uvec>(0, M_, S);
//     std::vector<arma::uword> xIndices(idx.begin(), idx.end());
//     std::vector<arma::uword> yIndices(idx.begin(), idx.end());
//     std::shuffle(xIndices.begin(), xIndices.end(), rng);
//     std::shuffle(yIndices.begin(), yIndices.end(), rng);

//     // 'allPoints' will hold the four corner samples for each of the S bins
//     arma::mat allPoints(2 * V, S);

//     // === [4] For each bin, pick four distinct corners at random ===
//     for (int i = 0; i <= M_; ++i) {
//         arma::uword xi = xIndices[i];
//         arma::uword yi = yIndices[i];

//         // Retrieve the x and y bounds of the chosen bins
//         double x0 = bins(0, xi), x1 = bins(1, xi);
//         double y0 = bins(0, yi), y1 = bins(1, yi);

//         // Four corner coordinates
//         std::vector<std::pair<double,double>> vertices = {
//             { x0, y0 }, { x1, y0 },
//             { x0, y1 }, { x1, y1 }
//         };
//         // Indices 0–3 to pick corners without replacement
//         std::vector<int> choices = {0,1,2,3};

//         for (int j = 0; j < V; ++j) {
//             // Construct a distribution with current bounds (simplest/clear)
//             std::uniform_int_distribution<int> dist(0, static_cast<int>(choices.size()) - 1);
//             int r = dist(rng);
//             int sel = choices[r];

//             allPoints(2*j,   i) = vertices[sel].first;
//             allPoints(2*j+1, i) = vertices[sel].second;

//             choices.erase(choices.begin() + r);
//         }
//     }

//     // === [5] Reorganize samples into 'points' for analytic evaluation ===
//     for (int j = 0; j < V; ++j) {
//         arma::uword start = S * j;
//         arma::uword end   = S * (j + 1) - 1;
//         points.cols(start, end) = allPoints.rows(2*j, 2*j+1);
//     }

//     // === [6] Evaluate the known analytic solution at each sample ===
//     arma::vec values = analyticalSolution(points);

//     // === [7] Map each sample back to its nearest grid index ===
//     auto clamp_index = [&](arma::uword v) -> arma::uword {
//         return (v > static_cast<arma::uword>(S)) ? static_cast<arma::uword>(S) : v;
//     };

//     for (int k = 0; k < V * S; ++k) {
//         double xs = points(0, k);
//         double ys = points(1, k);

//         // Convert physical coordinate → grid index (0..S), with clamp
//         arma::uword col = clamp_index(static_cast<arma::uword>(std::llround(xs * S)));
//         arma::uword row = clamp_index(static_cast<arma::uword>(std::llround(ys * S)));

//         Z_(row, col)        = values(k);
//         selected_(row, col) = 1.0;
//     }

//     // === [8] Always include the two corner boundary points ===
//     Z_(0, S)        = 0.0;
//     selected_(0, S) = 1.0;
//     Z_(S, S)        = 0.0;
//     selected_(S, S) = 1.0;

//     // // --- Save the selected mask as physical coordinates ---
//     // {
//     //     std::ofstream fout("cloud_points.csv");
//     //     fout << "x,y,row,col\n";

//     //     // S already defined as M_ + 1
//     //     for (arma::uword r = 0; r <= static_cast<arma::uword>(S); ++r) {
//     //         for (arma::uword c = 0; c <= static_cast<arma::uword>(S); ++c) {
//     //             if (selected_(r, c) != 0.0) {
//     //                 double x = static_cast<double>(c) / static_cast<double>(S); // col -> x
//     //                 double y = static_cast<double>(r) / static_cast<double>(S); // row -> y
//     //                 fout << x << "," << y << "," << r << "," << c << "\n";
//     //             }
//     //         }
//     //     }
//     // }
// }


arma::vec LaplaceSimulator::analyticalSolution(const arma::mat& samples) const {
    const double pi       = arma::datum::pi;
    const double tol      = 1e-14;
    const double minTol   = 1e-16;
    const int    maxN     = 10000;

    arma::vec sampleValues(samples.n_cols, arma::fill::zeros);

    for (arma::uword i = 0; i < samples.n_cols; ++i) {
        double x = samples(0, i);
        double y = samples(1, i);
        double value = 0.0;

        for (int n = 1; n <= maxN; n += 2) {
            // compute sinh(n*pi) in a stable way
            double sinh_npi = 0.5 * (std::exp(n * pi) - std::exp(-n * pi));
            double coeff    = 8.0 / (std::pow(n, 3) * std::pow(pi, 3) * sinh_npi);
            double term     = coeff 
                              * std::sinh(n * pi * x) 
                              * std::sin(n * pi * y);

            if (!std::isfinite(term)) {
                // term blew up; stop summation
                break;
            }

            value += term;

            // after a few terms, check convergence
            if (n > 200 && std::abs(term) < std::max(tol * std::abs(value), minTol)) {
                break;
            }
        }

        sampleValues(i) = value;
    }

    return sampleValues;
}

void LaplaceSimulator::solvePrimal(const arma::vec& z,
                                   double tol,
                                   arma::mat& u,
                                   SolverStatus& status) {
    // Reset status for his run
    status.clear();

    // === [0] Input validation ===
   
   /* if (!z.is_finite() || tol <= 0.0 || !std::isfinite(tol) || static_cast<int>(z.n_elem) != p_ + 1) {
        u.reset();
        status.setStopReason(SolverStatus::StopReason::InvalidInput);
        status.setValidSolution(false);
        status.setIsConverged(false);
        return;
    }*/

     // === [0] Debug assertions for input sanity ===
    assert(z.is_finite() &&
           "solvePrimal: z contains NaN or Inf");
    // LaplaceSimulator.cpp, ~line 242
    assert( (tol > 0.0 && std::isfinite(tol)) && "solvePrimal: tol must be > 0 and finite" );

    //assert(tol < 0.0 || !std::isfinite(tol) &&
      //     "solvePrimal: tol must be > 0 and finite");
    assert(static_cast<int>(z.n_elem) == p_ + 1 &&
           "solvePrimal: z.size() must equal p_+1");

    // === [1] Trivial boundary condition ===
//#ifdef HISTORY
 //   std::vector<double> resHist;
  //  resHist.reserve(LaplaceSimulator::MAX_SOLVER_ITERATIONS + 1);
//#endif
    if (arma::norm(z, 2) < 1e-14) {
        u.zeros(P_, P_);
        status.setStopReason(SolverStatus::StopReason::Converged);
        status.setValidSolution(true);
        status.setIsConverged(true);
        status.setNumIterations(0);
        status.setFinalResidualNorm(0.0);
        status.setSolveTime(0.0);
        return;
    }

    // === [2] Apply Dirichlet BC via Horner's rule ===
    phi_.col(P_ - 1).zeros();
    for (int k = static_cast<int>(z.n_elem) - 1; k >= 0; --k) {
        phi_.col(P_ - 1) = phi_.col(P_ - 1) % x_ + z(k);
    }


    // === [3] ADI Iteration ===
    int n = 0;
    int stagnationCount = 0;
    double residualNorm = 0.0;
    double bestResidual = std::numeric_limits<double>::infinity();
    arma::vec solution(M_);

    // === [Timing start] ===
    auto t0 = std::chrono::steady_clock::now();

    while (true) {
        // Compute residual-laplacian over interior
        lPhi_(interior_, interior_) = (
            phi_.submat(interiorp1_, interior_) +
            phi_.submat(interiorm1_, interior_) +
            phi_.submat(interior_, interiorp1_) +
            phi_.submat(interior_, interiorm1_) -
            4.0 * phi_.submat(interior_, interior_)
        ) * invHSquared_;

        residualNorm = arma::norm(lPhi_, "fro");
//#ifdef HISTORY
 //       resHist.push_back(residualNorm);
//#endif

        // === [3a] Divergence check ===
        if (!std::isfinite(residualNorm) || residualNorm > 1e20) {
            u.set_size(P_, P_);
            u.fill(std::numeric_limits<double>::quiet_NaN());
            status.setStopReason(SolverStatus::StopReason::DivergedResidual);
            status.setNumIterations(n);
            status.setFinalResidualNorm(residualNorm);
            status.setValidSolution(false);
            status.setIsConverged(false);
            status.setSolveTime(
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t0
                ).count()
            );
            return;
        }

        // === [3b] Track best residual and stagnation ===
        if (residualNorm < LaplaceSimulator::IMPROV_THRESHOLD * bestResidual) {
            bestResidual = residualNorm;
            stagnationCount = 0;
        } else {
            ++stagnationCount;
        }

        // === [3c] Convergence criteria ===
        if (residualNorm < tol) {
            status.setStopReason(SolverStatus::StopReason::Converged);
            status.setValidSolution(true);
            status.setIsConverged(true);
            break;
        }
        if (stagnationCount >= LaplaceSimulator::MAX_STAGNATION) {
            status.setStopReason(SolverStatus::StopReason::Stagnation);
            status.setValidSolution(true);
            status.setIsConverged(false);
            break;
        }
        if (n >= LaplaceSimulator::MAX_SOLVER_ITERATIONS) {
            status.setStopReason(SolverStatus::StopReason::MaxIterations);
            status.setValidSolution(true);
            status.setIsConverged(false);
            break;
        }

        // === [3d] ADI sweeps via Thomas solver ===
        int idx = n % N_;
        double beta = betaSequence_(idx);
        double diag = 2.0 * invHSquared_ + beta;

        try {
            // Column sweep
            for (int k = 1; k <= M_; ++k) {
                LinearAlgebra::scalarThomas(offDiag_, diag, offDiag_, beta * lPhi_(interior_, k), solution);
                f_(interior_, k) = solution;
            }
            // Row sweep
            for (int j = 1; j <= M_; ++j) {
                LinearAlgebra::scalarThomas(offDiag_, diag, offDiag_, f_(j, interior_).t(), solution);
                c_(j, interior_) = solution.t();
            }
        } catch (const std::exception& e) {
            u.reset();
            status.setStopReason(SolverStatus::StopReason::SystemError);
            status.setNumIterations(n);
            status.setFinalResidualNorm(residualNorm);
            status.setValidSolution(false);
            status.setIsConverged(false);
            status.setSolveTime(
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t0
                ).count()
            );
            return;
        }

        // Update solution
        phi_ += c_;
        ++n;
    }

    // === [4] Finalize ===
//#ifdef HISTORY
 //   resHist.shrink_to_fit();
  //  status.setResidualHistory(resHist);
//#endif
    u = phi_;
    double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0
    ).count();

    status.setNumIterations(n + 1);
    status.setFinalResidualNorm(residualNorm);
    status.setSolveTime(elapsed);
}

void LaplaceSimulator::evaluateObjective(const arma::mat& u, [[maybe_unused]] const arma::vec& z, double& f) const {
    // Compute elementwise error only at selected points
    arma::mat diff = (u % selected_) - Z_;

    // Frobenius norm squared = sum of squares
    f = arma::accu(arma::square(diff));
}


void LaplaceSimulator::solveAdjointDirect(const arma::mat& u, arma::vec& dFdz)
{
    // === Compute dF/dy (objective sensitivity) ===
    arma::vec dFdy = 2.0 * arma::vectorise((u % selected_) - Z_, 0);

    // === Solve interior system: psi = [ J^T ]^{-1} * dFdy (interior only) ===
    arma::vec psi;  // will be filled by blockThomasSolver
    LinearAlgebra::blockThomas(Tt_, B_, dFdy.subvec(startInterior_, endInterior_ - 1), psi);

    // === Top boundary block (first P rows) ===
    psi.subvec(0, startInterior_ - 1) =
        dFdy.subvec(0, startInterior_ - 1) - B_ * psi.subvec(startInterior_, startInterior_ + P_ - 1);

    // === Bottom boundary block (last P rows) ===
    psi.subvec(startBottom_, endBottom_ - 1) =
        dFdy.subvec(startBottom_, endBottom_ - 1) -
        B_ * psi.subvec(endInterior_ - P_, endInterior_ - 1);

    // === Final gradient computation: dFdz = -λᵗ ∂R/∂z ===
    dFdz = -dRdz_.t() * psi;
}

void LaplaceSimulator::solveAdjointIterative(const arma::mat& u, double tauPsi,
                                             arma::vec& dFdz, double& adjRes)
{
    // === Step 1: Compute dF/dy ===
    arma::vec dFdy = 2.0 * arma::vectorise((u % selected_) - Z_, 0);

    // === Step 2: Solve A psi_interior = dFdy_interior using custom GMRES ===
    arma::vec psiInterior;
    LinearAlgebra::gmres(
        dFdy.subvec(startInterior_, endInterior_ - 1),
        tauPsi, gmresRestart, gmresMaxIter,
        psiInterior, adjRes, Tt_sparse_, B_sparse_);
      
    // === Step 3: Assemble full adjoint vector psi ===
    arma::vec psi(P_ * P_, arma::fill::zeros);
    psi.subvec(startInterior_, endInterior_ - 1) = psiInterior;

    // === Step 4: Fill top boundary (block 0) ===
    psi.subvec(0, P_ - 1) =
        dFdy.subvec(0, P_ - 1) - B_sparse_ * psi.subvec(P_, 2 * P_ - 1);

    // === Step 5: Fill bottom boundary (block M+1) ===
    psi.subvec(startBottom_, endBottom_ - 1) =
        dFdy.subvec(startBottom_, endBottom_ - 1) - B_sparse_ * psi.subvec(nInterior_, endInterior_ - 1);

    // === Step 6: Final projection ===
    dFdz = -dRdz_.t() * psi; 
}

void LaplaceSimulator::solveAdjoint(const arma::vec& z,
                                    const arma::mat& u,
                                    double tauPsi,
                                    arma::vec& dFdz,
                                    double& adjRes)
{
    adjointSolverFunc_(z, u, tauPsi, dFdz, adjRes);
}


void LaplaceSimulator::evaluateGradient(const arma::vec& z,
                                        double tauR,
                                        double tauPsi,
                                        arma::mat& u,
                                        arma::vec& dFdz,
                                        double& adjRes,
                                        SolverStatus& status)
{
    // Step 1: Solve primal PDE system at current z
    solvePrimal(z, tauR, u, status);

    // Step 2: Solve adjoint system using converged primal solution
    solveAdjoint(z, u, tauPsi, dFdz, adjRes);
}

void LaplaceSimulator::setAdjointMethod(AdjointMethod method) {
    if (method == AdjointMethod::DIRECT) {
        adjointSolverFunc_ = [this](const arma::vec& /*z*/,
                                    const arma::mat& u,
                                    double /*tauPsi*/,
                                    arma::vec& dFdz,
                                    double& residual) {
            this->solveAdjointDirect(u, dFdz);
            residual = -1.0;  // Sentinel value: not used in direct method
        };
    } else {
        adjointSolverFunc_ = [this](const arma::vec& /*z*/,
                                    const arma::mat& u,
                                    double tauPsi,
                                    arma::vec& dFdz,
                                    double& residual) {
            this->solveAdjointIterative(u, tauPsi, dFdz, residual);
        };
    }
}

void LaplaceSimulator::setDomainLength(double L) {
    if (L <= 0.0 || !std::isfinite(L)) {
        throw std::invalid_argument("Domain length L must be positive and finite.");
    }
    this->L_ = L;
}

void LaplaceSimulator::setNumInteriorPoints(int M) {
    if (M < 1) {
        throw std::invalid_argument("Number of interior points M must be at least 1.");
    }
    M_ = M;
}

void LaplaceSimulator::setPolynomialDegree(int p) {
    if (p < 0) {
        throw std::invalid_argument("Polynomial degree p must be non-negative.");
    }
    p_ = p;
}

int LaplaceSimulator::getDesignDim() const {
    return p_ + 1;
}

int LaplaceSimulator::getGridSize() const {
    return M_;
}

arma::mat LaplaceSimulator::createZeroState() const {
    const int M = getGridSize();
    return arma::mat(M + 2, M + 2, arma::fill::zeros);
}

void LaplaceSimulator::plotComparison(const arma::mat& uOpt,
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

    arma::mat X, Y;
    Utils::meshgrid(x_, X, Y);

    arma::vec xFlat = arma::vectorise(X);
    arma::vec yFlat = arma::vectorise(Y);
    arma::vec uFlat = arma::vectorise(uOpt);

    arma::uvec selIdx = arma::find(arma::vectorise(selected_) == 1);
    arma::vec xRef = xFlat.elem(selIdx);
    arma::vec yRef = yFlat.elem(selIdx);
    arma::vec uRef = arma::vec(arma::vectorise(Z_)).elem(selIdx);

    std::string formatStr = Utils::plotFormatToString(format);

    std::string command = "python3 scripts/plot_laplace_comparison.py";
    command += " --x \"" + Utils::vecToStringScientific(xFlat) + "\"";
    command += " --y \"" + Utils::vecToStringScientific(yFlat) + "\"";
    command += " --uOpt \"" + Utils::vecToStringScientific(uFlat) + "\"";
    command += " --xRef \"" + Utils::vecToStringScientific(xRef) + "\"";
    command += " --yRef \"" + Utils::vecToStringScientific(yRef) + "\"";
    command += " --uRef \"" + Utils::vecToStringScientific(uRef) + "\"";
    command += " --folder \"" + folder + "\"";
    command += " --filename \"" + filename + "\"";
    command += " --format \"" + formatStr + "\"";
    command += verbose ? " --verbose" : "";

    int code = std::system(command.c_str());
    if (code != 0 && verbose) {
        std::cerr << "❌ Plotting script failed with code: " << code << std::endl;
    }
}

