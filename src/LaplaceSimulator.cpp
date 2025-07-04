#include "LaplaceSimulator.hpp"
#include <cassert>

LaplaceSimulator::LaplaceSimulator(double L, int M, int p) {
    setDomainLength(L);
    setNumInteriorPoints(M);
    setPolynomialDegree(p);
    initialize();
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

namespace {
// Compute r of length M*n so that r = d - A*u_int
arma::vec computeResidual(
    const arma::mat& T,
    const arma::mat& B,
    const arma::vec& d,   // length = M*n
    const arma::vec& u,   // length = (M+2)*n
    int M, 
    int n
) {
    arma::vec r(M*n);
    for(int blk = 0; blk < M; ++blk) {
        int g = blk + 1;  // offset in u
        // u_g   = u[subvec(g*n, g*n + n-1)]
        // u_{g-1} & u_{g+1} are the neighbors
        arma::vec ug   = u.subvec(g*n,     g*n + n - 1);
        arma::vec ul   = u.subvec((g-1)*n, (g-1)*n + n - 1);
        arma::vec ur   = u.subvec((g+1)*n, (g+1)*n + n - 1);

        // A·u on this block = T*ug + B*ul + B*ur
        arma::vec Au  = T * ug;
        Au           += B * ul;
        Au           += B * ur;

        // residual r_blk = d_blk - Au
        r.subvec(blk*n, blk*n + n - 1) 
           = d.subvec(blk*n, blk*n + n - 1) - Au;
    }
    return r;
}
} 

void LaplaceSimulator::blockThomasSolver(
    const arma::mat& T,
    const arma::mat& B,
    const arma::vec& d,    // length = M*n
    arma::vec& u           // will become length = (M+2)*n
) {
    int n = T.n_rows;
    int M = d.n_rows / n;
    const double tol      = 1e-12;
    const int    maxIter  = 2;   // two refinement passes

    // 1) initial block-Thomas solve
    blockThomasOnce(T, B, d, u);

    // 2) up to maxIter refinement steps
    for (int iter = 0; iter < maxIter; ++iter) {
        // compute residual r = d - A*u_int, block-by-block
        arma::vec r = computeResidual(T, B, d, u, M, n);

        double resNorm = arma::norm(r);
        if (resNorm < tol) {
            // good enough, stop early
            break;
        }

        // solve for correction δ
        arma::vec delta;
        blockThomasOnce(T, B, r, delta);

        // update interior of u
        for (int blk = 0; blk < M; ++blk) {
            int off = (blk + 1)*n;
            u.subvec(off, off + n - 1) +=
                delta.subvec(off, off + n - 1);
        }
    }
}

void LaplaceSimulator::blockThomasOnce(
    const arma::mat& T,
    const arma::mat& B,
    const arma::vec& d,   // length = M*n
    arma::vec& u          // will become length = (M+2)*n
) {
    int n       = T.n_rows;       
    int M       = d.n_rows / n;   
    int fullSize= (M+2)*n;

    // 1) zero the full solution vector (so boundaries = 0)
    u.set_size(fullSize);
    u.zeros();

    // 2) workspace (static so we only allocate once per M)
    static std::vector<arma::mat> Tn, L;
    static std::vector<arma::vec> dn, ublk;
    if ((int)Tn.size() != M) {
        Tn.   assign(M, arma::mat(n,n));
        L.    assign(M, arma::mat(n,n));
        dn.   assign(M, arma::vec(n));
        ublk. assign(M, arma::vec(n));
    }

    // 3) forward elimination
    Tn[0]   = T;
    dn[0]   = d.subvec(0, n-1);
    for (int i = 1; i < M; ++i) {
        // extract RHS block
        dn[i] = d.subvec(i*n, (i+1)*n - 1);

        // solve Tn[i-1] * L[i] = B
        L[i]  = arma::solve(Tn[i-1], B);

        // form Schur complement
        Tn[i] = T - L[i] * B;

        // update RHS
        dn[i] -= L[i] * dn[i-1];
    }

    // 4) backward substitution
    arma::vec next = arma::zeros<arma::vec>(n);
    for (int i = M-1; i >= 0; --i) {
        arma::vec rhs = dn[i] - B * next;
        ublk[i]       = arma::solve(Tn[i], rhs);
        next          = ublk[i];
    }

    // 5) assemble interior into u
    for (int i = 0; i < M; ++i) {
        int off = (i+1)*n;
        u.subvec(off, off+n-1) = ublk[i];
    }
}

void LaplaceSimulator::adjoint(const arma::mat& u, arma::vec& dFdz) {

	//arma::vec psiAux(this->M * (this->M + 2), arma::fill::zeros);	
	arma::vec psi;//(pow(this->M + 2, 2), arma::fill::zeros);
	
	arma::mat result = 2.0 * ((u % this->selected_) - this->Z_);
	arma::vec dFdy = arma::vectorise(result, 0);
	
	blockThomasSolver(this->Tt_, this->B_, dFdy.subvec(M_ + 2, (M_ + 1) * (M_ + 2) - 1), psi);
    // psi.print("psi = ");
	// Fill top boundary (first block)
	psi.subvec(0, M_ + 1) = dFdy.subvec(0, M_ + 1) - this->B_ * psi.subvec(M_ + 2, 2 * (M_+ 2) - 1);

	// Fill bottom boundary (last block)
	psi.subvec((M_ + 1) * (M_ + 2), (M_ + 2) * (M_ + 2) - 1) =
	    dFdy.subvec((M_+ 1) * (M_ + 2), (M_ + 2) * (M_ + 2) - 1) -
	    this->B_ * psi.subvec((M_) * (M_ + 2), (M_ + 1) * (M_ + 2) - 1);
	    
    //psi.print("psi = ");
      //   dFdz = -psi.t() * this->dRdz;
	dFdz = arma::conv_to<arma::vec>::from(-psi.t() * this->dRdz_);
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
}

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
    assert(tol > 0.0 && std::isfinite(tol) &&
           "solvePrimal: tol must be > 0 and finite");
    assert(static_cast<int>(z.n_elem) == p_ + 1 &&
           "solvePrimal: z.size() must equal p_+1");

    // === [1] Trivial boundary condition ===
#ifdef HISTORY
    std::vector<double> resHist;
    resHist.reserve(LaplaceSimulator::MAX_SOLVER_ITERATIONS + 1);
#endif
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
    double initialResidual = 0.0;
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
#ifdef HISTORY
        resHist.push_back(residualNorm);
#endif
        if (n == 0) initialResidual = residualNorm;

        // === [3a] Divergence check ===
        if (!std::isfinite(residualNorm) || residualNorm > 1e20) {
            u.reset();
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
#ifdef HISTORY
    resHist.shrink_to_fit();
    status.setResidualHistory(resHist);
#endif
    u = phi_;
    double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0
    ).count();

    status.setNumIterations(n + 1);
    status.setFinalResidualNorm(residualNorm);
    status.setSolveTime(elapsed);
}

void LaplaceSimulator::evaluateObjective(const arma::mat& u, const arma::vec& z, double& f) const {
    // Compute elementwise error only at selected points
    arma::mat diff = (u % selected_) - Z_;

    // Frobenius norm squared = sum of squares
    f = arma::accu(arma::square(diff));
}

/*
void LaplaceSimulator::solveAdjoint(const arma::mat& u, double tauPsi,
                                    arma::vec& dFdz, double& adjRes) {
    const int nInterior     = M_ * P_;
    const int startInterior = P_;
    const int endInterior   = (M_ + 1) * P_;
    const int startBottom   = endInterior;
    const int endBottom     = P_ * P_;

    // === Step 1: Compute interior portion of dF/dy only ===
    arma::vec dFdyInterior = 2.0 * arma::vectorise(
        (u.submat(1, 0, M_, P_ - 1) % selected_.submat(1, 0, M_, P_ - 1) - Z_.submat(1, 0, M_, P_ - 1)),
        0
    );

    // === Step 2: Solve interior system with GMRES ===
    arma::vec psiInterior;
    LinearAlgebra::gmres(dFdyInterior, tauPsi,
                         8, 1000,
                         psiInterior, adjRes,
                         M_, P_, Tt_sparse_, B_sparse_);

    // === Step 3: Assemble full adjoint vector ===
    arma::vec psi(P_ * P_, arma::fill::zeros);
    psi.subvec(startInterior, endInterior - 1) = psiInterior;

    // === Step 4: Fill top boundary (block 0) ===
    psi.subvec(0, P_ - 1) =
        2.0 * arma::vectorise((u.row(0) % selected_.row(0) - Z_.row(0)), 1) -
        B_sparse_ * psi.subvec(P_, 2 * P_ - 1);

    // === Step 5: Fill bottom boundary (block M+1) ===
    psi.subvec(startBottom, endBottom - 1) =
        2.0 * arma::vectorise((u.row(P_ - 1) % selected_.row(P_ - 1) - Z_.row(P_ - 1)), 1) -
        B_sparse_ * psi.subvec(nInterior, endInterior - 1);

    // === Step 6: Final projection ===
    dFdz = arma::conv_to<arma::vec>::from(-psi.t() * dRdz_);
}*/

void LaplaceSimulator::solveAdjoint(const arma::mat& u, double tauPsi,
                                    arma::vec& dFdz, double& adjRes) {
    const int nInterior     = M_ * P_;
    const int startInterior = P_;
    const int endInterior   = (M_ + 1) * P_;
    const int startBottom   = endInterior;
    const int endBottom     = P_ * P_;

    // === Step 1: Compute dF/dy ===
    arma::vec dFdy = 2.0 * arma::vectorise((u % selected_) - Z_, 0);

    // === Step 2: Solve A psi_interior = dFdy_interior using custom GMRES ===
    arma::vec psiInterior;
    LinearAlgebra::gmres(
        dFdy.subvec(startInterior, endInterior - 1),
        tauPsi, 10, 1000,
        psiInterior, adjRes,
        M_, P_, Tt_sparse_, B_sparse_);
      

    // === Step 3: Assemble full adjoint vector psi ===
    arma::vec psi(P_ * P_, arma::fill::zeros);
    psi.subvec(startInterior, endInterior - 1) = psiInterior;

    // === Step 4: Fill top boundary (block 0) ===
    psi.subvec(0, P_ - 1) =
        dFdy.subvec(0, P_ - 1) - B_sparse_ * psi.subvec(P_, 2 * P_ - 1);

    // === Step 5: Fill bottom boundary (block M+1) ===
    psi.subvec(startBottom, endBottom - 1) =
        dFdy.subvec(startBottom, endBottom - 1) - B_sparse_ * psi.subvec(nInterior, endInterior - 1);

    // === Step 6: Final projection ===
    dFdz = -dRdz_.t()*psi;//arma::conv_to<arma::vec>::from(-psi.t() * dRdz_);
}

/*
void LaplaceSimulator::solveAdjoint(const arma::mat& u, double tauPsi,
                                    arma::vec& dFdz, double& adjRes) {
    const int nInterior = M_ * P_;
    const int startInterior = P_;
    const int endInterior = (M_ + 1) * P_;
    const int startBottom = endInterior;//(M_ + 1) * P_;
    const int endBottom = P_ * P_;

    // === Step 1: Compute dF/dy ===
    arma::vec dFdy = 2.0 * arma::vectorise((u % this->selected_) - this->Z_, 0);

    // === Step 2: Extract interior RHS ===
    arma::vec rhsInterior = dFdy.subvec(startInterior, endInterior - 1);

    // === Step 3: Set up PETSc RHS vector ===


    // Fill top boundary
    psi.subvec(0, P_ - 1) =
        dFdy.subvec(0, P_ - 1) - B_sparse_ * psi.subvec(P_, 2 * P_ - 1);

    // Fill bottom boundary
    psi.subvec(startBottom, endBottom - 1) =
    dFdy.subvec(startBottom, endBottom - 1) - B_sparse_ * psi.subvec(nInterior, endInterior - 1);
    //psi.subvec(startBottom, endBottom - 1) =
     //   dFdy.subvec(startBottom, endBottom - 1) - B_sparse_ * psi.subvec(M_ * P_, (M_ + 1) * P_ - 1);

    // === Step 9: Final projection ===
    dFdz = arma::conv_to<arma::vec>::from(-psi.t() * dRdz_);
}

*/
void LaplaceSimulator::evaluateGradient(const arma::vec& z, double tauPsi,
                                        arma::vec& dFdz, double& adjRes) {
    // TODO: actual implementation
}

void LaplaceSimulator::computeFiniteDifferenceGradient(const arma::vec& z,
                                                        double eps,
                                                        double tauR,
                                                        arma::vec& dFdz) {
    const std::size_t n = z.n_elem;
    dFdz.set_size(n);

    for (std::size_t i = 0; i < n; ++i) {
        arma::vec zPlus  = z;
        arma::vec zMinus = z;
        zPlus(i)  += eps;
        zMinus(i) -= eps;

        // === Solve at z + eps e_i ===
        arma::mat uPlus;
        SolverStatus statusPlus;
        solvePrimal(zPlus, tauR, uPlus, statusPlus);

        double fPlus;
        evaluateObjective(uPlus, zPlus, fPlus);

        // === Solve at z - eps e_i ===
        arma::mat uMinus;
        SolverStatus statusMinus;
        solvePrimal(zMinus, tauR, uMinus, statusMinus);

        double fMinus;
        evaluateObjective(uMinus, zMinus, fMinus);

        // === Central Difference Approximation ===
        dFdz(i) = (fPlus - fMinus) / (2.0 * eps);
    }
}


void LaplaceSimulator::setDomainLength(double L) {
    if (L <= 0.0 || !std::isfinite(L)) {
        throw std::invalid_argument("Domain length L must be positive and finite.");
    }
    L_ = L;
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