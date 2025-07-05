#include "LinearAlgebra.hpp"

#include <cassert>
#include <stdexcept>
#include <cmath>
#include <omp.h>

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

void LinearAlgebra::computeResidual(const arma::mat& T,
                                    const arma::mat& B,
                                    const arma::vec& d,
                                    const arma::vec& u,
                                    arma::vec& r)
{
    const int n = T.n_rows;
    const int M = d.n_rows / n;

    r.set_size(M * n);

    for (int blk = 0; blk < M; ++blk) {
        int g = blk + 1;

        arma::vec ug = u.subvec(g * n,     g * n + n - 1);
        arma::vec ul = u.subvec((g - 1) * n, (g - 1) * n + n - 1);
        arma::vec ur = u.subvec((g + 1) * n, (g + 1) * n + n - 1);

        arma::vec Au = T * ug + B * ul + B * ur;

        r.subvec(blk * n, blk * n + n - 1) =
            d.subvec(blk * n, blk * n + n - 1) - Au;
    }
}

void LinearAlgebra::blockThomas(const arma::mat& T,
                                 const arma::mat& B,
                                 const arma::vec& d,
                                 arma::vec& u)
{
    const int n        = T.n_rows;         // Block size (p)
    const int M        = d.n_rows / n;     // Number of interior blocks
    const int fullSize = (M + 2) * n;      // Total size with boundary padding

    // === [1] Initialize the output vector with zeros ===
    u.set_size(fullSize);
    u.zeros();  // Zero Dirichlet boundary conditions

    // === [2] Allocate temporary block-wise storage ===
    std::vector<arma::mat> Tn(M, arma::mat(n, n));  // Modified diagonal blocks
    std::vector<arma::mat> L(M, arma::mat(n, n));   // Multipliers
    std::vector<arma::vec> dn(M, arma::vec(n));     // Modified RHS
    std::vector<arma::vec> ublk(M, arma::vec(n));   // Solution blocks

    // === [3] Forward elimination ===
    Tn[0] = T;
    dn[0] = d.subvec(0, n - 1);

    for (int i = 1; i < M; ++i) {
        dn[i] = d.subvec(i * n, (i + 1) * n - 1);

        // Solve Tn[i-1] * L[i] = B → L[i] = Tn[i-1]^{-1} * B
        L[i] = arma::solve(Tn[i - 1], B);

        // Update diagonal block: Tn[i] = T - L[i] * B
        Tn[i] = T - L[i] * B;

        // Update RHS: dn[i] = dn[i] - L[i] * dn[i-1]
        dn[i] -= L[i] * dn[i - 1];
    }

    // === [4] Backward substitution ===
    arma::vec next = arma::zeros<arma::vec>(n);  // u_{i+1}, zero at boundary

    for (int i = M - 1; i >= 0; --i) {
        arma::vec rhs = dn[i] - B * next;
        ublk[i] = arma::solve(Tn[i], rhs);
        next = ublk[i];
    }

    // === [5] Copy block solution into the full solution vector ===
    for (int i = 0; i < M; ++i) {
        const int offset = (i + 1) * n;
        u.subvec(offset, offset + n - 1) = ublk[i];
    }
}

void LinearAlgebra::blockThomas(const arma::mat& T,
                                 const arma::mat& B,
                                 const arma::vec& d,
                                 arma::vec& u,
                                 bool refine,
                                 int maxIter,
                                 double tol)
{
    // 1. Initial block Thomas solve (no refinement)
    blockThomas(T, B, d, u);

    // 2. Return early if refinement not requested
    if (!refine)
        return;

    // 3. Refinement loop
    for (int iter = 0; iter < maxIter; ++iter) {
        // 3.1 Compute residual: r = d - A * u
        arma::vec r;
        LinearAlgebra::computeResidual(T, B, d, u, r);

        // 3.2 Check convergence
        if (arma::norm(r) < tol)
            break;

        // 3.3 Solve correction system: A * δ = r
        arma::vec delta;
        blockThomas(T, B, r, delta);

        // 3.4 Update interior solution
        const int n = T.n_rows;
        const int M = d.n_rows / n;
        for (int blk = 0; blk < M; ++blk) {
            int off = (blk + 1) * n;
            u.subvec(off, off + n - 1) += delta.subvec(off, off + n - 1);
        }
    }
}

void LinearAlgebra::blockSparseProduct(int M, int P,
                                       const arma::sp_mat& Tt,
                                       const arma::sp_mat& B,
                                       const arma::vec& x,
                                       arma::vec& y,
                                       bool zeroY)
{
    const std::size_t totalSize = static_cast<std::size_t>(M) * P;

    if (zeroY) {
        y.zeros(totalSize);
    }

    const double* x_ptr = x.memptr();
    double* y_ptr = y.memptr();

    arma::vec x_block(P);
    arma::vec result_block(P);

    for (int i = 0; i < M; ++i) {
        std::size_t idx = static_cast<std::size_t>(i) * P;
        std::memcpy(x_block.memptr(), x_ptr + idx, P * sizeof(double));

        result_block = Tt * x_block;

        if (i > 0) {
            std::memcpy(x_block.memptr(), x_ptr + idx - P, P * sizeof(double));
            result_block += B * x_block;
        }

        if (i < M - 1) {
            std::memcpy(x_block.memptr(), x_ptr + idx + P, P * sizeof(double));
            result_block += B * x_block;
        }

        std::memcpy(y_ptr + idx, result_block.memptr(), P * sizeof(double));
    }
}

void LinearAlgebra::sorPreconditioner(int M, int P,
                                     const arma::sp_mat& B,
                                     const arma::vec& v,
                                     arma::vec& z)
{
    const std::size_t totalSize = static_cast<std::size_t>(M) * P;
    z.zeros(totalSize);

    // === Precompute omega * B to save multiplications ===
    double omega = std::clamp(2.08188 - 2.52909 / std::pow(double(M), 0.59664), 1.0, 2.0);
    arma::sp_mat Bomega = omega * B;  // Safe: scales and stores as sparse


    // Temporary vectors reused each iteration
    arma::vec rhs(P, arma::fill::zeros);
    arma::vec rhs_internal(P - 2, arma::fill::zeros);
    arma::vec z_internal(P - 2, arma::fill::zeros);
    arma::vec z_block(P, arma::fill::zeros);

    const double* v_ptr = v.memptr();
    double* z_ptr = z.memptr();

    for (std::size_t start = 0; start < totalSize; start += P) {
       // std::size_t end = start + P - 1;
        int blockIdx = static_cast<int>(start / P);

        // Load rhs = omega * v[start:end]
        for (int k = 0; k < P; ++k)
            rhs(k) = v_ptr[start + k];

        if (blockIdx > 0) {
            std::size_t prev = start - P;
            arma::vec z_prev(z_ptr + prev, P, false, true);  // external memory
            rhs -= Bomega * z_prev;
        }

        // Solve internal system
        rhs_internal = rhs.subvec(1, P - 2);
        LinearAlgebra::scalarThomas(1.0, -4.0, 1.0, rhs_internal, z_internal);

        // Fill full block with boundary corrections
        z_block.subvec(1, P - 2) = z_internal;
        z_block(0)     = rhs(0)     - z_block(1);
        z_block(P - 1) = rhs(P - 1) - z_block(P - 2);

        // Copy result to z[start:end]
        std::memcpy(z_ptr + start, z_block.memptr(), P * sizeof(double));
    }
}

void LinearAlgebra::arnoldi(const arma::vec& z, int m,
                       arma::mat& Q, arma::mat& H, int& k_arnold,
                       const std::function<void(const arma::vec&, arma::vec&)>& applyA,
                       const std::function<void(const arma::vec&, arma::vec&)>& applyPrecond)
{
    // If breakdown: return Q (n × (k+1)) and H ((k+1) × k)
// Else: return full Q (n × (m+1)) and H ((m+1) × m)
    const double tol = 1e-12;
    int n = z.n_elem;

    Q.zeros(n, m + 1);
    H.zeros(m + 1, m);

    arma::vec q = z / arma::norm(z);
    Q.col(0) = q;

    
    arma::vec Aq(q.n_elem, arma::fill::zeros);
    arma::vec w(q.n_elem, arma::fill::zeros);

    for (int k = 0; k < m; ++k) {
        //arma::vec Aq(q.n_elem, arma::fill::zeros);
        Aq.zeros();
        applyA(q, Aq);  // A * q

        w.zeros();
        applyPrecond(Aq, w); // M^{-1} * A * q

        for (int j = 0; j <= k; ++j) {
            H(j, k) = arma::dot(Q.col(j), w);
            w -= H(j, k) * Q.col(j);
        }
/*
        // Reorthogonalization step (optional but recommended)
        for (int j = 0; j <= k; ++j) {
            double correction = arma::dot(Q.col(j), w);
            H(j, k) += correction;
            w -= correction * Q.col(j);
        }*/

        H(k + 1, k) = arma::norm(w);

        if (H(k + 1, k) > tol) {
            q = w / H(k + 1, k);
            Q.col(k + 1) = q;
        } else {
            k_arnold = k;
            Q = Q.cols(0, k);
            //H = H.submat(0, 0, k, k);
            H = H.submat(0, 0, k, k - 1);
            return;
        }
    }

    k_arnold = m;
    //Q = Q.cols(0, m);
    // H remains (m+1)-by-m for full Krylov projection
}


/*
void LinearAlgebra::gmres(const arma::vec& b, double tol, int m, int maxRestart,
                  arma::vec& x, double& finalResidual,
                  int M, int P,
                  const arma::sp_mat& Tt,
                  const arma::sp_mat& B) {

    const int n = b.n_elem;
    x.zeros(n);

    arma::vec r = b;
    double trueResidual = arma::norm(r);
    int iter = 0;

    while (trueResidual > tol && iter < maxRestart) {
        // Preconditioned residual z = M^{-1} r
        arma::vec z;
        LinearAlgebra::sorPreconditioner(M, P, B, r, z);

        arma::mat Q, H;
        int kArnold = 0;

        // Arnoldi process with preconditioned operator
        LinearAlgebra::arnoldi(z, m, Q, H, kArnold,
            [&](const arma::vec& x_, arma::vec& y_) {
                LinearAlgebra::blockSparseProduct(M, P, Tt, B, x_, y_);
            },
            [&](const arma::vec& v_, arma::vec& z_) {
                LinearAlgebra::sorPreconditioner(M, P, B, v_, z_);
            }
        );

        // Solve least squares problem ||beta e1 - H y||
        arma::vec baux = arma::zeros(kArnold + 1);
        baux(0) = arma::norm(z);

        arma::vec y;
        arma::solve(y, H.submat(0, 0, kArnold, kArnold - 1), baux, arma::solve_opts::fast);

        x += Q.cols(0, kArnold - 1) * y;

        // Recompute true residual
        arma::vec Ax;
        LinearAlgebra::blockSparseProduct(M, P, Tt, B, x, Ax);
        r = b - Ax;
        trueResidual = arma::norm(r);
        ++iter;
    }
    std::cout << iter << std::endl;
    finalResidual = trueResidual;
}
*/

void LinearAlgebra::gmres(const arma::vec& b, double tol, int m, int maxRestart,
                          arma::vec& x, double& finalResidual,
                          int M, int P,
                          const arma::sp_mat& Tt,
                          const arma::sp_mat& B) {

    const int n = b.n_elem;
    x.zeros(n);  // Initial guess x₀ = 0

    arma::vec r = b;  // Initial residual r₀ = b - A*x₀ = b
    double trueResidual = arma::norm(r);
    int iter = 0;

    while (trueResidual > tol && iter < maxRestart) {
        // === Apply preconditioner z = M⁻¹ r ===
        arma::vec z;
        LinearAlgebra::sorPreconditioner(M, P, B, r, z);

        // === Arnoldi process ===
        arma::mat Q, H;
        int kArnold = 0;

        LinearAlgebra::arnoldi(z, m, Q, H, kArnold,
            [&](const arma::vec& x_, arma::vec& y_) {
                LinearAlgebra::blockSparseProduct(M, P, Tt, B, x_, y_);
            },
            [&](const arma::vec& v_, arma::vec& z_) {
                LinearAlgebra::sorPreconditioner(M, P, B, v_, z_);
            });

        // === Solve least-squares problem ||beta * e1 - H y|| ===
        arma::vec baux = arma::zeros(kArnold + 1);
        baux(0) = arma::norm(z);

        arma::vec y;
        arma::solve(y, H, baux);  // Use robust solve (QR or fallback)

        // === Update solution ===
        x += Q.cols(0, kArnold - 1) * y;

        // === Recompute residual ===
        arma::vec Ax;
        LinearAlgebra::blockSparseProduct(M, P, Tt, B, x, Ax);
        r = b - Ax;
        trueResidual = arma::norm(r);
        ++iter;
    }

    finalResidual = trueResidual;
}