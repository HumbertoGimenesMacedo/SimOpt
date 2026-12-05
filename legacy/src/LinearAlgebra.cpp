#include "LinearAlgebra.hpp"

#include <cassert>
#include <stdexcept>
#include <cmath>
#include <deque>


void LinearAlgebra::scalarThomas(double a, double b, double c,
                                 const arma::vec& d, arma::vec& u)
{
    // Infer system size
    int n = static_cast<int>(d.n_elem);

    // Preconditions
    assert(n >= 2 && "Thomas solver: system size n must be >= 2");
    assert(d.is_finite() && "Thomas solver: RHS vector contains NaN or Inf");
    assert(std::isfinite(a) && std::isfinite(b) && std::isfinite(c) &&
        "Thomas solver: coefficients a, b, or c are not finite");
    assert(std::abs(b) > std::abs(a) + std::abs(c) &&
        "Thomas solver may be unstable: diagonal not strictly dominant (|b| <= |a| + |c|)");

    // Forward sweep
    arma::vec cPrime(n + 1, arma::fill::zeros);
    arma::vec dPrime(n + 1, arma::fill::zeros);

    for (int i = 1; i <= n; ++i) {
        double denom = b - a * cPrime[i - 1];
        if (!std::isfinite(denom) || std::abs(denom) < 1e-14)
            throw std::runtime_error("Thomas solver failed: zero or non-finite pivot");

        double invDen = 1.0 / denom;
        cPrime[i] = (i == n ? 0.0 : invDen * c);
        dPrime[i] = invDen * (d[i - 1] - a * dPrime[i - 1]);
    }

    // Backward substitution
    u.set_size(n);
    double next = 0.0;
    for (int j = n - 1; j >= 0; --j) {
        u[j] = dPrime[j + 1] - cPrime[j + 1] * next;
        next = u[j];
    }
}

void LinearAlgebra::scalarThomas(double a, double b, double c,
                                 const arma::vec& d, arma::vec& u,
                                 bool refine, int maxIter, double tol)
{
    // Initial solve
    scalarThomas(a, b, c, d, u);

    if (!refine) return;

    arma::vec r, delta;

    for (int iter = 0; iter < maxIter; ++iter) {
        computeResidualScalar(a, b, c, d, u, r);
        double resNorm = arma::norm(r);

        if (resNorm < tol)
            break;

        scalarThomas(a, b, c, r, delta);
        u += delta;  // refine
    }
}

void LinearAlgebra::computeResidualScalar(double a, double b, double c,
                                          const arma::vec& d, const arma::vec& u,
                                          arma::vec& r)
{
    int n = static_cast<int>(d.n_elem);
    r.set_size(n);

    for (int i = 0; i < n; ++i) {
        double ui    = u[i];
        double uim1  = (i > 0   ? u[i - 1] : 0.0);
        double uip1  = (i < n-1 ? u[i + 1] : 0.0);
        r[i] = d[i] - (a * uim1 + b * ui + c * uip1);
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

void LinearAlgebra::blockSparseProduct(const arma::sp_mat& Tt,
                                       const arma::sp_mat& B,
                                       const arma::vec& x,
                                       arma::vec& y,
                                       bool zeroY)
{
    // --- [1] Infer block size ---
    const int P = static_cast<int>(Tt.n_rows);

    // --- [2] Preconditions ---
    assert(Tt.n_rows == Tt.n_cols && "Tt must be square");
    assert(B.n_rows == P && B.n_cols == P && "B must match block size");
    assert(x.n_elem % P == 0 && "x length must be divisible by block size");

    const int M = static_cast<int>(x.n_elem / P);
    const std::size_t totalSize = static_cast<std::size_t>(M) * P;
    const std::size_t blockBytes = static_cast<std::size_t>(P) * sizeof(double);

    // --- [3] Allocate and zero output if needed ---
    y.set_size(totalSize);
    if (zeroY) y.zeros();

    const double* x_ptr = x.memptr();
    double* y_ptr = y.memptr();

    arma::vec xg(P), xl(P), xr(P);
    arma::vec result(P);

    // --- [4] Loop through blocks ---
    for (int i = 0; i < M; ++i) {
        std::size_t idx = static_cast<std::size_t>(i) * P;

        // Copy center block: xg = x[idx]
        std::memcpy(xg.memptr(), x_ptr + idx, blockBytes);
        result = Tt * xg;

        // Add left neighbor if i > 0
        if (i > 0) {
            std::size_t left = idx - P;
            std::memcpy(xl.memptr(), x_ptr + left, blockBytes);
            result += B * xl;
        }

        // Add right neighbor if i < M - 1
        if (i < M - 1) {
            std::size_t right = idx + P;
            std::memcpy(xr.memptr(), x_ptr + right, blockBytes);
            result += B * xr;
        }

        // Write result block to y
        std::memcpy(y_ptr + idx, result.memptr(), blockBytes);
    }
}

void LinearAlgebra::sorPreconditioner(const arma::sp_mat& B,
                                      const arma::vec& v,
                                      arma::vec& z)
{
    // --- [1] Infer sizes ---
    const int P = static_cast<int>(B.n_rows);
    assert(B.n_rows == B.n_cols && "B must be square");
    assert(P >= 3 && "Block size must be at least 3");

    assert(v.n_elem % P == 0 && "v length must be divisible by block size");
    const int M = static_cast<int>(v.n_elem / P);
    const std::size_t totalSize = static_cast<std::size_t>(M) * P;

    //z.zeros(totalSize);
    z.set_size(totalSize);  // no zero fill, slightly more efficient


    // === Precompute omega * B to save multiplications ===
    double omega = std::clamp(2.08188 - 2.52909 / std::pow(double(M), 0.59664), 1.0, 2.0);
    arma::sp_mat Bomega = omega * B;  // Safe: scales and stores as sparse


    // Temporary vectors reused each iteration
   /* arma::vec rhs(P, arma::fill::zeros);
    arma::vec rhs_internal(P - 2, arma::fill::zeros);
    arma::vec z_internal(P - 2, arma::fill::zeros);
    arma::vec z_block(P, arma::fill::zeros);*/

     arma::vec rhs(P);
    arma::vec rhs_internal(P - 2);
    arma::vec z_internal(P - 2);
    arma::vec z_block(P);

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
        Aq.zeros();
        applyA(q, Aq);  // A * q

        w.zeros();
        applyPrecond(Aq, w); // M^{-1} * A * q

        for (int j = 0; j <= k; ++j) {
            H(j, k) = arma::dot(Q.col(j), w);
            w -= H(j, k) * Q.col(j);
        }

        // Reorthogonalization step (optional but recommended)
        for (int j = 0; j <= k; ++j) {
            double correction = arma::dot(Q.col(j), w);
            H(j, k) += correction;
            w -= correction * Q.col(j);
        }

        H(k + 1, k) = arma::norm(w);

        if (H(k + 1, k) > tol) {
            q = w / H(k + 1, k);
            Q.col(k + 1) = q;
        } else {
            k_arnold = k;
            Q = Q.cols(0, k);
            H = H.submat(0, 0, k, k - 1);
            return;
        }
    }

    k_arnold = m;
}

/*
void LinearAlgebra::gmres(const arma::vec& b, double tol, int m, int maxRestart,
                          arma::vec& x, double& finalResidual,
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
        LinearAlgebra::sorPreconditioner(B, r, z);

        // === Arnoldi process ===
        arma::mat Q, H;
        int kArnold = 0;

        LinearAlgebra::arnoldi(z, m, Q, H, kArnold,
            [&](const arma::vec& x_, arma::vec& y_) {
                LinearAlgebra::blockSparseProduct(Tt, B, x_, y_);
            },
            [&](const arma::vec& v_, arma::vec& z_) {
                LinearAlgebra::sorPreconditioner(B, v_, z_);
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
        LinearAlgebra::blockSparseProduct(Tt, B, x, Ax);
        r = b - Ax;
        trueResidual = arma::norm(r);
        ++iter;
    }

    finalResidual = trueResidual;
}
*/


void LinearAlgebra::gmres(const arma::vec& b, double tol, [[maybe_unused]] int dummy_m, int maxRestart,
                          arma::vec& x, double& finalResidual,
                          const arma::sp_mat& Tt,
                          const arma::sp_mat& B) {
    const int n = b.n_elem;

    // === Infer M from the size of Tt ===
    int M = Tt.n_rows - 2;

    // === m ∈ [1, 5], depends on both M and tol, but force m = 1 if M <= 2 ===
    const int min_m = 1;
    const int max_m = 5;
/*
     if (M == 2) {
        x = 100000 * arma::randn(n);
    } else if (M == 3) {
        x = 10000 * arma::randn(n);
    } else {
        //x = 1000 * arma::randn(n);
        x.zeros(n);
    }*/
   x.zeros(n);

    int m;
    if (M <= 16) {
        m = 1;
    } else {
        // Tuned parameters for use with max_m = 5
        double tol_eff   = std::clamp(tol, 1e-12, 1.0);
        double base      = 0.2;
        double weightM   = 0.05 * M;
        double weightTol = 0.6 * std::sqrt(-std::log10(tol_eff));

        m = std::round(std::clamp(base + weightM + weightTol,
                                  static_cast<double>(min_m),
                                  static_cast<double>(max_m)));
       //x.zeros(n);
       // x = 1000*arma::randn(n);
    }

    // === Initial residual ===
    arma::vec Ax;
    LinearAlgebra::blockSparseProduct(Tt, B, x, Ax);
    arma::vec r = b - Ax;
    double trueResidual = arma::norm(r);

    int iter = 0;
    double prevResidual = trueResidual;

    while (trueResidual > tol && iter < maxRestart) {
        arma::vec z;
        LinearAlgebra::sorPreconditioner(B, r, z);

        arma::mat Q, H;
        int kArnold = 0;

        LinearAlgebra::arnoldi(z, m, Q, H, kArnold,
            [&](const arma::vec& x_, arma::vec& y_) {
                LinearAlgebra::blockSparseProduct(Tt, B, x_, y_);
            },
            [&](const arma::vec& v_, arma::vec& z_) {
                LinearAlgebra::sorPreconditioner(B, v_, z_);
            });

        arma::vec baux = arma::zeros(kArnold + 1);
        baux(0) = arma::norm(z);

        arma::vec y;
        arma::solve(y, H, baux);

        x += Q.cols(0, kArnold - 1) * y;

        LinearAlgebra::blockSparseProduct(Tt, B, x, Ax);
        r = b - Ax;
        trueResidual = arma::norm(r);
        ++iter;

        // === Compute residual drop ratio ===
        double drop = prevResidual / trueResidual;

        // === Adaptive tuning of m (skip if M <= 2 to preserve m = 1) ===
        if (M > 16) {
            double looseness      = 1.0 + 4.0 / m;
            double aggressiveness = 1.0 + 0.2 * m;
            int deltaM = std::max(1, static_cast<int>(std::round(0.4 * m)));

            if (drop < looseness && m + deltaM <= max_m) {
                m += deltaM;
            } else if (drop > aggressiveness && m - deltaM >= min_m) {
                m -= deltaM;
            }
       }

        prevResidual = trueResidual;
    }

    finalResidual = trueResidual;
}




void solveHessenbergLSQR(const arma::mat& H, double beta,
                                        arma::vec& y, double& gamma) {
    int m = H.n_cols;
    arma::vec baux = arma::zeros(m + 1);
    baux(0) = beta;

    arma::mat Qaux = H;

    // === Apply Givens rotations to reduce H to upper triangular ===
    for (int i = 0; i < m; ++i) {
        double a = Qaux(i, i);
        double b = Qaux(i + 1, i);
        double denom = std::hypot(a, b);
        if (denom < 1e-14) continue;

        double c = a / denom;
        double s = b / denom;

        // Rotate rows i and i+1 of Qaux
        arma::rowvec Qi   = Qaux.row(i);
        arma::rowvec Qip1 = Qaux.row(i + 1);
        Qaux.row(i)       =  c * Qi + s * Qip1;
        Qaux.row(i + 1)   = -s * Qi + c * Qip1;

        // Apply same rotation to baux
        double bi    = baux(i);
        double bip1  = baux(i + 1);
        baux(i)      =  c * bi + s * bip1;
        baux(i + 1)  = -s * bi + c * bip1;
    }

    gamma = baux(m);  // Final value (||residual|| after LSQR)
    baux = baux.subvec(0, m - 1);
    Qaux = Qaux.rows(0, m - 1);  // Now Qaux is upper triangular (R)

    // === Back-substitution to solve R y = baux ===
    y = arma::zeros(m);
    for (int j = m - 1; j >= 0; --j) {
        double sum = 0.0;
        if (j < m - 1) {
            sum = arma::dot(Qaux.row(j).subvec(j + 1, m - 1), y.subvec(j + 1, m - 1));
        }
        if (std::abs(Qaux(j, j)) < 1e-14) {
            y(j) = 0.0;
        } else {
            y(j) = (baux(j) - sum) / Qaux(j, j);
        }
    }
}

void LinearAlgebra::primalSystemProduct(const arma::vec& x, arma::vec& y,
                                        double a, double b, double c)
{
    const int M = x.n_elem;
    y.set_size(M);

    // First row
    y(0) = b * x(0) + c * x(1);

    // Middle rows
    for (int i = 1; i < M - 1; ++i) {
        y(i) = a * x(i - 1) + b * x(i) + c * x(i + 1);
    }

    // Last row
    y(M - 1) = a * x(M - 2) + b * x(M - 1);
}

void LinearAlgebra::solveBidiagonalPreconditioner(const arma::vec& v, arma::vec& z,
                                                  double a, double b)
{
    const int M = v.n_elem;
    z.set_size(M);
    double r = 2.08188 - 2.52909 / std::pow(static_cast<double>(M), 0.59664);
    // First element
    z(0) = v(0) / b;

    // Forward substitution
    for (int i = 1; i < M; ++i) {
        z(i) = (v(i) - r * a * z(i - 1)) / b;
    }
}

void LinearAlgebra::gmres1D(const arma::vec& b, double tol, [[maybe_unused]] int dummy_m, int maxRestart,
                          arma::vec& x, double& finalResidual,
                          double a, double b_diag, double c)
{
    const int n = b.n_elem;
    const int M = n;  // M = system size

    const int min_m = 1;
    const int max_m = 100;

    x.zeros(n);

    int m;
    if (M <= 16) {
        m = 1;
    } else {
        double base      = 0.2;
        double weightM   = 0.05 * M;
        double weightTol = 0.6 * std::sqrt(-std::log10(tol));

        m = std::round(std::clamp(base + weightM + weightTol,
                                  static_cast<double>(min_m),
                                  static_cast<double>(max_m)));
    }

    arma::vec Ax;
    primalSystemProduct(x, Ax, a, b_diag, c);

    arma::vec residual = b - Ax;
    double trueResidual = arma::norm(residual);
    double prevResidual = trueResidual;

    int iter = 0;
    m = 30;
    while (trueResidual > tol && iter < maxRestart) {
        arma::vec z;
        solveBidiagonalPreconditioner(residual, z, a, b_diag);

        arma::mat Q, H;
        int kArnold = 0;

        arnoldi(z, m, Q, H, kArnold,
            [&](const arma::vec& x_, arma::vec& y_) {
                primalSystemProduct(x_, y_, a, b_diag, c);
            },
            [&](const arma::vec& v_, arma::vec& z_) {
                solveBidiagonalPreconditioner(v_, z_, a, b_diag);
            });

        arma::vec baux = arma::zeros(kArnold + 1);
        baux(0) = arma::norm(z);

        arma::vec y;
        arma::solve(y, H, baux);

        x += Q.cols(0, kArnold - 1) * y;

        primalSystemProduct(x, Ax, a, b_diag, c);
        residual = b - Ax;
        trueResidual = arma::norm(residual);
        ++iter;

        double drop = prevResidual / trueResidual;
/*
        if (M > 16) {
            double looseness      = 1.0 + 4.0 / m;
            double aggressiveness = 1.0 + 0.2 * m;
            int deltaM = std::max(1, static_cast<int>(std::round(0.4 * m)));

            if (drop < looseness && m + deltaM <= max_m) {
                m += deltaM;
            } else if (drop > aggressiveness && m - deltaM >= min_m) {
                m -= deltaM;
            }
        }*/

        prevResidual = trueResidual;
    }

    finalResidual = trueResidual;
}