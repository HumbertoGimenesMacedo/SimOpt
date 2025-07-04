#include "LinearAlgebra.hpp"

#include <cassert>
#include <stdexcept>
#include <cmath>
PetscErrorCode LinearAlgebra::ApplyA(Mat A, Vec x, Vec y) {
    void* ctx_raw;
    MatShellGetContext(A, &ctx_raw);
    auto* ctx = static_cast<LinearAlgebra::GmresContext*>(ctx_raw);

    int n = ctx->M * ctx->P;

    // Copy input vector x into preallocated Armadillo vector
    VecGetValues(x, n, ctx->indices.data(), ctx->x_arma.memptr());

    // Perform block-sparse matrix-vector product: y_arma = A * x_arma
    LinearAlgebra::blockSparseProduct(ctx->M, ctx->P, *(ctx->Tt), *(ctx->B),
                                      ctx->x_arma, ctx->y_arma);

    // Copy result back into PETSc vector y
    for (int i = 0; i < n; ++i) {
        VecSetValue(y, i, ctx->y_arma(i), INSERT_VALUES);
    }

    VecAssemblyBegin(y);
    VecAssemblyEnd(y);
    return 0;
}

/*
PetscErrorCode LinearAlgebra::ApplyA(Mat A, Vec x, Vec y) {
    void* ctx_raw;
    MatShellGetContext(A, &ctx_raw);
    auto* ctx = static_cast<GmresContext*>(ctx_raw);

    int n = ctx->M * ctx->P;
    arma::vec x_arma(n), y_arma(n);
    std::vector<PetscInt> indices(n);
    std::iota(indices.begin(), indices.end(), 0);

    VecGetValues(x, n, indices.data(), x_arma.memptr());

    blockSparseProduct(ctx->M, ctx->P, *(ctx->Tt), *(ctx->B), x_arma, y_arma);

    for (int i = 0; i < n; ++i)
        VecSetValue(y, i, y_arma(i), INSERT_VALUES);

    VecAssemblyBegin(y);
    VecAssemblyEnd(y);
    return 0;
}*/

/*
PetscErrorCode LinearAlgebra::ApplyPrecond(PC pc, Vec x, Vec y) {
    void* ctx_raw;
    PCShellGetContext(pc, &ctx_raw);
    auto* ctx = static_cast<GmresContext*>(ctx_raw);

    int n = ctx->M * ctx->P;
    arma::vec x_arma(n), y_arma(n);
    std::vector<PetscInt> indices(n);
    std::iota(indices.begin(), indices.end(), 0);

    VecGetValues(x, n, indices.data(), x_arma.memptr());

    sorPreconditioner(ctx->M, ctx->P, *(ctx->B), x_arma, y_arma);

    for (int i = 0; i < n; ++i)
        VecSetValue(y, i, y_arma(i), INSERT_VALUES);

    VecAssemblyBegin(y);
    VecAssemblyEnd(y);
    return 0;
}
*/

PetscErrorCode LinearAlgebra::ApplyPrecond(PC pc, Vec x, Vec y) {
    void* ctx_raw;
    PCShellGetContext(pc, &ctx_raw);
    auto* ctx = static_cast<LinearAlgebra::GmresContext*>(ctx_raw);

    int n = ctx->M * ctx->P;

    // Copy input vector x into preallocated buffer
    VecGetValues(x, n, ctx->indices.data(), ctx->x_arma.memptr());

    // Apply SOR preconditioner: y_arma = M^{-1} * x_arma
    LinearAlgebra::sorPreconditioner(ctx->M, ctx->P, *(ctx->B),
                                     ctx->x_arma, ctx->y_arma);

    // Copy result back into PETSc vector y
    for (int i = 0; i < n; ++i) {
        VecSetValue(y, i, ctx->y_arma(i), INSERT_VALUES);
    }

    VecAssemblyBegin(y);
    VecAssemblyEnd(y);
    return 0;
}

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
    const double tol = 1e-12;
    int n = z.n_elem;

    Q.zeros(n, m + 1);
    H.zeros(m + 1, m);

    arma::vec q = z / arma::norm(z);
    Q.col(0) = q;

    for (int k = 0; k < m; ++k) {
        arma::vec Aq(q.n_elem, arma::fill::zeros);
        applyA(q, Aq);  // A * q

        arma::vec w(q.n_elem, arma::fill::zeros);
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
            H = H.submat(0, 0, k, k);
            return;
        }
    }

    k_arnold = m;
    Q = Q.cols(0, m);
    // H remains (m+1)-by-m for full Krylov projection
}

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