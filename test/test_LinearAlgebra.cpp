#include "catch.hpp"
#include "LinearAlgebra.hpp"
#include "LaplaceSimulator.hpp"
#include <armadillo>
#include <chrono>
#include <petscksp.h>

TEST_CASE("LinearAlgebra::thomas solves constant‐coefficient tridiagonal systems", "[thomas]") {
    arma::arma_rng::set_seed(123);

    for (int n : {5, 10, 50}) {
        // constant sub‐/main‐/super‐diagonals
        double aBar = -1.0;
        double bBar = 10.0;
        double cBar = -1.0;

        // build the full A matrix
        arma::mat A = arma::mat(n, n, arma::fill::zeros);
        for (int i = 0; i < n; ++i) {
            A(i,i) = bBar;
            if (i+1 < n) {
                A(i+1,i) = aBar;
                A(i,i+1) = cBar;
            }
        }

        // random RHS
        arma::vec d = arma::randu<arma::vec>(n);

        // Armadillo solution
        arma::vec x_expected = arma::solve(A, d);

        // Thomas solution
        arma::vec x_thomas;
        REQUIRE_NOTHROW(LinearAlgebra::scalarThomas(aBar, bBar, cBar, d, x_thomas));

        // compare entry‐wise
        for (int i = 0; i < n; ++i) {
            REQUIRE(x_thomas[i] == Approx(x_expected[i]).epsilon(1e-8));
        }
    }
}

TEST_CASE("blockSparseProduct matches full A * x product", "[product]") {
    // === Parameters ===
    const int M = 32;
    const double L = 1.0;
    const int P = M + 2;       // Grid size per dimension
    const int p = 2;           // Degree of polynomial BC
    const int N = M * P;       // Total unknowns

    LaplaceSimulator sim(L, M, p);  // Automatically initializes matrices

    const arma::sp_mat& Tt = sim.getTtSparse();  // Diagonal block (P x P)
    const arma::sp_mat& B  = sim.getBSparse();   // Off-diagonal block (P x P)

    // === Build full block tridiagonal matrix A (size N x N) ===
    arma::sp_mat A(N, N);
    for (int i = 0; i < M; ++i) {
        int row = i * P;

        A.submat(row, row, row + P - 1, row + P - 1) = Tt;

        if (i > 0) {
            int col = (i - 1) * P;
            A.submat(row, col, row + P - 1, col + P - 1) = B;
        }

        if (i < M - 1) {
            int col = (i + 1) * P;
            A.submat(row, col, row + P - 1, col + P - 1) = B;
        }
    }

    // === Random input and expected output ===
    arma::vec x = arma::randn<arma::vec>(N);
    arma::vec expected = A * x;

    arma::vec actual;
    LinearAlgebra::blockSparseProduct(M, P, Tt, B, x, actual);

    // === Comparison ===
    REQUIRE(expected.n_elem == actual.n_elem);
    for (std::size_t i = 0; i < expected.n_elem; ++i) {
        REQUIRE(actual(i) == Approx(expected(i)).epsilon(1e-12));
    }
}

TEST_CASE("SOR preconditioner solves M z = omega * v","[precond]") {
    // === Setup ===
    int M = 10;
    int P = M + 2;
    double omega = 1.5;
    arma::vec v = arma::randn<arma::vec>(M * P);
    arma::vec z, z_ref;

    // === Build matrices ===
    LaplaceSimulator sim(1.0, M, 2);  // L = 1.0, p = 2
    arma::sp_mat Tt = sim.getTtSparse();
    arma::sp_mat B  = sim.getBSparse();

    // === Preconditioner application ===
    LinearAlgebra::sorPreconditioner(M, P, B, v, z);

    // === Build full block-tridiagonal matrix M ===
    const std::size_t blockSize = P;
    const std::size_t totalSize = M * P;
    arma::sp_mat A(totalSize, totalSize);

    for (int i = 0; i < M; ++i) {
        std::size_t row = i * P;

        // Main diagonal block
        A.submat(row, row, row + P - 1, row + P - 1) = Tt;

        // Lower diagonal block
        if (i > 0) {
            std::size_t col = (i - 1) * P;
            A.submat(row, col, row + P - 1, col + P - 1) = omega * B;
        }
    }

    // === Reference solution using sparse direct solver ===
    REQUIRE(arma::spsolve(z_ref, A, v, "superlu"));

    // === Compare ===
    double relError = arma::norm(z - z_ref, "inf") / arma::norm(z_ref, "inf");
    INFO("Relative error: " << relError);
    REQUIRE(relError < 1e-10);  // stricter now
}

TEST_CASE("Arnoldi process generates orthonormal basis and Krylov projection", "[arnoldi]") {
    const int L = 1;
    const int M = 32;
    const int p = 2;
    const int P = M + 2;
    const int m = 20;

    LaplaceSimulator sim(L, M, p);
    arma::vec z = arma::randn(M * P);

    arma::mat Q, H;
    int k_arnold = 0;

    // Create lambdas for applyA and applyPrecond
    auto applyA = [&](const arma::vec& x, arma::vec& y) {
        LinearAlgebra::blockSparseProduct(M, P, sim.getTtSparse(), sim.getBSparse(), x, y);
    };

    auto applyPrecond = [&](const arma::vec& v, arma::vec& z) {
        LinearAlgebra::sorPreconditioner(M, P, sim.getBSparse(), v, z);
    };

    LinearAlgebra::arnoldi(z, m, Q, H, k_arnold, applyA, applyPrecond);

    // === Check orthonormality: Q^T Q ≈ I ===
    arma::mat QtQ = Q.t() * Q;
    arma::mat I = arma::eye(QtQ.n_rows, QtQ.n_cols);
    double orthoError = arma::norm(QtQ - I, "fro");
    REQUIRE(orthoError < 1e-10);

   arma::mat MAQ(Q.n_rows, H.n_cols);
    for (int j = 0; j < H.n_cols; ++j) {
        arma::vec Aq(Q.n_rows, arma::fill::zeros);
        applyA(Q.col(j), Aq);  // A * q_j

        arma::vec w(Q.n_rows, arma::fill::zeros);
        applyPrecond(Aq, w);   // w = M^{-1} * A * q_j

        MAQ.col(j) = w;
    }

    arma::mat QH = Q * H;
    double arnoldiError = arma::norm(MAQ - QH);
    REQUIRE(arnoldiError < 1e-10);
}

/*
struct GmresContext {
    int M, P;
    const arma::sp_mat* Tt;
    const arma::sp_mat* B;
};

PetscErrorCode ApplyA(Mat A, Vec x, Vec y) {
    void* ctx_raw;
    MatShellGetContext(A, &ctx_raw);
    auto* ctx = static_cast<GmresContext*>(ctx_raw);

    int n = ctx->M * ctx->P;
    arma::vec x_arma(n), y_arma(n);
    std::vector<PetscInt> indices(n);
    std::iota(indices.begin(), indices.end(), 0);  // [0, 1, ..., n-1]

    VecGetValues(x, n, indices.data(), x_arma.memptr());

    LinearAlgebra::blockSparseProduct(ctx->M, ctx->P, *(ctx->Tt), *(ctx->B), x_arma, y_arma);

    for (int i = 0; i < n; ++i)
        VecSetValue(y, i, y_arma(i), INSERT_VALUES);

    VecAssemblyBegin(y);
    VecAssemblyEnd(y);
    return 0;
}

PetscErrorCode ApplyPrecond(PC pc, Vec x, Vec y) {
    void* ctx_raw;
    PCShellGetContext(pc, &ctx_raw);
    auto* ctx = static_cast<GmresContext*>(ctx_raw);

    int n = ctx->M * ctx->P;
    arma::vec x_arma(n), y_arma(n);
    std::vector<PetscInt> indices(n);
    std::iota(indices.begin(), indices.end(), 0);  // [0, 1, ..., n-1]

    VecGetValues(x, n, indices.data(), x_arma.memptr());

    LinearAlgebra::sorPreconditioner(ctx->M, ctx->P, *(ctx->B), x_arma, y_arma);

    for (int i = 0; i < n; ++i)
        VecSetValue(y, i, y_arma(i), INSERT_VALUES);

    VecAssemblyBegin(y);
    VecAssemblyEnd(y);
    return 0;
}

struct GmresContext {
        int M;                       ///< Number of blocks in block-tridiagonal system
        int P;                       ///< Size of each block
        const arma::sp_mat* Tt;      ///< Pointer to Tᵗ matrix
        const arma::sp_mat* B;       ///< Pointer to B matrix

        arma::vec x_arma;            ///< Reusable buffer for input vector
        arma::vec y_arma;            ///< Reusable buffer for output vector
        std::vector<PetscInt> indices;  ///< Reusable index vector

        /// \brief Initialize internal buffers based on M and P
        void initializeBuffers() {
            int n = M * P;
            x_arma.set_size(n);
            y_arma.set_size(n);
            indices.resize(n);
            std::iota(indices.begin(), indices.end(), 0);
        }
    };

    PetscErrorCode ApplyA(Mat A, Vec x, Vec y) {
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

PetscErrorCode ApplyPrecond(PC pc, Vec x, Vec y) {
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

TEST_CASE("GMRES implementation compared to PETSc", "[gmres]") {
    const int L = 1;
    const int M = 64;
    const int p = 2;
    const int P = M + 2;

    LaplaceSimulator sim(L, M, p);
    int n = M * P;
    arma::vec b = arma::randu<arma::vec>(n);

    arma::vec x_custom;
    double tol = 1e-7;
    int restart = 4;
    int maxIter = 1000;
    double residual_custom = 0.0;

    auto t1 = std::chrono::high_resolution_clock::now();
    LinearAlgebra::gmres(b, tol, 4, maxIter, x_custom, residual_custom, M, P, sim.getTtSparse(), sim.getBSparse());
    auto t2 = std::chrono::high_resolution_clock::now();
    double time_custom = std::chrono::duration<double>(t2 - t1).count();

    PetscInitialize(NULL, NULL, NULL, NULL);

    GmresContext ctx{M, P, &sim.getTtSparse(), &sim.getBSparse()};

    Mat A_shell;
    MatCreateShell(PETSC_COMM_SELF, n, n, n, n, &ctx, &A_shell);
    MatShellSetOperation(A_shell, MATOP_MULT, (void(*)(void))ApplyA);

    KSP ksp;
    KSPCreate(PETSC_COMM_SELF, &ksp);
    KSPSetOperators(ksp, A_shell, A_shell);

    PC pc;
    KSPGetPC(ksp, &pc);
    PCSetType(pc, PCSHELL);
    PCShellSetContext(pc, &ctx);
    PCShellSetApply(pc, ApplyPrecond);

    //KSPSetTolerances(ksp, PETSC_DEFAULT, tol, PETSC_DEFAULT, maxIter);
    
    KSPSetTolerances( ksp, 0, tol, PETSC_DEFAULT, maxIter);
    KSPSetType(ksp, KSPGMRES);
    KSPSetNormType(ksp, KSP_NORM_UNPRECONDITIONED);
    KSPGMRESSetRestart(ksp, restart);
    //KSPSetFromOptions(ksp);

    Vec x_petsc, b_petsc;
    VecCreateSeq(PETSC_COMM_SELF, n, &b_petsc);
    VecCreateSeq(PETSC_COMM_SELF, n, &x_petsc);

    for (int i = 0; i < n; ++i)
        VecSetValue(b_petsc, i, b(i), INSERT_VALUES);

    VecAssemblyBegin(b_petsc);
    VecAssemblyEnd(b_petsc);

    auto t3 = std::chrono::high_resolution_clock::now();
    KSPSolve(ksp, b_petsc, x_petsc);
    auto t4 = std::chrono::high_resolution_clock::now();
    double time_petsc = std::chrono::duration<double>(t4 - t3).count();

    PetscReal residual_norm;
    KSPGetResidualNorm(ksp, &residual_norm);
    std::cout << "Final PETSc residual norm: " << residual_norm << "\n";
    std::cout << "Final custom PETSc residual norm: " << residual_custom << "\n";

    int its;
    KSPGetIterationNumber(ksp, &its);

    arma::vec x_petsc_arma(n);
    for (int i = 0; i < n; ++i) {
        PetscScalar val;
        VecGetValues(x_petsc, 1, &i, &val);
        x_petsc_arma(i) = val;
    }

    // === Compute true residual r = b - A * x ===
    arma::vec Ax(n, arma::fill::zeros);
    LinearAlgebra::blockSparseProduct(M, P, sim.getTtSparse(), sim.getBSparse(), x_petsc_arma, Ax);
    arma::vec r_true = b - Ax;
    double true_residual_norm = arma::norm(r_true, 2);

    std::cout << "True PETSc residual norm ||b - Ax||: " << true_residual_norm << "\n";

    double diff = arma::norm(x_custom - x_petsc_arma, "inf");

    std::cout << "[GMRES Comparison]\n";
    std::cout << "Custom GMRES time: " << time_custom << " s\n";
    std::cout << "PETSc GMRES time:  " << time_petsc << " s, iterations: " << its << "\n";
    std::cout << "Max difference:    " << diff << "\n";

    VecDestroy(&x_petsc);
    VecDestroy(&b_petsc);
    KSPDestroy(&ksp);
    PetscFinalize();

    REQUIRE(diff < 1e-6);
}
*/