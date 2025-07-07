#include "catch.hpp"
#include "LinearAlgebra.hpp"
#include "LaplaceSimulator.hpp"
#include <armadillo>
#include <chrono>
#include <petscksp.h>


TEST_CASE("Scalar Thomas algorithm vs. arma::solve", "[scalarThomas]") {
    // Constants
    const int n = 100;             // System size
    const double a = -1.0;         // Sub-diagonal
    const double b =  4.0;         // Main diagonal
    const double c = -1.0;         // Super-diagonal
    const double tol = 1e-10;

    // Create tridiagonal matrix A manually
    arma::mat A(n, n, arma::fill::zeros);
    A.diag(-1).fill(a);
    A.diag( 0).fill(b);
    A.diag(+1).fill(c);

    // Create random RHS
    arma::vec d = arma::randu<arma::vec>(n);

    // Solve with Armadillo
    arma::vec u_ref = arma::solve(A, d);

    SECTION("Without refinement") {
        arma::vec u;
        LinearAlgebra::scalarThomas(a, b, c, d, u);

        REQUIRE(u.n_elem == n);
        for (arma::uword i = 0; i < u.n_elem; ++i) {
            REQUIRE(u[i] == Approx(u_ref[i]).margin(tol));
        }
    }

    SECTION("With refinement") {
        arma::vec u;
        LinearAlgebra::scalarThomas(a, b, c, d, u,
                                    /*refine=*/true,
                                    /*maxIter=*/2,
                                    /*tol=*/1e-12);

        REQUIRE(u.n_elem == n);
        for (arma::uword i = 0; i < u.n_elem; ++i) {
            REQUIRE(u[i] == Approx(u_ref[i]).margin(tol));
        }
    }
}

TEST_CASE("blockThomas vs. arma::solve on block-tridiagonal system", "[blockThomas]") 
{
    SECTION("Simple identity blocks without refinement") {
        const int M = 2;
        const int n = 4;
        const int fullSize = (M + 2) * n;
        const int interiorSize = M * n;

        arma::vec u(fullSize, arma::fill::zeros);
        arma::vec d(interiorSize);
        for (int i = 0; i < interiorSize; ++i)
            d(i) = i + 1.0;

        arma::mat T = arma::eye<arma::mat>(n, n);
        arma::mat B = arma::zeros<arma::mat>(n, n);

        LinearAlgebra::blockThomas(T, B, d, u,
                                   /*refine=*/false,
                                   /*maxIter=*/0,
                                   /*tol=*/1e-12);

        arma::vec u_block = u.subvec(n, n + interiorSize - 1);

        arma::mat A(interiorSize, interiorSize, arma::fill::zeros);
        for (int blk = 0; blk < M; ++blk) {
            int row = blk * n;
            A.submat(row, row, row + n - 1, row + n - 1) = T;

            if (blk > 0) {
                int col = (blk - 1) * n;
                A.submat(row, col, row + n - 1, col + n - 1) = B;
            }

            if (blk < M - 1) {
                int col = (blk + 1) * n;
                A.submat(row, col, row + n - 1, col + n - 1) = B;
            }
        }

        arma::vec u_ref = arma::solve(A, d);

        const double tol = 1e-8;
        REQUIRE(u_block.n_elem == u_ref.n_elem);
        for (arma::uword i = 0; i < u_ref.n_elem; ++i) {
            REQUIRE(u_block(i) == Approx(u_ref(i)).margin(tol));
        }
    }

    SECTION("Random SPD blocks with refinement") {
        arma::arma_rng::set_seed(12345);

        for (int M : {2, 3}) {
            const int n = M + 2;
            const int fullSize = (M + 2) * n;
            const int interiorSize = M * n;

            arma::mat R = arma::randu<arma::mat>(n, n);
            arma::mat T = R.t() * R + arma::eye<arma::mat>(n, n) * n;

            arma::mat B = arma::randu<arma::mat>(n, n) * 0.1;

            arma::vec d = arma::randu<arma::vec>(interiorSize);
            arma::vec u(fullSize, arma::fill::zeros);

            LinearAlgebra::blockThomas(T, B, d, u,
                                       /*refine=*/true,
                                       /*maxIter=*/2,
                                       /*tol=*/1e-12);

            arma::vec u_block = u.subvec(n, n + interiorSize - 1);

            arma::mat A(interiorSize, interiorSize, arma::fill::zeros);
            for (int blk = 0; blk < M; ++blk) {
                int row = blk * n;
                A.submat(row, row, row + n - 1, row + n - 1) = T;

                if (blk > 0) {
                    int col = (blk - 1) * n;
                    A.submat(row, col, row + n - 1, col + n - 1) = B;
                }

                if (blk < M - 1) {
                    int col = (blk + 1) * n;
                    A.submat(row, col, row + n - 1, col + n - 1) = B;
                }
            }

            arma::vec u_ref = arma::solve(A, d);

            const double tol = 1e-10;
            REQUIRE(u_block.n_elem == u_ref.n_elem);
            for (arma::uword i = 0; i < u_ref.n_elem; ++i) {
                REQUIRE(u_block(i) == Approx(u_ref(i)).margin(tol));
            }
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
    LinearAlgebra::blockSparseProduct(Tt, B, x, actual);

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
    double omega = std::clamp(2.08188 - 2.52909 / std::pow(double(M), 0.59664), 1.0, 2.0);
    arma::vec v = arma::randn<arma::vec>(M * P);
    arma::vec z, z_ref;

    // === Build matrices ===
    LaplaceSimulator sim(1.0, M, 2);  // L = 1.0, p = 2
    arma::sp_mat Tt = sim.getTtSparse();
    arma::sp_mat B  = sim.getBSparse();

    // === Preconditioner application ===
    LinearAlgebra::sorPreconditioner(B, v, z);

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
        LinearAlgebra::blockSparseProduct(sim.getTtSparse(), sim.getBSparse(), x, y);
    };

    auto applyPrecond = [&](const arma::vec& v, arma::vec& z) {
        LinearAlgebra::sorPreconditioner(sim.getBSparse(), v, z);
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

struct Context {
    const arma::sp_mat* Tt;
    const arma::sp_mat* B;
};

PetscErrorCode matMult_BlockSparse(Mat A, Vec x, Vec y) {
    Context* ctx;
    PetscFunctionBeginUser;

    PetscCall(MatShellGetContext(A, &ctx));

    PetscInt n;
    PetscCall(VecGetSize(x, &n));
    arma::vec x_arma(n);

    std::vector<PetscInt> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    PetscCall(VecGetValues(x, n, indices.data(), x_arma.memptr()));

    arma::vec y_arma;
    LinearAlgebra::blockSparseProduct(*ctx->Tt, *ctx->B, x_arma, y_arma);

    for (int i = 0; i < y_arma.n_elem; ++i) {
        PetscCall(VecSetValue(y, i, y_arma(i), INSERT_VALUES));
    }
    PetscCall(VecAssemblyBegin(y));
    PetscCall(VecAssemblyEnd(y));

    PetscFunctionReturn(0);
}

PetscErrorCode pcApply_SOR(PC pc, Vec x, Vec y) {
    Context* ctx;
    PetscFunctionBeginUser;

    PetscCall(PCShellGetContext(pc, &ctx));

    PetscInt n;
    PetscCall(VecGetSize(x, &n));
    arma::vec x_arma(n);
    std::vector<PetscInt> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    PetscCall(VecGetValues(x, n, indices.data(), x_arma.memptr()));

    arma::vec y_arma;
    LinearAlgebra::sorPreconditioner(*ctx->B, x_arma, y_arma);

    for (int i = 0; i < y_arma.n_elem; ++i) {
        PetscCall(VecSetValue(y, i, y_arma(i), INSERT_VALUES));
    }
    PetscCall(VecAssemblyBegin(y));
    PetscCall(VecAssemblyEnd(y));

    PetscFunctionReturn(0);
}

TEST_CASE("Compare custom GMRES with PETSc GMRES", "[gmres][petsc][linear]") {
    double L = 1.0;
    int M = 89;
    int p = 2;
    double tol = 1e-1;
    int restart = 10;
    int maxIter = 10000;

    LaplaceSimulator simulator(L, M, p);
    const arma::sp_mat& Tt = simulator.getTtSparse();
    const arma::sp_mat& B  = simulator.getBSparse();

    int n = static_cast<int>(Tt.n_rows * M);
    arma::vec b = arma::randu<arma::vec>(n);

    // === Solve using custom GMRES ===
    arma::vec x_custom;
    double residual_custom = 0.0;

    auto t1 = std::chrono::high_resolution_clock::now();
    LinearAlgebra::gmres(b, tol, restart, maxIter, x_custom, residual_custom, Tt, B);
    auto t2 = std::chrono::high_resolution_clock::now();
    double time_custom = std::chrono::duration<double>(t2 - t1).count();

    // === Solve using PETSc GMRES ===
    PetscInitialize(NULL, NULL, NULL, NULL);

    Context ctx{&Tt, &B};
    Mat A_shell;
    MatCreateShell(PETSC_COMM_SELF, n, n, n, n, &ctx, &A_shell);
    MatShellSetOperation(A_shell, MATOP_MULT, (void (*)(void))matMult_BlockSparse);

    Vec x_petsc, b_petsc;
    VecCreateSeq(PETSC_COMM_SELF, n, &x_petsc);
    VecCreateSeq(PETSC_COMM_SELF, n, &b_petsc);
    for (int i = 0; i < n; ++i) {
        VecSetValue(b_petsc, i, b(i), INSERT_VALUES);
    }
    VecAssemblyBegin(b_petsc);
    VecAssemblyEnd(b_petsc);

    KSP ksp;
    KSPCreate(PETSC_COMM_SELF, &ksp);
    KSPSetOperators(ksp, A_shell, A_shell);
    KSPSetType(ksp, KSPGMRES);
    KSPSetTolerances(ksp, 0.0, tol, PETSC_DEFAULT, maxIter);
    KSPGMRESSetRestart(ksp, restart);
    KSPSetFromOptions(ksp);

    // === SOR Preconditioner ===
    PC pc;
    KSPGetPC(ksp, &pc);
    PCSetType(pc, PCSHELL);
    PCShellSetContext(pc, &ctx);
    PCShellSetApply(pc, pcApply_SOR);

    auto t3 = std::chrono::high_resolution_clock::now();
    KSPSolve(ksp, b_petsc, x_petsc);
    auto t4 = std::chrono::high_resolution_clock::now();
    double time_petsc = std::chrono::duration<double>(t4 - t3).count();

    int its;
    KSPGetIterationNumber(ksp, &its);

    PetscReal finalResidualNorm;
    KSPGetResidualNorm(ksp, &finalResidualNorm);

    arma::vec x_petsc_arma(n);
    for (int i = 0; i < n; ++i) {
        PetscScalar val;
        VecGetValues(x_petsc, 1, &i, &val);
        x_petsc_arma(i) = val;
    }

    double diff = arma::norm(x_custom - x_petsc_arma, "inf");

    std::cout << "[GMRES Comparison]" << std::endl;
    std::cout << "Custom GMRES time: " << time_custom << " s" << std::endl;
    std::cout << "PETSc GMRES time:  " << time_petsc << " s, iterations: " << its << std::endl;
    std::cout << "Max difference:    " << diff << std::endl;
    std::cout << "PETSc final residual: " << finalResidualNorm << std::endl;
    std::cout << "Custom final residual: " << residual_custom << std::endl;

    REQUIRE(diff < 5*tol);

    VecDestroy(&x_petsc);
    VecDestroy(&b_petsc);
    KSPDestroy(&ksp);
    MatDestroy(&A_shell);
    PetscFinalize();
}

TEST_CASE("GMRES meets tolerance and avoids oversolving", "[gmres][residual]") {
    std::vector<double> tolerances = {1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8};

    arma::arma_rng::set_seed(std::time(NULL));
    for (int M = 2; M <= 128; ++M) {
        LaplaceSimulator sim2(1.0, M, 2);
        arma::sp_mat Tt = sim2.getTtSparse();
        arma::sp_mat B  = sim2.getBSparse(); 

        int N = Tt.n_rows * M;
        for (double tol : tolerances) {
            arma::vec b = arma::randu(N);

            arma::vec x;
            double finalResidual = 0.0;

            LinearAlgebra::gmres(b, tol, 4, 10000, x, finalResidual, Tt, B);

            INFO("M = " << M << ", tol = " << tol << ", final residual = " << finalResidual);

            REQUIRE(finalResidual < tol);
            REQUIRE(finalResidual >= 0.01 * tol);
        }
    }
}