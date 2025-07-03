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

TEST_CASE("GMRES implementation compared to PETSc", "[gmres]") {
    const int L = 1;
    const int M = 8;
    const int p = 2;
    const int P = M + 2;

    LaplaceSimulator sim(L, M, p);
    int n = M * P;
    arma::vec b = arma::randu<arma::vec>(n);

    arma::vec x_custom;
    double tol = 1e-8;
    int restart = 4;
    int maxIter = 500;
    double residual_custom = 0.0;

    auto t1 = std::chrono::high_resolution_clock::now();
    LinearAlgebra::gmres(b, tol, restart, maxIter, x_custom, residual_custom, M, P, sim.getTtSparse(), sim.getBSparse());
    auto t2 = std::chrono::high_resolution_clock::now();
    double time_custom = std::chrono::duration<double>(t2 - t1).count();

    PetscInitialize(NULL, NULL, NULL, NULL);
    Vec x_petsc, b_petsc;
    KSP ksp;
    Mat A_petsc;

    MatCreateSeqAIJ(PETSC_COMM_SELF, n, n, 10, NULL, &A_petsc);
    for (int i = 0; i < n; ++i) {
        arma::vec ei = arma::zeros<arma::vec>(n);
        ei(i) = 1.0;
        arma::vec Ai;
        LinearAlgebra::blockSparseProduct(M, P, sim.getTtSparse(), sim.getBSparse(), ei, Ai);
        for (int j = 0; j < n; ++j) {
            if (j == i || std::abs(Ai(j)) > 1e-14) {
                MatSetValue(A_petsc, j, i, Ai(j), INSERT_VALUES);
            }
        }
    }
    MatAssemblyBegin(A_petsc, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(A_petsc, MAT_FINAL_ASSEMBLY);

    VecCreateSeq(PETSC_COMM_SELF, n, &b_petsc);
    VecCreateSeq(PETSC_COMM_SELF, n, &x_petsc);

    for (int i = 0; i < n; ++i) {
        VecSetValue(b_petsc, i, b(i), INSERT_VALUES);
    }
    VecAssemblyBegin(b_petsc);
    VecAssemblyEnd(b_petsc);

    KSPCreate(PETSC_COMM_SELF, &ksp);
    KSPSetOperators(ksp, A_petsc, A_petsc);
    KSPSetTolerances(ksp, tol, PETSC_DEFAULT, PETSC_DEFAULT, maxIter);
    KSPSetType(ksp, KSPGMRES);
    KSPSetFromOptions(ksp);

    auto t3 = std::chrono::high_resolution_clock::now();
    KSPSolve(ksp, b_petsc, x_petsc);
    auto t4 = std::chrono::high_resolution_clock::now();
    double time_petsc = std::chrono::duration<double>(t4 - t3).count();

    int its;
    KSPGetIterationNumber(ksp, &its);

    arma::vec x_petsc_arma(n);
    for (int i = 0; i < n; ++i) {
        PetscScalar val;
        VecGetValues(x_petsc, 1, &i, &val);
        x_petsc_arma(i) = val;
    }

    double diff = arma::norm(x_custom - x_petsc_arma, "inf");

    std::cout << "[GMRES Comparison]\n";
    std::cout << "Custom GMRES time: " << time_custom << " s\n";
    std::cout << "PETSc GMRES time:  " << time_petsc << " s, iterations: " << its << "\n";
    std::cout << "Max difference:    " << diff << "\n";

    VecDestroy(&x_petsc);
    VecDestroy(&b_petsc);
    MatDestroy(&A_petsc);
    KSPDestroy(&ksp);
    PetscFinalize();

    REQUIRE(diff < 5 * tol);

}
