#include "catch.hpp"
#include "SecondOrderSimulator.hpp"
#include "SolverStatus.hpp"
#include <gnuplot-iostream.h>
#include <iomanip>
#include <iostream>

TEST_CASE("SecondOrderSimulator matches analytical solution", "[solve]") {
    // --- Problem setup ---
    const int    M  = 64;
    const double L  = 1.0;
    const int    nP = 10;
    SecondOrderSimulator sim(M, L, nP);

    const arma::vec& zRef = sim.getZRef();

    arma::vec u;
    SolverStatus status;
    sim.solvePrimal(zRef, 1e-10, u, status);

    const arma::vec& x = sim.getGrid();
    arma::vec uExact(x.n_elem);
    for (arma::uword i = 0; i < x.n_elem; ++i)
        uExact(i) = sim.analyticalSolution(zRef, x(i));

    double diffNorm = arma::norm(u - uExact, "inf");
    std::cout << status << std::endl;
    std::cout << "Infinity norm difference: " << std::scientific << diffNorm << std::endl;

    // Print first 10 values
    std::cout << "\nFirst 10 values (scientific format):\n";
    std::cout << std::setw(15) << "x"
              << std::setw(20) << "u (numeric)"
              << std::setw(20) << "uExact (analytical)"
              << std::setw(20) << "abs diff" << '\n';
    for (arma::uword i = 0; i < std::min<arma::uword>(10, x.n_elem); ++i) {
        std::cout << std::scientific
                  << std::setw(15) << x(i)
                  << std::setw(20) << u(i)
                  << std::setw(20) << uExact(i)
                  << std::setw(20) << std::abs(u(i) - uExact(i))
                  << '\n';
    }

    // Plot using gnuplot-iostream
    std::vector<std::pair<double, double>> data_u, data_uExact;
    for (arma::uword i = 0; i < x.n_elem; ++i) {
        data_u.emplace_back(x(i), u(i));
        data_uExact.emplace_back(x(i), uExact(i));
    }

    Gnuplot gp;
    gp << "set title 'Numerical vs Analytical Solution'\n";
    gp << "set xlabel 'x'\n";
    gp << "set ylabel 'u(x)'\n";
    gp << "set grid\n";
    gp << "plot '-' with linespoints title 'u (Numerical)', "
          "'-' with linespoints title 'uExact (Analytical)'\n";
    gp.send1d(data_u);
    gp.send1d(data_uExact);

    // === Adaptive tolerance based on mesh ===
    const double h   = L / (M + 1.0);
    const double tol = h * h;  // conservative 2nd-order scaling

    REQUIRE(status.getIsConverged());
    REQUIRE(diffNorm < tol);
}

#include "catch.hpp"
#include "SecondOrderSimulator.hpp"
#include <iostream>

TEST_CASE("solvePrimal handles problematic z vectors", "[solve][bad_z]") {
    const int M  = 32;
    const double L = 1.0;
    const int nP = 10;
    SecondOrderSimulator sim(M, L, nP);

    arma::vec u;
    SolverStatus status;

    // === z(0) ≈ 0: Division by zero in a ===
    arma::vec z0 = arma::vec(8, arma::fill::ones);
    z0(0) = 1e-14;
    z0(6) = 0.0;
    z0(7) = 0.0;

    std::cout << "\nTest 1: z(0) near zero → a ≈ 0\n";
    sim.solvePrimal(z0, 1e-10, u, status);
    std::cout << status << "Solution size: " << u.n_elem << "\n";

    // === z(2) ≈ 0: Division by zero in c and RHS ===
    arma::vec z2 = arma::vec(8, arma::fill::ones);
    z2(2) = 1e-14;
    z2(6) = 0.0;
    z2(7) = 0.0;

    std::cout << "\nTest 2: z(2) near zero → c ≈ 0\n";
    sim.solvePrimal(z2, 1e-10, u, status);
    std::cout << status << "Solution size: " << u.n_elem << "\n";

    // === Discriminant < 0: z(1)^2 < 4*z(0)*z(2) ===
    arma::vec z3 = arma::vec(8, arma::fill::zeros);
    z3(0) = 1.0;
    z3(1) = 1.0;
    z3(2) = 1.0;  // Discriminant = 1^2 - 4*1*1 = -3 < 0 → complex in analytical
    z3(3) = 0.0; z3(4) = 0.0; z3(5) = 1.0;  // For RHS
    z3(6) = 0.0; z3(7) = 0.0;

    std::cout << "\nTest 3: Discriminant < 0 (analytical fails)\n";
    sim.solvePrimal(z3, 1e-10, u, status);
    std::cout << status << "Solution size: " << u.n_elem << "\n";

    // === z(1) very large → unstable convection term ===
    arma::vec z4 = arma::vec(8, arma::fill::ones);
    z4(1) = 1e6;
    z4(6) = 0.0; z4(7) = 0.0;

    std::cout << "\nTest 4: z(1) very large → strong convection\n";
    sim.solvePrimal(z4, 1e-10, u, status);
    std::cout << status << "Solution size: " << u.n_elem << "\n";
}

TEST_CASE("SecondOrderSimulator shows second-order convergence under mesh refinement", "[convergence]") {
    const double L  = 1.0;
    const int    nP = 10;
    const arma::vec zRef = arma::vec{1, -3, 1, 1, 1, -5, 0, 0};  // fixed z
    const double tolBase = 1e-10;

    std::vector<int> M_list     = {16, 32, 64, 128};
    std::vector<double> h_list;
    std::vector<double> err_list;

    for (int M : M_list) {
        SecondOrderSimulator sim(M, L, nP);
        arma::vec u;
        SolverStatus status;
        sim.solvePrimal(zRef, tolBase, u, status);

        arma::vec x = sim.getGrid();
        arma::vec uExact(x.n_elem);
        for (arma::uword i = 0; i < x.n_elem; ++i)
            uExact(i) = sim.analyticalSolution(zRef, x(i));

        double h = L / (M + 1);
        double diffNorm = arma::norm(u - uExact, "inf");

        h_list.push_back(h);
        err_list.push_back(diffNorm);

        std::cout << std::fixed << std::setprecision(2)
                  << "M = " << std::setw(4) << M
                  << " | h = " << std::scientific << h
                  << " | error = " << diffNorm << '\n';

        REQUIRE(status.getIsConverged());
    }

    // --- Estimate convergence rates ---
    std::cout << "\nEstimated convergence rates:\n";
    for (std::size_t i = 1; i < err_list.size(); ++i) {
        double rate = std::log(err_list[i - 1] / err_list[i]) / std::log(h_list[i - 1] / h_list[i]);
        std::cout << "  h = " << std::scientific << h_list[i]
                  << " → rate ≈ " << std::fixed << std::setprecision(4) << rate << '\n';

        REQUIRE(rate > 1.5);  // Expect near second-order
    }

    // --- Plot log-log error vs h ---
    Gnuplot gp;
    std::vector<std::pair<double, double>> points;
    for (std::size_t i = 0; i < h_list.size(); ++i)
        points.emplace_back(std::log10(h_list[i]), std::log10(err_list[i]));

    gp << "set title 'Log-Log Error vs Mesh Size'\n";
    gp << "set xlabel 'log10(h)'\n";
    gp << "set ylabel 'log10(Error)'\n";
    gp << "set grid\n";
    gp << "plot '-' with linespoints title '||u - u_exact||_inf'\n";
    gp.send1d(points);
}

TEST_CASE("Adjoint gradient vs. Finite Differences", "[1d_adjoint]") {
    // --- Common setup ---
    const double L         = 1.0;
    const int    M         = 64;
    const int    nP        = 10;
    const double solverTol = 1e-9;
    const double eps       = 1e-6;
    const double tol       = 5e-6;

    SecondOrderSimulator simulator(M, L, nP);
    arma::vec z = simulator.getZRef();  // or use a custom z if preferred

    arma::vec u;
    SolverStatus status;
    simulator.solvePrimal(z, solverTol, u, status);
    REQUIRE(status.getIsConverged());

    arma::vec dFdz_adj;
    simulator.solveAdjointDirect(z, u, dFdz_adj);

    SECTION("Full gradient via canonical FD") {
        arma::vec dFdz_fd;
        simulator.computeFiniteDifferenceGradient(z, eps, solverTol, dFdz_fd);

        for (arma::uword i = 0; i < z.n_elem; ++i) {
            INFO("Index " << i
                 << ": FD = " << std::setw(18) << dFdz_fd(i)
                 << ", adjoint = " << std::setw(18) << dFdz_adj(i)
                 << ", diff = " << std::abs(dFdz_fd(i) - dFdz_adj(i)));
            REQUIRE(dFdz_fd(i) == Approx(dFdz_adj(i)).margin(tol));
        }

        double diffNorm = arma::norm(dFdz_fd - dFdz_adj, "inf");
        REQUIRE(diffNorm < tol);
    }

    SECTION("Directional derivative") {
        arma::vec p_dir = arma::randn<arma::vec>(z.n_elem);
        p_dir /= arma::norm(p_dir);  // Normalize direction

        arma::vec fd_dir(1);
        simulator.computeFiniteDifferenceGradient(z, eps, solverTol, fd_dir, &p_dir);

        double adj_dir = arma::dot(dFdz_adj, p_dir);

        INFO("Directional FD = " << fd_dir(0));
        INFO("Adjoint dot p  = " << adj_dir);

        REQUIRE(fd_dir(0) == Approx(adj_dir).margin(tol));
    }
}

TEST_CASE("SecondOrderSimulator tridiagonalSolver matches Armadillo solve", "[tridiag]") {
    const int M = 32;       // Number of interior points
    const double tol = 1e-10;

    SecondOrderSimulator sim(M, 1.0, 5);  // nP = 5, L = 1.0 (arbitrary)
    

    // Random coefficients for diagonals
    double aBar = 2.0;
    double bBar = -5.0;
    double cBar = 2.0;

    // Generate random RHS (size M)
    arma::vec dBar = arma::randu<arma::vec>(M);

    // Solve with tridiagonalSolver
    arma::vec solCustom;
    double finalResNorm = 0.0;
    sim.tridiagonalSolver(aBar, bBar, cBar, dBar, tol, solCustom, finalResNorm);

    // Now build full matrix A for the same tridiagonal system (size M x M)
    arma::mat A = arma::zeros<arma::mat>(M, M);
    for (int i = 0; i < M; ++i) {
        if (i > 0)
            A(i, i - 1) = aBar;  // Lower diagonal
        A(i, i) = bBar;          // Main diagonal
        if (i < M - 1)
            A(i, i + 1) = cBar;  // Upper diagonal
    }


    // Solve using Armadillo's solver
    arma::vec solArma = arma::solve(A, dBar);

    // Extract the interior points from solCustom (removing the zero-padding at boundaries)
    arma::vec solCustomInterior = solCustom.subvec(1, M);

    // Check norm of the difference
    double diffNorm = arma::norm(solCustomInterior - solArma, "inf");
    INFO("Infinity norm difference: " << std::scientific << diffNorm);
    INFO("Final residual norm (custom solver): " << finalResNorm);

    REQUIRE(diffNorm < 1e-8);
}

TEST_CASE("SecondOrderSimulator tridiagonalSolver reuses internal vectors correctly (full vector)", "[tridiag][warmstart]") {
    const int M = 8;
    const double tol = 1e-10;

    SecondOrderSimulator sim(M, 1.0, 3);  // nP arbitrary

    double aBar = 1.0;
    double bBar = -4.0;
    double cBar = 1.0;

    arma::vec dBar = arma::randu<arma::vec>(M);

    arma::vec sol1;
    double resNorm1 = 0.0;

    sim.tridiagonalSolver(aBar, bBar, cBar, dBar, tol, sol1, resNorm1);

    std::cout << "\nFirst solve full solution:\n" << sol1.t();
    std::cout << "First residual norm: " << resNorm1 << "\n";

    arma::vec sol2;
    double resNorm2 = 0.0;

    sim.tridiagonalSolver(aBar, bBar, cBar, dBar, tol, sol2, resNorm2);

    std::cout << "\nSecond solve full solution:\n" << sol2.t();
    std::cout << "Second residual norm: " << resNorm2 << "\n";

    REQUIRE(resNorm1 < tol);
    REQUIRE(resNorm2 < tol);
    REQUIRE(arma::approx_equal(sol1, sol2, "absdiff", 1e-12));
}

TEST_CASE("SecondOrderSimulator adjoint direct vs iterative", "[adjoint][compare]") {
    // === Problem setup ===
    const int    M         = 16;
    const double L         = 1.0;
    const int    nP        = 10;
    const double solverTol = 1e-9;
    const double adjTol    = 1e-10;  // Tolerance for adjoint iterative solver
    const double tol       = 1e-8;   // Tolerance for comparing gradients

    SecondOrderSimulator sim(M, L, nP);

    // Use zRef to ensure analytical solution is valid
    const arma::vec z = sim.getZRef();

    arma::vec u;
    SolverStatus status;
    sim.solvePrimal(z, solverTol, u, status);

    REQUIRE(status.getIsConverged());

    // === Adjoint via Direct method ===
    arma::vec dFdz_direct;
    sim.solveAdjointDirect(z, u, dFdz_direct);

    // === Adjoint via Iterative method ===
    arma::vec dFdz_iterative;
    double adjRes = 0.0;
    sim.solveAdjointIterative(z, u, adjTol, dFdz_iterative, adjRes);

    // === Comparison ===
    double diffNorm = arma::norm(dFdz_direct - dFdz_iterative, "inf");
    std::cout << "Infinity norm difference between direct and iterative adjoint: "
              << std::scientific << diffNorm << '\n';
    std::cout << "Adjoint iterative final residual: " << std::scientific << adjRes << '\n';

    for (arma::uword i = 0; i < z.n_elem; ++i) {
        INFO("Index " << i
             << ": Direct = " << dFdz_direct(i)
             << ", Iterative = " << dFdz_iterative(i)
             << ", Diff = " << std::abs(dFdz_direct(i) - dFdz_iterative(i)));
        REQUIRE(dFdz_direct(i) == Approx(dFdz_iterative(i)).margin(tol));
    }

    REQUIRE(diffNorm < tol);
}
