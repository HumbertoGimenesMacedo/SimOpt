// test_solvePrimal.cpp
#include "catch.hpp"
#include "LaplaceSimulator.hpp"
#include "SolverStatus.hpp"
#include <armadillo>

TEST_CASE("LaplaceSimulator::solvePrimal matches analytical solution for quadratic boundary", "[solvePrimal]") {
    // === Problem setup ===
    int M = 256;
    double L = 1.0;
    int p = 2;          // degree of boundary polynomial
    int P = M + 2;
    double h = L / (M + 1);
    double tol = 1e-8;

    // allow ~5*h^2 relative error
    const double safetyFactor = 5.0;
    double relTol = safetyFactor * h * h;

    // z = [0, 1, -1] → φ(y)=y(1−y) on x=1 boundary
    arma::vec z = {0.0, 1.0, -1.0};

    // construct simulator (calls initialize internally)
    LaplaceSimulator sim(L, M, p);

    arma::mat uNum;
    SolverStatus status;

    // run the primal solver
    sim.solvePrimal(z, tol, uNum, status);

    // solver must have converged successfully
    REQUIRE(status.getIsConverged());
    REQUIRE(status.getValidSolution());

    // === sample all grid points in column-major order ===
    arma::mat pts(2, P * P);
    for (int col = 0; col < P; ++col) {
        for (int row = 0; row < P; ++row) {
            int idx = col * P + row;
            pts(0, idx) = col * h;  // x-coordinate
            pts(1, idx) = row * h;  // y-coordinate
        }
    }

    // evaluate analytical solution φ(y)=y(1−y)
    arma::vec uExact = sim.analyticalSolution(pts);
    arma::vec uVec   = arma::vectorise(uNum);

    // compute infinity-norm errors
    double absErr = arma::norm(uVec - uExact, "inf");
    double relErr = absErr / arma::norm(uExact, "inf");

    INFO("M=" << M << " h=" << h << " relTol=" << relTol);
    INFO("absErr=" << absErr << " relErr=" << relErr);

    REQUIRE(relErr < relTol);
}



TEST_CASE("SolverStatus: integration with LaplaceSimulator and persistence", "[SolverStatus][integration]") {
    // Simulation parameters
    double L = 1.0;
    int M = 128;
    int p = 2;
    double tol = 1e-8;

    // Ensure outputs directory exists
    std::filesystem::create_directories("outputs");

    // Construct simulator
    LaplaceSimulator sim(L, M, p);

    // Boundary coefficients z = [0, 1, -1]
    arma::vec z = arma::zeros<arma::vec>(p + 1);
    z(1) = 1.0;
    z(2) = -1.0;

    // Run solver to populate status
    arma::mat u;
    SolverStatus status;
    sim.solvePrimal(z, tol, u, status);

    // Basic status checks
    REQUIRE(status.getValidSolution());
    REQUIRE(status.getIsConverged());
    REQUIRE(status.getNumIterations() > 0);
    // History should reflect HISTORY flag
    if (status.getIsHistoryEnabled()) {
        REQUIRE(!status.getResidualHistory().empty());
    } else {
        REQUIRE(status.getResidualHistory().empty());
    }

    // --- JSON export ---
    std::filesystem::path jsonPath = "outputs/temp_status.json";
    REQUIRE_NOTHROW(status.saveToJson(jsonPath));

    // Verify raw JSON contains correct field names
    std::ifstream jsonFile(jsonPath);
    REQUIRE(jsonFile.is_open());
    std::string jsonText((std::istreambuf_iterator<char>(jsonFile)), std::istreambuf_iterator<char>());
    jsonFile.close();
    REQUIRE(jsonText.find("\"validSolution\"") != std::string::npos);
    REQUIRE(jsonText.find("\"isConverged\"") != std::string::npos);
    REQUIRE(jsonText.find("\"numIterations\"") != std::string::npos);
    REQUIRE(jsonText.find("\"finalResidualNorm\"") != std::string::npos);
    REQUIRE(jsonText.find("\"solveTime\"") != std::string::npos);
    REQUIRE(jsonText.find("\"residualHistory\"") != std::string::npos);
    REQUIRE(jsonText.find("\"isHistoryEnabled\"") != std::string::npos);
    REQUIRE(jsonText.find("\"stopReason\"") != std::string::npos);

    // JSON round-trip load & compare
    SolverStatus loadedJson;
    REQUIRE_NOTHROW(loadedJson = SolverStatus::loadFromJson(jsonPath));
    REQUIRE(loadedJson == status);
  //  std::filesystem::remove(jsonPath);

    // --- CSV persistence and reload via loadResidualHistoryFromCsv ---
    std::filesystem::path csvPath = "outputs/temp_status.csv";
    REQUIRE_NOTHROW(status.saveResidualHistoryToCsv(csvPath));

    SolverStatus csvLoaded;
    if (status.getIsHistoryEnabled()) {
        REQUIRE_NOTHROW(csvLoaded.loadResidualHistoryFromCsv(csvPath));
        const auto& reloaded = csvLoaded.getResidualHistory();
        const auto& original = status.getResidualHistory();
        REQUIRE(reloaded.size() == original.size());
        for (size_t i = 0; i < original.size(); ++i) {
            REQUIRE(reloaded[i] == Approx(original[i]).epsilon(1e-12));
        }
    } else {
        REQUIRE_THROWS_AS(csvLoaded.loadResidualHistoryFromCsv(csvPath), std::runtime_error);
    }
   // std::filesystem::remove(csvPath);

    // --- operator<< formatting ---
    std::ostringstream oss;
    oss << loadedJson;
    std::string output = oss.str();

    REQUIRE(output.find("Valid Solution") != std::string::npos);
    REQUIRE(output.find(loadedJson.getValidSolution() ? "Yes" : "No") != std::string::npos);
    REQUIRE(output.find("Stop Reason") != std::string::npos);
    REQUIRE(output.find(SolverStatus::stopReasonToString(loadedJson.getStopReason())) != std::string::npos);
    REQUIRE(output.find("Iterations") != std::string::npos);
    REQUIRE(output.find("Final Residual Norm") != std::string::npos);
}

TEST_CASE("Compare iterativeAdjoint with exact adjoint", "[gradient][adjoint]") {
    // === [1] Setup ===
    double L = 1.0;
    int M = 128;
    int p = 8;
    arma::vec z0 = 2.0 * arma::randu(p + 1) - 1.0;

    LaplaceSimulator simulator(L, M, p);
    arma::mat u;
    SolverStatus status;
    double tauR = 1e-9;
    double tauPsi = 1e-2;

    simulator.solvePrimal(z0, tauR, u, status);
    REQUIRE(status.getIsConverged());  // Correct accessor

    arma::vec dFdz_exact, dFdz_iterative;
    double adjointResidual = -1.0;

    // === [2] Exact adjoint ===
    simulator.setAdjointMethod(AdjointMethod::DIRECT);
    auto t0 = std::chrono::high_resolution_clock::now();
    simulator.solveAdjoint(u, 0.0, dFdz_exact, adjointResidual);  // residual ignored
    auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_exact = t1 - t0;

    // === [3] Iterative adjoint ===
    simulator.setAdjointMethod(AdjointMethod::ITERATIVE);
    auto t2 = std::chrono::high_resolution_clock::now();
    simulator.solveAdjoint(u, tauPsi, dFdz_iterative, adjointResidual);
    auto t3 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_iterative = t3 - t2;

    // === [4] Print summary ===
    double diffNorm = arma::norm(dFdz_iterative - dFdz_exact, "inf");
    INFO("Infinity norm of difference = " << diffNorm);
    INFO("adjointResidual = " << adjointResidual);
    INFO("Time (exact adjoint):     " << elapsed_exact.count() << " s");
    INFO("Time (iterative adjoint): " << elapsed_iterative.count() << " s");

    // === [5] Check ===
    REQUIRE(diffNorm <= 5 * tauPsi);
    REQUIRE(adjointResidual <= tauPsi);
}

TEST_CASE("Adjoint gradient vs. Finite Differences", "[gradient][fd]") {
    // --- Common setup ---
    const double L         = 1.0;
    const int    M         = 64;
    const int    p         = 2;
    const double solverTol = 1e-9;
    const double eps       = 1e-6;
    const double tol       = 5e-6;

    arma::vec z(p + 1);
    z(0) = 3.0;
    z(1) = 1.0;
    z(2) = -1.0;

    LaplaceSimulator simulator(L, M, p, AdjointMethod::DIRECT);

    arma::mat u;
    SolverStatus status;
    simulator.solvePrimal(z, solverTol, u, status);

    arma::vec dFdz_adj;
    double unused = 0.0;
    simulator.solveAdjoint(u, 0.0, dFdz_adj, unused);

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
        p_dir /= arma::norm(p_dir);  // Normalize

        arma::vec fd_dir(1);
        simulator.computeFiniteDifferenceGradient(z, eps, solverTol, fd_dir, &p_dir);

        double adj_dir = arma::dot(dFdz_adj, p_dir);

        INFO("Directional FD = " << fd_dir(0));
        INFO("Adjoint dot p  = " << adj_dir);

        REQUIRE(fd_dir(0) == Approx(adj_dir).margin(tol));
    }
}