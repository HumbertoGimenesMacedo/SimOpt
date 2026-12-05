#include "catch.hpp"
#include "gnuplot-iostream.h"
#include "LinearAlgebra.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"
#include "InexactBFGSOptimizer.hpp"
#include "InexactGradientOptimizer.hpp"
#include "SecondOrderSimulator.hpp"
#include "ExactGradientOptimizer.hpp"
#include "OutputManager.hpp"
#include "LaplaceSimulator.hpp"


TEST_CASE("Video generation for SecondOrderSimulator", "[ode_video]") {
    const int M    = 32;
    const double L = 1.0;
    const int nP   = 12;

    // Simulator and initial design
    SecondOrderSimulator sim(M, L, nP);
    arma::vec z0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};
    const double stepSize = 1.15 / nP;
    OptSettings settings(z0, stepSize);
    settings.setGradTol(1e-6);

    // Optimizer
    InexactBFGSOptimizer<arma::vec> optimizer(sim, settings);
    optimizer.setPrimalToleranceDecay(DecayFunctions::logLogDecay(1e5));
    optimizer.setAdjointToleranceDecay(DecayFunctions::logDecay(1.0));

    // Status and OutputManager
    OptStatus status;
    OutputManager output("outputs/", "video_generation_test");
    output.registerObject(OutputRole::Input, std::make_shared<OptSettings>(settings));

    // Run optimization
    optimizer.optimize(status);
    output.registerObject(OutputRole::Output, std::make_shared<OptStatus>(status));

    // Save output and generate video
    output.saveAll();
    output.generateVideo(sim, "optimization_video", /* targetDurationSeconds = */ 30);

    // Basic check
    REQUIRE(status.getIsOptConverged());
    REQUIRE(status.getDesignHistory().size() > 10);  // Should have meaningful history
}


TEST_CASE("Inexact BFGS on SecondOrderSimulator converges", "[second_order]") {
    const int M    = 32;
    const double L = 1.0;
    const int nP   = 12;


    // Create simulator
    SecondOrderSimulator sim(M, L, nP);

    // Initial random design in [-5, 5]
    arma::vec z0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};
    //arma::vec z0 = arma::vec{1, -3, -4, 1, 1, 5, 0, 0} + 1e-2;
   // arma::vec z0 = 5 * arma::randu<arma::vec>(8) - 5;
    // Optimization settings: z0 and step size
    const double stepSize =1.15/nP;
    std::cout << stepSize << std::endl;
   // return;
    OptSettings settings(z0, stepSize);
    settings.setGradTol(1e-6);
   // settings.setTauPsiInit(1e-4);
    //primalToleranceDecay  = DecayFunctions::logLogDecay(1e5); // Lapla
     // adjointToleranceDecay = DecayFunctions::logDecay(1.0);// Lapla

    // Optimizer
    InexactBFGSOptimizer<arma::vec> optimizer(sim, settings);
   optimizer.setPrimalToleranceDecay(DecayFunctions::logLogDecay(1e5));
   optimizer.setAdjointToleranceDecay(DecayFunctions::logDecay(1e-3));
   //optimizer.setAdjointToleranceDecay(DecayFunctions::cosineDecay(1.0, 100, 1e-4));
   //;
    OptStatus status;

    // Output manager and registration
    OutputManager output("outputs/", "second_order_bfgs_test");
    output.registerObject(OutputRole::Input,  std::make_shared<OptSettings>(settings));
    

    // Optimization
    optimizer.optimize(status);

    output.registerObject(OutputRole::Output, std::make_shared<OptStatus>(status));
    // Save results
    output.saveAll();
    output.generatePlotInfo();
    output.runPostProcessing();
    output.generateMarkdownReport();
    
    std::cout << status << "\n";
    status.getOptVector().print("z* = ");

    REQUIRE(status.getIsOptConverged());
    REQUIRE(status.getOptGradNorm() < settings.getGradTol());
}

TEST_CASE("SecondOrderSimulator: Inexact BFGS optimize and plot against reference", "[reference]") {
    const int M = 64;
    const double L = 1.0;
    const int nP = 12;

    SecondOrderSimulator sim(M, L, nP);

    arma::vec z0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};
    const double stepSize = 1.15 / nP;


    double tauR = 1e-8;

    OptSettings settings(z0, stepSize);
    settings.setGradTol(1e-6); 
    settings.setTauRInit(1e-4);

    InexactBFGSOptimizer<arma::vec> optimizer(sim, settings);
    optimizer.setPrimalToleranceDecay(DecayFunctions::logLogDecay(1e5));
    optimizer.setAdjointToleranceDecay(DecayFunctions::logDecay(1e-4));

    OutputManager output("outputs/", "second_order_bfgs_test");
    output.registerObject(OutputRole::Input,  std::make_shared<OptSettings>(settings));

    OptStatus status;

    optimizer.optimize(status);

    output.registerObject(OutputRole::Output, std::make_shared<OptStatus>(status));
    output.saveAll();
    output.generatePlotInfo();
    output.runPostProcessing();
    output.generateMarkdownReport();

    arma::vec zOpt = status.getOptVector();

    arma::vec uOpt;
    SolverStatus solverStatus;
    sim.solvePrimal(zOpt, tauR, uOpt, solverStatus);
    sim.plotComparison(uOpt, output.getTimestampedFolder(), "comp", Utils::PlotFormat::PNG, true);
}

TEST_CASE("Inexact BFGS on LaplaceSimulator converges", "[laplace]") {
    int M    = 16;
    double L = 1.0;
    int p    = 2;  // Polynomial degree on boundary condition

    // Create simulator
    LaplaceSimulator sim(L, M, p);

    // Initial random design in [-5, 5]
    arma::vec z0 = 5 * arma::randu<arma::vec>(p + 1) - 5;  // z0 sized to match degree p

    // Optimization settings: step size = 1.0 / (4 * (M + 1))
    const double stepSize = 3.0 / (4.0 * (M + 1));
    OptSettings settings(z0, stepSize);

    // Optimizer
    InexactBFGSOptimizer<arma::mat> optimizer(sim, settings);
    optimizer.setPrimalToleranceDecay(DecayFunctions::logLogDecay(1e5));
    //optimizer.setAdjointToleranceDecay(DecayFunctions::logDecay(1e-5));

    OptStatus status;

    // Output manager
    OutputManager output("outputs/", "laplace_bfgs_test");
    output.registerObject(OutputRole::Input,  std::make_shared<OptSettings>(settings));

    // Run optimization
    optimizer.optimize(status);

    output.registerObject(OutputRole::Output, std::make_shared<OptStatus>(status));

    std::cout << status << "\n";
    status.getOptVector().print("z* = ");

    REQUIRE(status.getIsOptConverged());
    REQUIRE(status.getOptGradNorm() < settings.getGradTol());
    
}

TEST_CASE("LaplaceSimulator: Inexact BFGS optimize and plot against reference", "[laplace_plot]") {
    const int M = 16;
    const double L = 1.0;
    const int p = 2;

    LaplaceSimulator sim(L, M, p);

    arma::vec z0 = {0.8, -1.0, 2.5};  // Size = p + 1

    const double stepSize = 3.5 / (4.0 * (M + 1));  // Slightly reduced for stability
    OptSettings settings(z0, stepSize);
   // settings.setMaxIters(100);
    settings.setGradTol(1e-6);

    InexactBFGSOptimizer<arma::mat> optimizer(sim, settings);
    optimizer.setPrimalToleranceDecay(DecayFunctions::logLogDecay(1e5));
    optimizer.setAdjointToleranceDecay(DecayFunctions::logDecay(1.0));

    OptStatus status;

    OutputManager output("outputs/", "laplace_bfgs_plot_test");
    output.registerObject(OutputRole::Input, std::make_shared<OptSettings>(settings));

    optimizer.optimize(status);

    output.registerObject(OutputRole::Output, std::make_shared<OptStatus>(status));
    output.saveAll();
    output.generatePlotInfo();
    output.runPostProcessing();
    output.generateMarkdownReport();

    REQUIRE(status.getIsOptConverged());
    REQUIRE(status.getOptGradNorm() < settings.getGradTol());

    // Solve primal system with optimal z
    arma::vec zOpt = status.getOptVector();
    arma::mat uOpt;
    SolverStatus solverStatus;
    sim.solvePrimal(zOpt, 1e-8, uOpt, solverStatus);

    // Plot comparison
    sim.plotComparison(uOpt, output.getTimestampedFolder(),"comparison", Utils::PlotFormat::PNG, true);
}

TEST_CASE("Generate MKV from Laplace optimization", "[laplace][video]") {
    const int M = 16;
    const double L = 1.0;
    const int p = 2;

    // === [1] Create simulator and initial design ===
    LaplaceSimulator sim(L, M, p);
    arma::vec z0 = {0.8, -1.0, 2.5};  // Size = p + 1

    // === [2] Setup optimization parameters ===
    const double stepSize = 3.5 / (4.0 * (M + 1));  // Slightly reduced for stability
    OptSettings settings(z0, stepSize);
    settings.setGradTol(1e-6);  // Only this is set explicitly

    // === [3] Create optimizer and output manager ===
    InexactBFGSOptimizer<arma::mat> optimizer(sim, settings);
    OptStatus status;

    OutputManager output("outputs", "laplace_bfgs_plot_test");
    output.registerObject(OutputRole::Input, std::make_shared<OptSettings>(settings));

    // === [4] Run optimization ===
    optimizer.optimize(status);

    // === [5] Register results and generate video ===
    output.registerObject(OutputRole::Output, std::make_shared<OptStatus>(status));
    output.generateVideo(sim, "laplace_optimization", 30);  // 6 seconds target duration
}

TEST_CASE("Plot Analytical Solution: zRef vs optZ", "[plot]") {
    const int M  = 100;
    const double L = 1.0;
    const int nP = 20;

    SecondOrderSimulator sim(M, L, nP);

    const arma::vec& zRef = sim.getZRef();
   // arma::vec optZ = {1.0000, -5.3152, -1.8755, 2.1369, -3.2019, -1.9936, 0.0023, -0.0027};
/*arma::vec optZ = {
   1.0000,
  -8.3527,
   5.1360,
   2.0703,
  -3.6514,
  -2.3307,
  -0.0022,
  -0.0162};*/
  arma::vec optZ = {
     1.0000,
   -0.7833,
  -13.7426,
    0.3072,
    3.0358,
    8.4881,
    0.0004,
   -0.0004

};


    const arma::vec& xGrid = sim.getGrid();
    arma::vec uRef(xGrid.n_elem), uOpt(xGrid.n_elem);

    for (arma::uword i = 0; i < xGrid.n_elem; ++i) {
        uRef(i) = sim.analyticalSolution(zRef, xGrid(i));
        uOpt(i) = sim.analyticalSolution(optZ, xGrid(i));
    }

    // === Prepare data for plotting ===
    std::vector<std::tuple<double, double, double>> plotData;
    for (arma::uword i = 0; i < xGrid.n_elem; ++i) {
        plotData.emplace_back(xGrid(i), uRef(i), uOpt(i));
    }

    // === Plot using gnuplot-iostream ===
    Gnuplot gp;
    gp << "set title 'Analytical Solution: zRef vs optZ'\n";
    gp << "set xlabel 'x'\n";
    gp << "set ylabel 'u(x)'\n";
    gp << "set grid\n";
    gp << "plot '-' using 1:2 with lines title 'uRef (zRef)', "
          "'-' using 1:3 with lines title 'uOpt (optZ)'\n";
    gp.send1d(plotData);
    gp.send1d(plotData);

    // Output confirmation
    std::cout << "\nPlotted analytical solution for zRef and optZ.\n";
}

TEST_CASE("SecondOrderSimulator solvePrimal with custom z", "[solve_plot]") {
  const int M    = 16;
    const double L = 1.0;
    const int nP   = 8;
    double solverTol =1e-8;
    // Create simulator
    SecondOrderSimulator sim(M, L, nP);

    // Initial random design in [-5, 5]
    arma::vec z0 = 2 * arma::randu<arma::vec>(8) - 2;

   // arma::vec z = {-0.0464, -1.5886, -0.5330, 0.0048, -1.8824, -1.1250, -1.5864, -1.6065};
   /* arma::vec z = { 0.0305,
  -1.6260,
  -0.5864,
   0.0680,
  -1.8471,
  -1.1028,
  -1.6041,
  -1.3387
};*/
//arma::vec z = { -0.0404340010176235, -1.5906555986443722, -0.5862774411111442 ,0.0303990062416238 ,-1.8667870930292727, -1.1120703529869871, -1.5866341352964703, -1.4995040233825625 };
//arma::vec z = { 0.0235830303305919, -1.4795820429320299, -0.4541928490339221 ,-0.0428997670827831, -1.9191870658781414 ,-1.1588398456661426, -1.5056199839721065 ,-1.7531092880326073 };
//  arma::vec z = {-0.1053642289830067, -4.2884063999867932, -1.1754588915516260 ,-0.0986428675187633, -4.7928488966272100, -2.8920853316606752, -4.0047616530385257 ,-4.0506568756263954 ,
 //};
 arma::vec z = { -0.0913308091015049, -4.3024428907066081, -1.1759998779373240, -0.0900981075860406, -4.7876010032039877, -2.8881389207624575, -3.9866675565286873, -4.0052979623187186 };
z.print("z = ");
    arma::vec u;
    SolverStatus status;
    sim.solvePrimal(z, solverTol, u, status);

    std::cout << status << "\n";
    u.print("u = ");
    REQUIRE(status.getIsConverged());
   

    

    const arma::vec& xGrid = sim.getGrid();

    // === Plot primal solution ===
    std::vector<std::pair<double, double>> plotData;
    for (arma::uword i = 0; i < xGrid.n_elem; ++i) {
        plotData.emplace_back(xGrid(i), u(i));
    }

    Gnuplot gp;
    gp << "set title 'SecondOrderSimulator: Primal Solution for custom z'\n";
    gp << "set xlabel 'x'\n";
    gp << "set ylabel 'u(x)'\n";
    gp << "set grid\n";
    gp << "plot '-' using 1:2 with lines title 'u (primal)'\n";
    gp.send1d(plotData);

    std::cout << "\nPlotted primal solution for provided z.\n";
}

TEST_CASE("SecondOrderSimulator tridiagonalSolver with specific z", "[trid]") {
    const int M = 16;
    const double L = 1.0;
    const int nP = 8;
    SecondOrderSimulator sim(M, L, nP);

    //arma::vec z = {-0.0464, -1.5886, -0.5330, 0.0048, -1.8824, -1.1250, -1.5864, -1.6065};
/*
   arma::vec z = {
  -0.0404,
  -1.5907,
  -0.5863,
   0.0304,
  -1.8668,
  -1.1121,
  -1.5866,
  -1.4995};*/

  //arma::vec z =  {0.3205725897508740, -2.9865770870988251, 3.9538752200563776, 3.0705025931698011, 1.7810635089054461, -4.9828824928965219 ,0.2559330146197286 ,0.2711473261713117 };

 arma::vec z =  { -0.0875201831161396, -4.3322672339247887, -1.2116495756016998 ,-0.0661442176952287, -4.7786955259204555, -2.8860400328624838, -4.0120726661238457 ,-4.0881839893806458 };


    // Manually compute finite difference coefficients
    const double dx = L / (M + 1);
    const double invDxSquare = 1.0 / (dx * dx);
    const double inv2Dx = 1.0 / (2.0 * dx);

    const double a = z(0) * invDxSquare;
    const double b = z(1) * inv2Dx;
    const double c = z(2);

    const double aBar = a - b;
    const double bBar = c - 2.0 * a;
    const double cBar = a + b;

    std::cout << "aBar: " << aBar << ", bBar: " << bBar << ", cBar: " << cBar << '\n';

    // Right-hand side
    arma::vec dBar = arma::randu<arma::vec>(M);

    arma::vec sol;
    double residualNorm = 0.0;

    sim.tridiagonalSolver(aBar, bBar, cBar, dBar, 1e-7, sol, residualNorm);

    // Print entire sol vector (including boundary zeros)
    std::cout << "Full solution (with zero boundaries):\n" << sol.t() << "\n";
    std::cout << "Final residual norm: " << residualNorm << "\n";

    REQUIRE(residualNorm < 1e-7);
}


TEST_CASE("primalSystemProduct matches explicit tridiagonal matrix product", "[primalSystemProduct]") {
    const int M = 10;
    const double a = -1.0;
    const double b = 4.0;
    const double c = -1.0;

    arma::vec x = arma::randu<arma::vec>(M);
    arma::vec y_custom, y_ref;

    // Build explicit tridiagonal matrix A
    arma::mat A = arma::zeros<arma::mat>(M, M);
    A.diag(0).fill(b);
    A.diag(-1).fill(a);
    A.diag(1).fill(c);

    // Reference result using explicit A
    y_ref = A * x;

    // Custom implementation result
    LinearAlgebra::primalSystemProduct(x, y_custom, a, b, c);

    // Print results for inspection
    std::cout << "x = \n" << x.t() << std::endl;
    std::cout << "y_ref (A * x) = \n" << y_ref.t() << std::endl;
    std::cout << "y_custom (primalSystemProduct) = \n" << y_custom.t() << std::endl;

    // Compare
    double relativeError = arma::norm(y_custom - y_ref) / arma::norm(y_ref);
    REQUIRE(relativeError < 1e-12);
}

TEST_CASE("solveBidiagonalPreconditioner solves scaled lower bidiagonal system exactly", "[solveBidiagonalPreconditioner]") {
    const int M = 10;
    const double a = -1.0;
    const double b = 4.0;
    const double r = 1.5;  // Relaxation factor

    // Build explicit lower bidiagonal matrix M
    arma::mat Mmat = arma::zeros<arma::mat>(M, M);
    Mmat.diag(0).fill(b);
    Mmat.diag(-1).fill(r * a);  // scaled lower diagonal

    // Random right-hand side
    arma::vec v = arma::randu<arma::vec>(M);
    arma::vec z_custom, z_ref;

    // Solve with custom preconditioner
    LinearAlgebra::solveBidiagonalPreconditioner(v, z_custom, a, b);

    // Reference solution via arma::solve
    z_ref = arma::solve(Mmat, v);

    // Print for inspection
    std::cout << "v = \n" << v.t() << std::endl;
    std::cout << "z_ref (arma::solve) = \n" << z_ref.t() << std::endl;
    std::cout << "z_custom = \n" << z_custom.t() << std::endl;

    double relativeError = arma::norm(z_custom - z_ref) / arma::norm(z_ref);
    REQUIRE(relativeError < 1e-12);
}

TEST_CASE("gmres1D solves tridiagonal system accurately", "[gmres1D]") {
    const int M = 10;
    const double a = -1.0;
    const double b_diag = 4.0;
    const double c = -1.0;

    // Build explicit tridiagonal matrix A
    arma::mat A = arma::zeros<arma::mat>(M, M);
    A.diag(0).fill(b_diag);
    A.diag(-1).fill(a);
    A.diag(1).fill(c);

    // Random true solution
    arma::vec x_true = arma::randu<arma::vec>(M);
    arma::vec b = A * x_true;

    // Solve with GMRES
    arma::vec x_gmres;
    double finalResidual = 0.0;
    const double tol = 1e-10;
    const int dummy_m = 0;
    const int maxRestart = 100;

    LinearAlgebra::gmres1D(b, tol, dummy_m, maxRestart, x_gmres, finalResidual, a, b_diag, c);

    // Reference solution
    arma::vec x_ref = arma::solve(A, b);

    std::cout << "x_true = \n" << x_true.t();
    std::cout << "x_gmres = \n" << x_gmres.t();
    std::cout << "x_ref = \n" << x_ref.t();
    std::cout << "finalResidual = " << finalResidual << std::endl;

    double relativeError = arma::norm(x_gmres - x_ref) / arma::norm(x_ref);
    REQUIRE(relativeError < 1e-8);
}

TEST_CASE("gmres1D stops within tolerance without excessive oversolving", "[gmres1D][residualControl]") {
    const int M = 18;
    const double a = -1.0;
    const double b_diag = 4.0;
    const double c = -1.0;

    arma::vec x_true = arma::randu<arma::vec>(M);
    arma::mat A = arma::zeros<arma::mat>(M, M);
    A.diag(0).fill(b_diag);
    A.diag(-1).fill(a);
    A.diag(1).fill(c);

    arma::vec b = A * x_true;
    arma::vec x_gmres;
    double finalResidual = 0.0;
    const double tol = 1e-3;
    const int dummy_m = 0;
    const int maxRestart = 100;

    LinearAlgebra::gmres1D(b, tol, dummy_m, maxRestart, x_gmres, finalResidual, a, b_diag, c);

    std::cout << "finalResidual = " << finalResidual << std::endl;

    // Assert residual within tolerance and not significantly smaller
    REQUIRE(finalResidual <= tol);
    REQUIRE(finalResidual > tol * 0.01);
}

TEST_CASE("SecondOrderSimulator::solvePrimal matches explicit matrix solution", "[solveP]") {
    const int M = 10;
    const double L = 1.0;
    const int nP = 8;

    SecondOrderSimulator sim(M, L, nP);
    arma::vec z = arma::randu<arma::vec>(8);

    arma::vec u_primal;
    SolverStatus status;
    const double tol = 1e-10;

    sim.solvePrimal(z, tol, u_primal, status);

    // === Recompute dx and dxSquared ===
    const double dx = L / (M + 1);
    const double dxSquared = dx * dx;

    // === Rebuild coefficients ===
    const double a = z(0) / dxSquared;
    const double b = z(1) / (2.0 * dx);
    const double c = z(2);

    const double aBar = a - b;
    const double bBar = c - 2.0 * a;
    const double cBar = a + b;

    // === Build explicit matrix A ===
    arma::mat A = arma::zeros<arma::mat>(M, M);
    A.diag(0).fill(bBar);
    A.diag(-1).fill(aBar);
    A.diag(1).fill(cBar);

    // === Get grid from simulator ===
    arma::vec xGrid = sim.getGrid();  // xGrid has M + 2 points

    // === Build RHS ===
    arma::vec bVec(M);
    for (int i = 0; i < M; ++i) {
        double xi = xGrid(i + 1);  // x1 to xM
        bVec(i) = z(3) + z(4) * xi + z(5) * xi * xi;
    }

    // === Solve reference ===
    arma::vec u_ref_interior = arma::solve(A, bVec);

    // Assemble full solution with boundaries
    arma::vec u_ref(M + 2, arma::fill::zeros);
    u_ref(0) = z(6);
    u_ref.subvec(1, M) = u_ref_interior;
    u_ref(M + 1) = z(7);

    // === Compare ===
    double relativeError = arma::norm(u_primal - u_ref) / arma::norm(u_ref);
    std::cout << "u_primal = " << u_primal.t();
    std::cout << "u_ref    = " << u_ref.t();
    std::cout << "relativeError = " << relativeError << std::endl;

    REQUIRE(relativeError < 1e-10);
}

TEST_CASE("SecondOrderSimulator::solvePrimal does not oversolve", "[solvePrimal][over]") {
    const int M = 20;
    const double L = 1.0;
    const int nP = 8;

    SecondOrderSimulator sim(M, L, nP);
    arma::vec z = arma::randu<arma::vec>(8);

    arma::vec u;
    SolverStatus status;
    const double tol = 1e-5;

    sim.solvePrimal(z, tol, u, status);

    double finalResidual = status.getFinalResidualNorm();
    std::cout << "Primal final residual = " << finalResidual << std::endl;

    REQUIRE(finalResidual <= tol);
    REQUIRE(finalResidual >= tol * 0.01);
}

TEST_CASE("SecondOrderSimulator adjoint direct vs iterative", "[new]") {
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

TEST_CASE("SecondOrderSimulator::solveAdjointIterative does not oversolve", "[new2]") {
    const int M = 17;
    const double L = 1.0;
    const int nP = 8;
    const double solverTol = 1e-9;
    const double adjTol = 0.0039551505008149;//1e-2;

    SecondOrderSimulator sim(M, L, nP);

    //const arma::vec z = sim.getZRef();
    
    const arma::vec z = { 0.0989007611873695, -1.9972415992711370,7.0006840221736448, 0.2018599746147580, -0.3987191296670548, 0.1009115513769865, 0.0000656686866912, -0.1955436034555015};


    arma::vec u;
    SolverStatus status;
    sim.solvePrimal(z, solverTol, u, status);
    REQUIRE(status.getIsConverged());

    arma::vec dFdz;
    double adjRes = 0.0;
    sim.solveAdjointIterative(z, u, adjTol, dFdz, adjRes);

    std::cout << "Adjoint iterative final residual: " << std::scientific << adjRes << '\n';

    REQUIRE(adjRes <= adjTol);
    REQUIRE(adjRes >= adjTol * 0.01);
}