#include "catch.hpp"
#include "gnuplot-iostream.h"
#include "LinearAlgebra.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"
#include "InexactBFGSOptimizer.hpp"
#include "InexactGradientOptimizer.hpp"
#include "SecondOrderSimulator.hpp"
#include "OutputManager.hpp"

TEST_CASE("Inexact BFGS on SecondOrderSimulator converges", "[second_order]") {
    const int M    = 32;
    const double L = 1.0;
    const int nP   = 8;

    // Create simulator
    SecondOrderSimulator sim(M, L, nP);

    // Initial random design in [-5, 5]
   // arma::vec z0 = arma::vec{0.2, 9.25, 4.37, 0.26, 1.75, -5, 1, 0.5};
arma::vec z0 = 5 * arma::randu<arma::vec>(8) - 5;
    // Optimization settings: z0 and step size
    const double stepSize = 0.075 / nP;
    OptSettings settings(z0, stepSize);
    //settings.setTauRInit(1e-4);
    //settings.setTauPsiInit(1e-4);

    // Optimizer
    InexactBFGSOptimizer<arma::vec> optimizer(sim, settings);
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
    output.generateMarkdownReport();
    output.runPostProcessing();

    std::cout << status << "\n";
    status.getOptVector().print("z* = ");

    REQUIRE(status.getIsOptConverged());
    REQUIRE(status.getOptGradNorm() < settings.getGradTol());
}



TEST_CASE("Plot Analytical Solution: zRef vs optZ", "[plot]") {
    const int M  = 100;
    const double L = 1.0;
    const int nP = 20;

    SecondOrderSimulator sim(M, L, nP);

    const arma::vec& zRef = sim.getZRef();
   // arma::vec optZ = {1.0000, -5.3152, -1.8755, 2.1369, -3.2019, -1.9936, 0.0023, -0.0027};
arma::vec optZ = {
   1.0000,
  -8.3527,
   5.1360,
   2.0703,
  -3.6514,
  -2.3307,
  -0.0022,
  -0.0162};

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

#include "SecondOrderSimulator.hpp"
#include "SolverStatus.hpp"
#include "gnuplot-iostream.h"
#include <catch.hpp>
#include <iostream>

TEST_CASE("SecondOrderSimulator solvePrimal with custom z", "[solve_plot]") {
  const int M    = 16;
    const double L = 1.0;
    const int nP   = 8;
    double solverTol =1e-10;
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
arma::vec z = { 0.0235830303305919, -1.4795820429320299, -0.4541928490339221 ,-0.0428997670827831, -1.9191870658781414 ,-1.1588398456661426, -1.5056199839721065 ,-1.7531092880326073 };
  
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

  arma::vec z =  {0.3205725897508740, -2.9865770870988251, 3.9538752200563776, 3.0705025931698011, 1.7810635089054461, -4.9828824928965219 ,0.2559330146197286 ,0.2711473261713117 };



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


