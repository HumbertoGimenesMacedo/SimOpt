// Baseline driver for the ORIGINAL SimOpt code (commit 6a0a02e), thesis parameters (Sec. 7.1-7.3).
// usage: baseline_old <ode|laplace> <gd|igd|ibfgs> <M> <maxTimeSec>
#include <cstdio>
#include <cstdlib>
#include <string>
#include "SecondOrderSimulator.hpp"
#include "LaplaceSimulator.hpp"
#include "ExactGradientOptimizer.hpp"
#include "InexactGradientOptimizer.hpp"
#include "InexactBFGSOptimizer.hpp"

template <class State, class Sim>
static void run(Sim& sim, Sim& ref, const std::string& prob, const std::string& method, int M,
                const arma::vec& z0, double t, double g1, double g2, double maxTime) {
    OptSettings s(z0, t);
    s.setGradTol(1e-6);
    s.setMaxTime(maxTime);
    s.setTauRInit(g1);
    s.setTauPsiInit(g2);
    OptStatus st;
    if (method == "gd") {
        ExactGradientOptimizer<State> opt(sim, s);
        opt.optimize(st);
    } else if (method == "igd") {
        InexactGradientOptimizer<State> opt(sim, s);
        opt.setPrimalToleranceDecay(DecayFunctions::constant(g1));
        opt.setAdjointToleranceDecay(DecayFunctions::constant(g2));
        opt.optimize(st);
    } else {
        InexactBFGSOptimizer<State> opt(sim, s);
        opt.setPrimalToleranceDecay(DecayFunctions::constant(g1));
        opt.setAdjointToleranceDecay(DecayFunctions::constant(g2));
        opt.optimize(st);
    }
    // Reference ("exact") gradient at the final point, with tight tolerances on a fresh simulator.
    State u = ref.createZeroState();
    arma::vec gref;
    double adjRes = 0.0;
    SolverStatus ss;
    ref.evaluateGradient(st.getOptVector(), 1e-11, 1e-11, u, gref, adjRes, ss);
    double fref = 0.0;
    ref.evaluateObjective(u, st.getOptVector(), fref);
    std::printf("%s,%s,%d,%.6f,%d,%d,%d,%d,%d,%.6e,%.6e,%.10e\n", prob.c_str(), method.c_str(), M,
                st.getOptTime(), st.getOptIterations(), st.getNumSolverCalls(), st.getNumAdjointCalls(),
                (int)st.getIsOptConverged(), (int)st.getOptStopReason(), st.getOptGradNorm(),
                arma::norm(gref, 2), fref);
}

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: %s <ode|laplace> <gd|igd|ibfgs> <M> <maxTime>\n", argv[0]); return 1; }
    std::string prob = argv[1], method = argv[2];
    int M = std::atoi(argv[3]);
    double maxTime = std::atof(argv[4]);
    if (prob == "ode") {
        const int nP = 12;
        arma::vec z0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};
        double t = 1.15 / nP;
        double g1 = method == "ibfgs" ? 1e-3 : 60.0;
        double g2 = method == "ibfgs" ? 1e-3 : 3.0;
        SecondOrderSimulator sim(M, 1.0, nP), ref(M, 1.0, nP);
        run<arma::vec>(sim, ref, prob, method, M, z0, t, g1, g2, maxTime);
    } else {
        arma::vec z0 = {0.5, 1.0, 0.25};
        double t = 3.5 / (4.0 * (M + 1));
        double g1 = method == "ibfgs" ? 1e-1 : 60.0;
        double g2 = method == "ibfgs" ? 1e-1 : 3.0;
        LaplaceSimulator sim(1.0, M, 2, AdjointMethod::ITERATIVE);
        LaplaceSimulator& ref = sim;  // same sample cloud (cloud is drawn from the global RNG)
        run<arma::mat>(sim, ref, prob, method, M, z0, t, g1, g2, maxTime);
    }
    return 0;
}
