#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>
#include <algorithm>
#include <memory>
#include <fstream>
#include <sstream>
#include <string>
#include <limits>

#include "SecondOrderSimulator.hpp"
#include "ExactGradientOptimizer.hpp"
#include "InexactGradientOptimizer.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"

// ---------- formatting helpers ----------
static std::string sci(double v, int prec) {
    std::ostringstream oss; oss << std::scientific << std::setprecision(prec) << v; return oss.str();
}
static std::string center(const std::string& s, int width) {
    if ((int)s.size() >= width) return s;
    int pad = width - (int)s.size(), left = pad/2, right = pad - left;
    return std::string(left, ' ') + s + std::string(right, ' ');
}
static std::string cnum(double v, int w, int p) { return center(sci(v,p), w); }
static std::string cint(long long x, int w) { std::ostringstream o; o<<x; return center(o.str(), w); }

// ---------- log-uniform sampler in exponent space ----------
static std::vector<double> lin_exp_vals(double exp_lo, double exp_hi, int k) {
    std::vector<double> v; v.reserve(std::max(k,0));
    if (k <= 0) return v;
    if (k == 1) { v.push_back(std::pow(10.0, 0.5*(exp_lo+exp_hi))); return v; }
    for (int i = 0; i < k; ++i) {
        double t = double(i)/double(k-1);
        double e = exp_lo + (exp_hi - exp_lo) * t; // linear in exponent
        v.push_back(std::pow(10.0, e));            // gamma = 10^e
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end(),
                        [](double x,double y){ return std::abs(x-y) <= 1e-12; }),
            v.end());
    return v;
}

int main() {
    // -------- Problem configuration --------
    const double L  = 1.0;
    const int    nP = 12;
    const int    M  = 64;                              // target problem size
    const arma::vec z0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};
    const double stepSize = 1.15 / nP;

    std::cout << "========= M = " << M << " =========\n";

    // -------- Stage 1: SQUARE coarse grid (same range & K for gamma_1, gamma_2) --------
    const double EXP_LO = 0;                        // 10^0.50 ≈ 3.16
    const double EXP_HI = log10(3);                        // 10^0.62 ≈ 4.17
    const int    K      = 20;                           // 4×4 = 16 runs

    // One axis used for both gamma_1 and gamma_2
    std::vector<double> axis = lin_exp_vals(EXP_LO, EXP_HI, K);

    std::ofstream csv1("outputs/gamma64_stage1.csv");
    csv1 << std::setprecision(17);
    csv1 << "gamma_1,gamma_2,time,converged,gradNorm,optVal,iters,numSolverCalls,numAdjointCalls\n";
    csv1.flush();

    // console table setup
    const int W_tau   = 14, W_time = 14, W_flag = 7, W_grad = 22, W_opt = 22, W_iter = 8, W_calls = 14;
    auto header = [&](){
        std::cout
            << center("gamma_1",W_tau) << "|"
            << center("gamma_2",W_tau) << "|"
            << center("time",   W_time)<< "|"
            << center("conv",   W_flag)<< "|"
            << center("gradNorm",W_grad)<< "|"
            << center("optVal", W_opt) << "|"
            << center("iters",  W_iter)<< "|"
            << center("solverCalls",W_calls)<< "|"
            << center("adjointCalls",W_calls) << "\n";
    };
    header();

    // Run Stage 1 and track best
    double best_t = std::numeric_limits<double>::infinity();
    double best_g1 = std::numeric_limits<double>::quiet_NaN();
    double best_g2 = std::numeric_limits<double>::quiet_NaN();

    int printed = 0;
    for (double gamma_1 : axis) {
        for (double gamma_2 : axis) {
            SecondOrderSimulator simulator(M, L, nP);

            OptSettings settings(z0, stepSize);
            settings.setGradTol(1e-6);
            settings.setTauRInit(gamma_1);
            settings.setTauPsiInit(gamma_2);

            InexactGradientOptimizer<arma::vec> optimizer(simulator, settings);
            optimizer.setPrimalToleranceDecay (DecayFunctions::constant(gamma_1));
            optimizer.setAdjointToleranceDecay(DecayFunctions::constant(gamma_2));

            OptStatus st;
            optimizer.optimize(st);

            const double t    = st.getOptTime();
            const bool   conv = st.getIsOptConverged();
            const double gn   = st.getOptGradNorm();
            const double ov   = st.getOptValue();
            const int    it   = st.getOptIterations();
            const int    ns   = st.getNumSolverCalls();
            const int    na   = st.getNumAdjointCalls();

            // CSV (flush row)
            csv1 << gamma_1 << "," << gamma_2 << "," << t << ","
                 << (conv?1:0) << "," << gn << "," << ov << ","
                 << it << "," << ns << "," << na << "\n";
            csv1.flush();

            // Console
            std::cout
                << cnum(gamma_1, W_tau, 6) << "|"
                << cnum(gamma_2, W_tau, 6) << "|"
                << cnum(t,       W_time,6) << "|"
                << cint(conv?1:0,W_flag)   << "|"
                << cnum(gn,      W_grad,12)<< "|"
                << cnum(ov,      W_opt, 12)<< "|"
                << cint(it,      W_iter)   << "|"
                << cint(ns,      W_calls)  << "|"
                << cint(na,      W_calls)  << "\n";

            if (++printed % 25 == 0) header();

            if (conv && t < best_t) { best_t = t; best_g1 = gamma_1; best_g2 = gamma_2; }
        }
    }
    csv1.close();

    std::cout << "\nStage 1 best (square scan): "
              << "gamma_1=" << sci(best_g1,6) << ", "
              << "gamma_2=" << sci(best_g2,6) << ", "
              << "time="    << sci(best_t,6)  << "\n";

    // -------- Stage 2: small zoom (3×3) around Stage-1 best in exponent space --------
    if (std::isfinite(best_t)) {
        auto clamp = [](double x, double lo, double hi){ return std::max(lo, std::min(hi, x)); };
        const double step = 0.03; // ±0.03 decades in log10
        const int    Kz   = 3;    // 3×3 zoom

        const double a0 = std::log10(best_g1);
        const double b0 = std::log10(best_g2);

        // Build zoom axes (clamped to Stage-1 bounds)
        std::vector<double> g1_zoom, g2_zoom;
        for (int i = 0; i < Kz; ++i) {
            double ta = a0 + step * (i - (Kz-1)/2.0);
            double tb = b0 + step * (i - (Kz-1)/2.0);
            g1_zoom.push_back(std::pow(10.0, clamp(ta, EXP_LO, EXP_HI)));
            g2_zoom.push_back(std::pow(10.0, clamp(tb, EXP_LO, EXP_HI)));
        }
        std::sort(g1_zoom.begin(), g1_zoom.end());
        std::sort(g2_zoom.begin(), g2_zoom.end());
        g1_zoom.erase(std::unique(g1_zoom.begin(), g1_zoom.end(),
                                  [](double x,double y){ return std::abs(x-y)<=1e-12; }),
                      g1_zoom.end());
        g2_zoom.erase(std::unique(g2_zoom.begin(), g2_zoom.end(),
                                  [](double x,double y){ return std::abs(x-y)<=1e-12; }),
                      g2_zoom.end());

        std::ofstream csv2("outputs/gamma64_stage2.csv");
        csv2 << std::setprecision(17);
        csv2 << "gamma_1,gamma_2,time,converged,gradNorm,optVal,iters,numSolverCalls,numAdjointCalls\n";
        csv2.flush();

        header();

        double best_t2 = std::numeric_limits<double>::infinity();
        double best_g1_2 = best_g1, best_g2_2 = best_g2;

        printed = 0;
        for (double g1 : g1_zoom) {
            for (double g2 : g2_zoom) {
                SecondOrderSimulator simulator(M, L, nP);

                OptSettings settings(z0, stepSize);
                settings.setGradTol(1e-6);
                settings.setTauRInit(g1);
                settings.setTauPsiInit(g2);

                InexactGradientOptimizer<arma::vec> optimizer(simulator, settings);
                optimizer.setPrimalToleranceDecay (DecayFunctions::constant(g1));
                optimizer.setAdjointToleranceDecay(DecayFunctions::constant(g2));

                OptStatus st;
                optimizer.optimize(st);

                const double t    = st.getOptTime();
                const bool   conv = st.getIsOptConverged();
                const double gn   = st.getOptGradNorm();
                const double ov   = st.getOptValue();
                const int    it   = st.getOptIterations();
                const int    ns   = st.getNumSolverCalls();
                const int    na   = st.getNumAdjointCalls();

                csv2 << g1 << "," << g2 << "," << t << ","
                     << (conv?1:0) << "," << gn << "," << ov << ","
                     << it << "," << ns << "," << na << "\n";
                csv2.flush();

                std::cout
                    << cnum(g1, W_tau, 6) << "|"
                    << cnum(g2, W_tau, 6) << "|"
                    << cnum(t,  W_time,6) << "|"
                    << cint(conv?1:0,W_flag) << "|"
                    << cnum(gn, W_grad,12)   << "|"
                    << cnum(ov, W_opt, 12)   << "|"
                    << cint(it, W_calls)     << "|"
                    << cint(ns, W_calls)     << "|"
                    << cint(na, W_calls)     << "\n";

                if (++printed % 25 == 0) header();

                if (conv && t < best_t2) { best_t2 = t; best_g1_2 = g1; best_g2_2 = g2; }
            }
        }
        csv2.close();

        std::cout << "\nStage 2 best (zoom): "
                  << "gamma_1=" << sci(best_g1_2,6) << ", "
                  << "gamma_2=" << sci(best_g2_2,6) << ", "
                  << "time="    << sci(best_t2,6)   << "\n";
    }

    std::cout << "\nSaved: outputs/gamma64_stage1.csv and outputs/gamma64_stage2.csv\n";
    return 0;
}
