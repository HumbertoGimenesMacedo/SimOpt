#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>
#include <fstream>
#include <limits>
#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <sstream>   // <-- ensure ostreams are available

#include "SecondOrderSimulator.hpp"
#include "InexactGradientOptimizer.hpp"
#include "InexactBFGSOptimizer.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"

namespace fs = std::filesystem;

// ---------- pretty-print helpers ----------
static std::string sci(double v, int prec){
    std::ostringstream o; o << std::scientific << std::setprecision(prec) << v; return o.str();
}
static std::string center(const std::string& s, int w){
    if ((int)s.size() >= w) return s;
    int pad = w - (int)s.size(), L = pad/2, R = pad - L;
    return std::string(L, ' ') + s + std::string(R, ' ');
}
static std::string cnum(double v, int w, int p){ return center(sci(v,p), w); }
static std::string cint(long long x, int w){ std::ostringstream o; o<<x; return center(o.str(), w); }

// ---------- run result ----------
struct RunResult {
    bool ok;
    double time, gradNorm, optVal;
    int iters, numSolverCalls, numAdjointCalls;
    int stopCode;
    std::string stopReason;
};

// ---------- helpers ----------
static std::vector<double> logspace10(double a, double b, int k){
    std::vector<double> v; v.reserve(std::max(k,0));
    if(k<=0) return v;
    if(k==1){ v.push_back(std::pow(10.0, 0.5*(a+b))); return v; }
    for(int i=0;i<k;++i){
        double t = double(i)/double(k-1);
        v.push_back(std::pow(10.0, a + (b-a)*t));
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end(),
                        [](double x,double y){ return std::abs(x-y)<=1e-12; }), v.end());
    return v;
}

static std::vector<double> linspace(double a, double b, int k){
    std::vector<double> v; v.reserve(std::max(k,0));
    if(k<=0) return v;
    if(k==1){ v.push_back(0.5*(a+b)); return v; }
    for(int i=0;i<k;++i){
        double t = double(i)/double(k-1);
        v.push_back(a + (b-a)*t);
    }
    return v;
}

enum class AxisSpacing { Log10, Linear };

static std::vector<double> make_axis(double lo, double hi, int k, AxisSpacing spacing){
    if(hi < lo) std::swap(lo, hi);
    if(spacing == AxisSpacing::Log10){
        if(lo <= 0.0) throw std::invalid_argument("Log10 spacing requires lo > 0.");
        return logspace10(std::log10(lo), std::log10(hi), k);
    } else {
        return linspace(lo, hi, k);
    }
}

static RunResult
run_once(double g1, double g2, int M,
         double L=1.0, int nP=12,
         arma::vec z0={1.5,2.0,-7.0,0.2,-0.4,0.1,1.0,-0.2},
         double time_cap_s = -1.0)
{
    const double stepSize = 1.15 / nP;

    SecondOrderSimulator sim(M, L, nP);

    OptSettings settings(z0, stepSize);
    settings.setGradTol(1e-6);
    settings.setTauRInit(g1);
    settings.setTauPsiInit(g2);

    if (std::isfinite(time_cap_s) && time_cap_s > 0.0) {
        try {
            settings.setMaxTime(time_cap_s);
        } catch (const std::invalid_argument& e) {
            std::cerr << "[warn] setMaxTime(" << time_cap_s
                      << ") threw invalid_argument: " << e.what()
                      << " — continuing without a time cap.\n";
        }
    }

    InexactBFGSOptimizer<arma::vec> opt(sim, settings);
    opt.setPrimalToleranceDecay (DecayFunctions::constant(g1));
    opt.setAdjointToleranceDecay(DecayFunctions::constant(g2));

    OptStatus st; opt.optimize(st);

    auto reason = st.getOptStopReason();
    int stopCode = static_cast<int>(reason);
    std::string stopStr = OptStatus::stopReasonToString(reason);

    return {
        st.getIsOptConverged(), st.getOptTime(),
        st.getOptGradNorm(), st.getOptValue(),
        st.getOptIterations(), st.getNumSolverCalls(), st.getNumAdjointCalls(),
        stopCode, stopStr
    };
}

int main(){
    // ====== experiment knobs ======
    const std::vector<int> Ms = {16, 32, 64};//{16, 20, 24, 32, 40, 48, 56, 64, 72, 80};

    // Ranges for gamma_1 in [G1_LO, G1_HI], gamma_2 in [G2_LO, G2_HI]
    // You can freely change these to [a,b] and [c,d].
    const double G1_LO = 1e-3;   // <-- example: allow any positive lo for log spacing
    const double G1_HI = 1e-1; // <-- example
    const double G2_LO = 1e-3;
    const double G2_HI = 1e-1;

    // Grid sizes (independent)
    const int K1 = 25; // points for gamma_1
    const int K2 = 25; // points for gamma_2

    // Spacing mode (Log10 keeps the original behavior). Use AxisSpacing::Linear for linear spacing.
    const AxisSpacing SPACING_G1 = AxisSpacing::Log10;
    const AxisSpacing SPACING_G2 = AxisSpacing::Log10;

    const bool   FLUSH_EACH = true;

    // Fixed 10-minute cap for everyone
    auto time_cap = [](int /*M*/)->double { return 200.0; };

    // ====== fixed problem params ======
    const double L = 1.0;
    const int    nP = 12;
    const arma::vec z0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};

    // ====== output ======
    std::ostringstream root_name;
    root_name << "outputs/bfgs_heatmap_scan_"
              << (SPACING_G1==AxisSpacing::Log10 ? "log" : "lin") << "_g1_"
              << std::setprecision(6) << G1_LO << "_" << G1_HI
              << "__" << (SPACING_G2==AxisSpacing::Log10 ? "log" : "lin") << "_g2_"
              << std::setprecision(6) << G2_LO << "_" << G2_HI;
    const std::string out_root = root_name.str();
    fs::create_directories(out_root);

    // Precompute axes (separate for γ1 and γ2)
    std::vector<double> axis_g1 = make_axis(G1_LO, G1_HI, K1, SPACING_G1);
    std::vector<double> axis_g2 = make_axis(G2_LO, G2_HI, K2, SPACING_G2);

    // column widths
    const int W_M=6, W_G=14, W_T=14, W_C=7, W_GN=18, W_OV=18, W_IT=10, W_CL=12, W_ST=16;

    auto print_header = [&](){
        std::cout
            << center("M", W_M)                << " | "
            << center("gamma_1", W_G)          << " | "
            << center("gamma_2", W_G)          << " | "
            << center("time(s)", W_T)          << " | "
            << center("conv", W_C)             << " | "
            << center("gradNorm", W_GN)        << " | "
            << center("optVal", W_OV)          << " | "
            << center("iters", W_IT)           << " | "
            << center("solverCalls", W_CL)     << " | "
            << center("adjointCalls", W_CL)    << " | "
            << center("stop", W_ST)            << "\n";
        std::cout << std::string(W_M+W_G*2+W_T+W_C+W_GN+W_OV+W_IT+W_CL*2+W_ST + 10*3, '-') << "\n";
    };

    for(int M : Ms){
        std::string fpath = out_root + "/M" + std::to_string(M) + "_heat.csv";
        std::ofstream csv(fpath);
        if(!csv){ std::cerr << "Cannot open " << fpath << "\n"; continue; }

        csv << std::setprecision(17)
            << "M,gamma_1,gamma_2,time_sec,converged,gradNorm,optVal,iters,numSolverCalls,numAdjointCalls,stop_code,stop_reason\n";

        std::cout << "\n========= M = " << M
                  << " | grid " << K1 << "x" << K2
                  << " | time cap " << std::fixed << std::setprecision(0) << time_cap(M) << " s =========\n";
        print_header();

        int ok_cnt = 0, bad_cnt = 0, row = 0;
        double best_t = std::numeric_limits<double>::infinity();
        double best_g1 = std::numeric_limits<double>::quiet_NaN();
        double best_g2 = std::numeric_limits<double>::quiet_NaN();

        for(double g1 : axis_g1){
            for(double g2 : axis_g2){
                RunResult r = run_once(g1, g2, M, L, nP, z0, time_cap(M));

                const bool good = r.ok && std::isfinite(r.time) && std::isfinite(r.gradNorm);
                const double rec_t = good ? r.time : -1.0;

                csv << M << ","
                    << g1 << "," << g2 << ","
                    << rec_t << ","
                    << (r.ok?1:0) << ","
                    << r.gradNorm << "," << r.optVal << ","
                    << r.iters << "," << r.numSolverCalls << "," << r.numAdjointCalls << ","
                    << r.stopCode << ",\"" << r.stopReason << "\"\n";
                if (FLUSH_EACH) csv.flush();

                std::cout
                    << cint(M, W_M)                  << " | "
                    << cnum(g1, W_G, 6)              << " | "
                    << cnum(g2, W_G, 6)              << " | "
                    << (good ? center(sci(rec_t,6), W_T) : center("-1.000000e+00", W_T)) << " | "
                    << cint(r.ok?1:0, W_C)           << " | "
                    << cnum(r.gradNorm, W_GN, 10)    << " | "
                    << cnum(r.optVal,   W_OV, 10)    << " | "
                    << cint(r.iters,    W_IT)        << " | "
                    << cint(r.numSolverCalls, W_CL)  << " | "
                    << cint(r.numAdjointCalls, W_CL) << " | "
                    << center(r.stopReason, W_ST)    << "\n";

                if (++row % 60 == 0) print_header();

                if (good) { ++ok_cnt; if (rec_t < best_t) { best_t = rec_t; best_g1 = g1; best_g2 = g2; } }
                else { ++bad_cnt; }
            }
        }

        csv.close();

        // per-M summary
        std::cout << std::string(80, '=') << "\n";
        std::cout << "Saved " << fpath
                  << "  (ok=" << ok_cnt << ", bad=" << bad_cnt
                  << ", ok%=" << std::fixed << std::setprecision(1)
                  << (100.0 * (ok_cnt / double(ok_cnt + bad_cnt))) << "%)\n";
        if (std::isfinite(best_t)) {
            std::cout << "Best feasible @ M=" << M
                      << " : gamma_1=" << std::scientific << std::setprecision(6) << best_g1
                      << ", gamma_2=" << best_g2
                      << ", time="    << best_t << " s\n";
        } else {
            std::cout << "No feasible points for M=" << M << " within cap.\n";
        }
    }

    std::cout << "\nAll done. One CSV per M under " << out_root << "\n";
    return 0;
}
