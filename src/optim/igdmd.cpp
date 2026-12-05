#include "simopt/optim/igdmd.hpp"

#include <cmath>

#include "simopt/core/cpu_time.hpp"
#include "simopt/core/solve.hpp"

namespace simopt::optim {

using instrument::IterationEvent;
using instrument::RunSummary;
using instrument::StopReason;

Igdmd::Igdmd(oracle::GradientOracle& oracle, std::unique_ptr<H8Safeguard> direction, StepRule step,
             StoppingRule stop, const instrument::EventBus* bus)
    : oracle_(oracle), dir_(std::move(direction)), step_(step), stop_(stop), bus_(bus) {
    require(dir_ != nullptr, "igdmd: direction rule required");
    require(step_.t > 0, "igdmd: step size must be > 0");
    require(stop_.gradTol > 0, "igdmd: gradient tolerance must be > 0");
}

RunSummary Igdmd::run(const Vec& z0) {
    require(z0.size() == oracle_.problem().designDim(), "igdmd: z0 has the wrong dimension");
    const Stopwatch sw;
    const double cpu0 = cpuSeconds();
    const double zeta = dir_->maxZeta();
    const bool publish = bus_ != nullptr && !bus_->empty();

    Vec z = z0, zOld, gOld, s, sStep(z0.size()), y(z0.size());
    double gPrev = oracle::kNaN, g0 = oracle::kNaN;
    RunSummary sum;

    for (int k = 0;; ++k) {
        const oracle::OracleResult o = oracle_.evaluate({z, k, gPrev, zeta});
        const oracle::OracleStats& st = o.stats;
        sum.stateSolves += st.stateSolves;
        sum.adjointSolves += st.adjointSolves;
        sum.stateIters += st.stateIters;
        sum.adjointIters += st.adjointIters;
        sum.stateSeconds += st.stateSeconds;
        sum.adjointSeconds += st.adjointSeconds;
        sum.probeGradients += st.probeGradients;
        sum.probeSeconds += st.probeSeconds;
        if (!o.certified) ++sum.uncertified;
        const double g = o.gradNorm;
        if (k == 0) g0 = g;
        const double elapsed = sw.seconds();

        // ---- stopping rules ----
        bool stop = true;
        if (!o.ok) sum.reason = StopReason::SolverFailure;
        else if (g < stop_.gradTol) sum.reason = StopReason::Converged;
        else if (!std::isfinite(g) || (k > 0 && g > stop_.divergenceFactor * g0)) sum.reason = StopReason::Diverged;
        else if (stop_.stopIfNotCertified && !o.certified) sum.reason = StopReason::NotCertified;
        else if (k + 1 >= stop_.maxIters) sum.reason = StopReason::MaxIterations;
        else if (elapsed > stop_.maxSeconds) sum.reason = StopReason::MaxTime;
        else stop = false;

        if (stop) {
            if (publish) {
                IterationEvent ev;
                ev.k = k;
                ev.z = &z;
                ev.objective = oracle_.objective(z);
                ev.gradNorm = g;
                ev.elapsed = elapsed;
                ev.oracle = &o;
                bus_->publish(ev);
            }
            sum.converged = sum.reason == StopReason::Converged;
            sum.iterations = k + 1;
            sum.z = z;
            sum.objective = oracle_.objective(z);
            sum.gradNorm = g;
            sum.seconds = sw.seconds();
            sum.cpuSeconds = cpuSeconds() - cpu0;
            sum.fallbacks = dir_->fallbacks();
            if (publish) bus_->publish(sum);
            return sum;
        }

        // ---- (s, y) pair of the step actually taken, then the new direction (H.8 enforced) ----
        if (k > 0) {
            for (std::size_t i = 0; i < z.size(); ++i) {
                sStep[i] = z[i] - zOld[i];
                y[i] = o.grad[i] - gOld[i];
            }
            dir_->observe(sStep, y, {g, gPrev, zeta});
        }
        dir_->propose({k, z, o.grad, g}, s);
        const double t = step_(k);

        if (publish) {
            IterationEvent ev;
            ev.k = k;
            ev.z = &z;
            ev.objective = oracle_.objective(z);
            ev.gradNorm = g;
            ev.step = t;
            ev.fallback = dir_->lastWasFallback();
            ev.elapsed = elapsed;
            ev.oracle = &o;
            bus_->publish(ev);
        }
        zOld = z;
        gOld = o.grad;
        gPrev = g;
        axpy(t, s, z);
    }
}

}  // namespace simopt::optim
