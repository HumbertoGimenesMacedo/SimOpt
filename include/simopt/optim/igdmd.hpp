// IGDM-D (thesis, Ch. 6): z_{k+1} = z_k + t_k s_k, with s_k from a direction rule that satisfies
// H.8 and g~_k from an oracle that satisfies H.12. Written once for every problem and direction.
#pragma once

#include <functional>
#include <memory>

#include "simopt/instrument/events.hpp"
#include "simopt/optim/direction.hpp"
#include "simopt/oracle/oracle.hpp"

namespace simopt::optim {

/// Step sizes: constant (H.13) or diminishing t_k = t0 / (k + b) (Sec. 6.2.2).
struct StepRule {
    enum class Kind { Constant, Diminishing } kind = Kind::Constant;
    double t = 0.1;
    double b = 1.0;
    double operator()(int k) const { return kind == Kind::Constant ? t : t / (k + b); }
};

struct StoppingRule {
    double gradTol = 1e-6;         ///< stop when ||g~_k|| < gradTol (Sec. 7.1, eps = 1e-6)
    long maxIters = 100'000'000;
    double maxSeconds = 1e30;
    double divergenceFactor = 1e2; ///< diverged if ||g~_k|| > factor ||g~_0|| (original code)
    bool stopIfNotCertified = false;
};

class Igdmd {
public:
    Igdmd(oracle::GradientOracle& oracle, std::unique_ptr<H8Safeguard> direction, StepRule step,
          StoppingRule stop, const instrument::EventBus* bus = nullptr);
    instrument::RunSummary run(const Vec& z0);
    const H8Safeguard& direction() const { return *dir_; }

private:
    oracle::GradientOracle& oracle_;
    std::unique_ptr<H8Safeguard> dir_;
    StepRule step_;
    StoppingRule stop_;
    const instrument::EventBus* bus_;
};

}  // namespace simopt::optim
