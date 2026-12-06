/// @file
/// gamma chosen by the theory itself (docs/ARCHITECTURE.md, Sec. 4.1).
///
/// The thesis gives the admissible choice gamma_1 <= zeta/(2 D_R), gamma_2 <= zeta/(2 D_psi)
/// (Sec. 4.1, from eq. 4.3). ARTEA is unchanged; only the CHOICE of gamma changes: the constants
/// D_R, D_psi are estimated online from the actual gradient error, and the error budget zeta g is
/// split between the two equations to minimize solver cost:
///
///     min a_R log(1/tau_R) + a_psi log(1/tau_psi)  s.t.  D_R tau_R + D_psi tau_psi = zeta g
///     =>  gamma_1 = zeta w_R / D_R,  gamma_2 = zeta w_psi / D_psi,  w_R = a_R / (a_R + a_psi),
///
/// a = seconds per decade of residual reduction (w = 1/2 recovers the split of the thesis).
/// Probes (in a separate workspace) at k = 0, K, K*r, K*r^2, ...: a tight reference gradient g*,
/// one with a loose state (D_R = ||g - g*|| / ||R||) and one with a loose adjoint
/// (D_psi = ||g - g*|| / ||r||). D = margin * max over probes.
///
/// Cold-start probes can underestimate D for the warm-started solves of the run (the error left
/// by a warm start is smooth, where ||A^-1|| is largest). So at every probe iteration the error of
/// the run's own gradient is measured against the probe's reference g*:
///
///     beta = ||g~ - g*|| / (D_R R + D_psi r),
/// and the scale of D is corrected towards beta = target: raised at once when beta > target,
/// lowered by sqrt(beta/target) otherwise. gamma is recomputed immediately.
#pragma once

#include "simopt/oracle/tolerance.hpp"

namespace simopt::oracle {

class CalibratedGamma final : public ToleranceController {
public:
    struct Options {
        double safety = 0.5;        ///< zeta = safety * c1'/c2'
        double dMargin = 2.0;       ///< D = dMargin * max of the measured ratios
        int firstProbeGap = 10;     ///< K
        double probeGrowth = 2.0;   ///< r
        double looseFactor = 0.5;   ///< loose tolerance = R0^(1-f) * floor^f  (geometric interpolation)
        double gammaMin = 1e-10, gammaMax = 1e6;
        double maxChange = 10.0;    ///< max factor of change of gamma per probe (after the first)
        std::string costSplit = "measured";  ///< "measured" | "equal"
        bool errorFeedback = true;  ///< correct D with the run's own measured gradient error
        double feedbackTarget = 0.5;  ///< aim at ||error|| = target * bound (bound kept 1/target above)
    };
    explicit CalibratedGamma(Options o);
    ToleranceTargets targets(const OracleRequest& req, ProbeContext& probe) override;
    void observe(const OracleResult& r) override;
    std::string describe() const override;
    double scale() const { return scale_; }

    double dR() const { return dR_; }
    double dPsi() const { return dPsi_; }
    double weightR() const { return wR_; }
    int probes() const { return probes_; }

private:
    void runProbe(const OracleRequest& req, ProbeContext& probe);
    void setGammas(bool limitChange);
    Options o_;
    double dR_ = 0.0, dPsi_ = 0.0;          ///< max measured ratios (before margin)
    double secPerDecR_ = 0.0, secPerDecPsi_ = 0.0;
    double wR_ = 0.5;
    double g1_ = kNaN, g2_ = kNaN;
    double gStar_ = kNaN, zeta_ = kNaN, scale_ = 1.0;
    Vec gStarVec_;
    bool feedbackPending_ = false;
    int probes_ = 0;
    long nextProbe_ = 0;
    double gap_;
};

}  // namespace simopt::oracle
