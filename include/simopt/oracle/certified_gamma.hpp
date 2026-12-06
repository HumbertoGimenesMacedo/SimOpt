/// @file
/// gamma from the exact constants of the gradient-error bound (Sec. 4.1): H.12 by construction.
///
/// The problem supplies D_R, D_psi with ||g~ - grad F|| <= D_R ||R|| + D_psi ||r_psi|| for ANY
/// residuals (Problem::errorConstants). At a certified iteration ARTEA has ||R|| <= gamma_1 ||g~||
/// and ||r_psi|| <= gamma_2 ||g~||, so with
///
///     gamma_1 = zh w / D_R,  gamma_2 = zh (1 - w) / D_psi,  zh = zeta / (1 + zeta),
///
/// ||e|| <= zh ||g~|| <= zh (||grad F|| + ||e||), i.e. ||e|| <= zeta ||grad F||: H.12 holds exactly,
/// at every certified iteration, k = 0 included. The split w in (0, 1) does not affect the
/// guarantee; it minimizes solver cost, w = a_R / (a_R + a_psi) with a = seconds per decade of
/// residual reduction. Warm-started solves reduce their residuals by similar factors per
/// iteration, so a_R : a_psi is taken as the ratio of the run's cumulative solver work: flops counted
/// by the kernels (cost_split = "work", deterministic: a run is reproducible bit for bit), or
/// wall-clock seconds ("measured", which makes the iterates depend on the machine's timing);
/// "equal": w = 1/2, the split of the thesis.
///
/// Problems with a gradient bilinear in (u, psi) (the ODE) add a second-order term
/// q ||R|| (s ||R|| + ||r||) <= q gamma_1 (s gamma_1 + gamma_2) ||g~||^2; the gammas are scaled
/// down by the factor that keeps the total within zh ||g~||, with ||g~_k|| bounded by
/// 2 max(||g~_{k-1}||, ||grad F(z_c)||) (a miss is counted; none expected). Their constants depend on
/// z: they are computed at an anchor z_c, and at later iterates the problem's rigorous perturbation
/// bounds (ErrorConstants::near, O(1) work) are used instead, until those exceed the anchor's
/// constants by the factor 1 + max_inflation; then z becomes the new anchor. Every gamma is thus
/// computed from constants that are valid upper bounds at the current z.
#pragma once

#include "simopt/oracle/tolerance.hpp"

namespace simopt::oracle {

class CertifiedGamma final : public ToleranceController {
public:
    struct Options {
        double safety = 0.5;                 ///< zeta = safety * c1'/c2'
        std::string costSplit = "work";  ///< "work" | "measured" | "equal"
        /// new anchor when the perturbation bounds exceed the anchor's constants by this factor
        double maxInflation = 0.3;
    };
    CertifiedGamma(const problems::Problem& p, Options o);
    ToleranceTargets targets(const OracleRequest& req, ProbeContext& probe) override;
    void observe(const OracleResult& r) override;
    std::string describe() const override;

    double dR() const { return c_.state; }
    double dPsi() const { return c_.adjoint; }
    double weightR() const { return wR_; }
    long recomputations() const { return recomputations_; }
    long gradientBoundMisses() const { return misses_; }
    double constantsSeconds() const { return constantsSeconds_; }

private:
    const problems::Problem& p_;
    Options o_;
    problems::ErrorConstants c_;    ///< at the anchor zc_
    problems::ErrorConstants cur_;  ///< valid at the current z
    bool have_ = false;
    double wR_ = 0.5;
    double secR_ = 0.0, secPsi_ = 0.0;  ///< cumulative cost (flops or seconds)
    Vec zc_;                 ///< z at which c_ was computed
    double gBound_ = 0.0;    ///< bound on ||g~_k|| used for the quadratic term
    long recomputations_ = 0, misses_ = 0;
    double constantsSeconds_ = 0.0;
};

}  // namespace simopt::oracle
