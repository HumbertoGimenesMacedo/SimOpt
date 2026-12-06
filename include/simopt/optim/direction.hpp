/// @file
/// Search directions of IGDM-D (thesis, Ch. 6 and Sec. 7.1).
///
/// Any direction rule may be used: H8Safeguard (a Decorator) enforces (5.10a)-(5.10b) on whatever
/// the inner rule proposes, so the convergence theory (Theorem 6.4 ff.) is unchanged.
#pragma once

#include <memory>
#include <string>

#include "simopt/core/types.hpp"

namespace simopt::optim {

struct IterState {
    int k;
    const Vec& z;
    const Vec& grad;   ///< inexact gradient g~_k
    double gradNorm;
};

/// Extra information available when a (s, y) pair is observed.
struct PairInfo {
    double gradNorm;      ///< ||g~_{k+1}||
    double prevGradNorm;  ///< ||g~_k||
    double zeta;          ///< admissible relative gradient error (H.12)
};

class DirectionRule {
public:
    virtual ~DirectionRule() = default;
    virtual void propose(const IterState& it, Vec& s) = 0;
    /// s = z_{k+1} - z_k (the step actually taken), y = g~_{k+1} - g~_k. Called before propose().
    virtual void observe(const Vec& /*s*/, const Vec& /*y*/, const PairInfo&) {}
    /// Told by the safeguard whether the last proposal was used or replaced by -g~.
    virtual void feedback(bool /*fallback*/) {}
    virtual std::string describe() const = 0;
};

/// IGD: s = -g~ (eq. 7.1).
class SteepestDescent final : public DirectionRule {
public:
    void propose(const IterState& it, Vec& s) override;
    std::string describe() const override { return "steepest_descent"; }
};

// ---------------------------------------------------------------- BFGS (eq. 7.2)

enum class CurvaturePolicy {
    SkipIfNotPositive,  ///< update iff s'y > eps ||s|| ||y|| (plain BFGS; `thesis`)
    NoiseAwareSkip,     ///< update iff s'y > kappa ||s|| zeta/(1-zeta) (||g~_k|| + ||g~_{k+1}||)
    PowellDamping,      ///< damped update (Powell, 1978) in the form appropriate for H: s~ = theta s + (1-theta) H y
    LegacyHeuristic     ///< NOT from the literature: the pre-2.0 code's rule (y <- theta y + (1-theta) H y with an
                        ///< adaptive factor in [0.2, 0.85]; steepest descent after a skipped update). Kept only to
                        ///< reproduce results obtained with that code.
};
enum class InitialScaling {
    Identity,    ///< H0 = I (`thesis`)
    ShannoPhua   ///< H0 = (s'y / y'y) I before the first update (Shanno & Phua, 1978)
};

struct BfgsOptions {
    CurvaturePolicy curvature = CurvaturePolicy::SkipIfNotPositive;
    double eps = 1.4901161193847656e-08;  ///< sqrt(machine eps), threshold of SkipIfNotPositive
    double kappa = 2.0;                   ///< NoiseAwareSkip margin
    double powellDelta = 0.2;             ///< PowellDamping: enforce s~'y >= delta y'Hy
    InitialScaling h0 = InitialScaling::Identity;
    int resetAfterFallbacks = 30;         ///< H <- H0 after this many consecutive fallbacks (0: never)
};

class Bfgs final : public DirectionRule {
public:
    Bfgs(std::size_t n, BfgsOptions opt);
    void propose(const IterState& it, Vec& s) override;
    void observe(const Vec& s, const Vec& y, const PairInfo& info) override;
    void feedback(bool fallback) override;
    std::string describe() const override;

    const Mat& inverseHessian() const { return H_; }
    long updates() const { return updates_; }
    long skips() const { return skips_; }
    long resets() const { return resets_; }

private:
    void update(const Vec& s, const Vec& y);  // H <- (I - rho s y')H(I - rho y s') + rho s s'
    std::size_t n_;
    BfgsOptions opt_;
    Mat H_;
    bool scaled_ = false;
    int consecutiveFallbacks_ = 0;
    bool steepestNext_ = false, usedSteepest_ = false;  // LegacyHeuristic only
    long updates_ = 0, skips_ = 0, resets_ = 0;
    Vec Hy_;
};

// ---------------------------------------------------------------- H.8 safeguard

struct H8Params {
    double c1p = 1e-3;   ///< c1' in (5.10a): -g~'s >= c1' ||g~||^2
    double c2p = 1.0;    ///< c2' in (5.10b): ||s|| <= c2' ||g~||
    enum class Length { Normalize, Clip } length = Length::Normalize;  ///< Normalize: ||s|| = c2'||g~|| (Sec. 7.1)
    double c3 = 0.0;     ///< Clip only: lower bound ||s|| >= c3 ||g~||
    enum class TestPoint { AfterLength, BeforeLength } test = TestPoint::AfterLength;
};

class H8Safeguard final : public DirectionRule {
public:
    H8Safeguard(std::unique_ptr<DirectionRule> inner, H8Params p);
    void propose(const IterState& it, Vec& s) override;
    void observe(const Vec& s, const Vec& y, const PairInfo& info) override { inner_->observe(s, y, info); }
    std::string describe() const override;

    /// Largest zeta allowed by H.12 for this rule: zeta < c1'/c2'.
    double maxZeta() const { return p_.c1p / p_.c2p; }
    bool lastWasFallback() const { return lastFallback_; }
    long fallbacks() const { return fallbacks_; }
    const DirectionRule& inner() const { return *inner_; }

private:
    std::unique_ptr<DirectionRule> inner_;
    H8Params p_;
    bool lastFallback_ = false;
    long fallbacks_ = 0;
};

}  // namespace simopt::optim
