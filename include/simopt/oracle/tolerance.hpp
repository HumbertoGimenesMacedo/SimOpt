/// @file
/// How ARTEA chooses gamma_1 and gamma_2 (eq. 4.2, Obs. 4.1). Strategy pattern.
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>

#include "simopt/oracle/oracle.hpp"

namespace simopt::oracle {

struct ToleranceTargets {
    double gamma1, gamma2;
    std::optional<double> tauR0, tauPsi0;  ///< optional tolerances for the first solve of iteration k
};

/// A gradient at prescribed tolerances, computed by the oracle on request (used for calibration).
struct GradientSample {
    Vec grad;
    double gradNorm = kNaN, stateResidual = kNaN, adjointResidual = kNaN;
    double stateInitialResidual = kNaN, adjointInitialResidual = kNaN;
    double stateSeconds = 0.0, adjointSeconds = 0.0;
    long stateIters = 0, adjointIters = 0;
    bool ok = false;
};
struct ProbeRequest {
    double tauR = 1.0, tauPsi = 1.0;
    bool resetState = false, resetAdjoint = false;  ///< cold start (zero guess) for that equation
    bool skipAdjoint = false;
};
/// Solves in a dedicated probe workspace (the run's warm starts are never disturbed).
/// Without a reset, each equation continues from its previous probe approximation.
class ProbeContext {
public:
    virtual ~ProbeContext() = default;
    virtual GradientSample sample(const Vec& z, const ProbeRequest& r) = 0;
    virtual double floorR() const = 0;
    virtual double floorPsi() const = 0;
    /// Seconds the controller spent on its own work (counted as probe time of the evaluation).
    virtual void chargeOverhead(double /*seconds*/) {}
};

class ToleranceController {
public:
    virtual ~ToleranceController() = default;
    virtual ToleranceTargets targets(const OracleRequest& req, ProbeContext& probe) = 0;
    /// Feedback after each evaluation (measured costs, residuals).
    virtual void observe(const OracleResult&) {}
    virtual std::string describe() const = 0;
};

/// Constant gamma (Sec. 7.1): (60, 3) for IGD; (1e-3, 1e-3) or (1e-1, 1e-1) for IBFGS.
class FixedGamma final : public ToleranceController {
public:
    FixedGamma(double g1, double g2);
    ToleranceTargets targets(const OracleRequest&, ProbeContext&) override { return {g1_, g2_, {}, {}}; }
    std::string describe() const override;

private:
    double g1_, g2_;
};

/// gamma_{i,k} = gamma_i * phi(k) with phi(k) -> 0 (Obs. 4.1, Fig. 7.10).
class ScheduledGamma final : public ToleranceController {
public:
    ScheduledGamma(double g1, double g2, std::function<double(int)> phi, std::string label);
    ToleranceTargets targets(const OracleRequest& req, ProbeContext&) override;
    std::string describe() const override { return "scheduled(" + label_ + ")"; }

private:
    double g1_, g2_;
    std::function<double(int)> phi_;
    std::string label_;
};

}  // namespace simopt::oracle
