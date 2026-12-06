#include "simopt/app/config.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <sstream>

#include "simopt/oracle/artea.hpp"
#include "simopt/oracle/calibrated_gamma.hpp"
#include "simopt/oracle/certified_gamma.hpp"
#include "simopt/oracle/curvature.hpp"
#include "simopt/problems/laplace2d.hpp"
#include "simopt/problems/second_order_ode.hpp"

namespace simopt::app {

namespace {

InitialGuess parseGuess(const std::string& s) {
    if (s == "zero") return InitialGuess::Zero;
    if (s == "boundary") return InitialGuess::BoundaryInterpolation;
    if (s == "previous") return InitialGuess::Previous;
    throw ConfigError("unknown initial guess '" + s + "' (zero | boundary | previous)");
}

template <class T>
T get(const json& j, const char* key) {
    if (!j.contains(key)) throw ConfigError(std::string("missing configuration key '") + key + "'");
    return j.at(key).get<T>();
}

}  // namespace

// ------------------------------------------------------------------------------------ presets

json presetDefaults(const std::string& preset, const std::string& problem, const std::string& method) {
    require(preset == "thesis" || preset == "recommended", "preset must be 'thesis' or 'recommended'");
    require(problem == "ode" || problem == "laplace", "problem.type must be 'ode' or 'laplace'");
    require(method == "gd" || method == "igd" || method == "ibfgs", "method must be gd | igd | ibfgs");
    const bool thesis = preset == "thesis";
    json c;
    c["schema_version"] = 1;
    c["preset"] = preset;
    c["method"] = method;

    // ---- problem (Sec. 7.2.1 / 7.3.1) ----
    if (problem == "ode") {
        c["problem"] = {{"type", "ode"},
                        {"M", 64},
                        {"nP", 12},
                        {"z_ref", {1, -3, -4, 1, 1, 5, 0, 0}},
                        {"lambda", 10.0},
                        {"lambda_target", 1.0},
                        {"omega", "thesis"},
                        {"state_guess", thesis ? "boundary" : "previous"},
                        {"adjoint_guess", "previous"}};
        c["z0"] = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};
    } else {
        c["problem"] = {{"type", "laplace"},
                        {"M", 64},
                        {"degree", 2},
                        {"z_ref", {0.0, 1.0, -1.0}},
                        {"nu", 4},
                        {"seed", 1},
                        {"n_alpha", 5},
                        {"alpha_range", "thesis"},
                        {"state_guess", "previous"},
                        {"adjoint_guess", thesis ? "zero" : "previous"},
                        {"gmres_restart", thesis ? json("legacy_adaptive") : json(6)},  // E03b
                        {"gmres_max_restarts", 500},
                        {"gmres_reorth", "always"},
                        {"precond_omega", thesis ? "legacy_fit" : "line_sor"}};
        c["z0"] = {0.5, 1.0, 0.25};
    }

    // ---- oracle (Sec. 7.1) ----
    if (method == "gd") {
        c["oracle"] = {{"type", "fixed_tolerance"}, {"tau_R", 1e-9}, {"tau_psi", 1e-9}};
    } else {
        double g1 = 60.0, g2 = 3.0;
        if (method == "ibfgs") g1 = g2 = (problem == "ode") ? 1e-3 : 1e-1;
        c["oracle"] = {{"type", "artea"},
                       {"gamma", {{"type", "fixed"}, {"gamma1", g1}, {"gamma2", g2}}},
                       {"rho_R", 0.5},
                       {"rho_psi", 0.1},
                       {"floor_R", 1e-9},
                       {"floor_psi", 1e-9},
                       {"ceil_R", "initial"},
                       {"ceil_psi", "initial"},
                       {"max_state_tries", 20},
                       {"max_adjoint_tries", 20}};
    }

    // ---- direction (Sec. 7.1) ----
    json h8 = {{"c1p", 1e-3}, {"c2p", 1.0}, {"length", "normalize"}, {"test", "after"}, {"c3", 0.0}};
    if (method == "ibfgs") {
        c["direction"] = {{"type", "bfgs"},
                          {"curvature", "skip_if_not_positive"},
                          {"kappa", 2.0},
                          {"h0", "identity"},
                          {"reset_after_fallbacks", 30},
                          {"h8", h8}};
    } else {
        h8["c1p"] = 1.0;  // s = -g~ satisfies (5.10a)-(5.10b) with c1' = c2' = 1
        c["direction"] = {{"type", "steepest_descent"}, {"h8", h8}};
    }

    c["step"] = {{"type", "constant"}, {"t", "auto"}, {"b", 1.0}};

    // ---- recommended: every free constant chosen so that H.8, H.12 and H.13 hold together ----
    // (values set by the studies in experiments/, see docs/PARAMETERS.md)
    if (!thesis) {
        // gamma from the exact error constants (certified): H.12 holds at every iteration. The
        // safety factor (zeta = safety c1'/c2') and c1' are the fastest of E09d (M = 32, 48, 64).
        const bool ode = problem == "ode";
        if (method == "igd")
            c["oracle"]["gamma"] = {{"type", "certified"}, {"zeta_safety", ode ? 0.15 : 0.3},
                                    {"cost_split", "work"}, {"max_inflation", 0.3}};
        if (method == "ibfgs") {
            c["oracle"]["gamma"] = {{"type", "certified"}, {"zeta_safety", ode ? 0.1 : 0.5},
                                    {"cost_split", "work"}, {"max_inflation", 0.3}};
            c["direction"]["h8"]["c1p"] = ode ? 0.8 : 0.2;
            c["direction"]["curvature"] = "skip_if_not_positive";  // E05, E05c
            c["direction"]["h0"] = "identity";
        }
        c["step"] = {{"type", "theory"}, {"theta", "auto"}, {"adapt", "auto"}, {"lipschitz", "hessian"}, {"zeta", "auto"}};
    }
    c["stop"] = {{"grad_tol", 1e-6}, {"max_iters", 100000000}, {"max_time", 86400.0},
                 {"divergence_factor", 100.0}, {"stop_if_not_certified", false}};
    c["output"] = {{"dir", ""}, {"iterations", true}, {"every", "auto"}, {"fields", true},
                   {"reference_gradient", true}, {"check_h12_every", 0}, {"snapshots", 0}};
    return c;
}

// ----------------------------------------------------------------------------- resolution

void applyOverride(json& doc, const std::string& assignment) {
    const auto eq = assignment.find('=');
    require(eq != std::string::npos && eq > 0, "override must look like key.sub=value: " + assignment);
    const std::string path = assignment.substr(0, eq), raw = assignment.substr(eq + 1);
    json value;
    try {
        value = json::parse(raw);
    } catch (...) {
        value = raw;
    }
    json* node = &doc;
    std::stringstream ss(path);
    std::string part;
    std::vector<std::string> parts;
    while (std::getline(ss, part, '.')) parts.push_back(part);
    for (std::size_t i = 0; i + 1 < parts.size(); ++i) node = &(*node)[parts[i]];
    (*node)[parts.back()] = value;
}

// ------------------------------------------------------------------------- known keys

namespace {

using KeySet = std::set<std::string>;

/// Every key the builder reads, per section. A key outside these sets is a typo or an option
/// that does not exist; it is rejected instead of being silently ignored.
const KeySet& sectionKeys(const std::string& section, const std::string& variant) {
    static const std::map<std::string, KeySet> keys = {
        {"", {"schema_version", "preset", "method", "problem", "z0", "oracle", "direction", "step", "stop",
              "output", "label"}},
        {"problem/ode", {"type", "M", "nP", "z_ref", "lambda", "lambda_target", "omega", "state_guess",
                         "adjoint_guess"}},
        {"problem/laplace", {"type", "M", "degree", "z_ref", "nu", "seed", "n_alpha", "alpha_range", "state_guess",
                             "adjoint_guess", "gmres_restart", "gmres_max_restarts", "gmres_reorth",
                             "precond_omega"}},
        {"oracle", {"type", "tau_R", "tau_psi", "gamma", "rho_R", "rho_psi", "floor_R", "floor_psi", "ceil_R",
                    "ceil_psi", "initial_tau_R", "initial_tau_psi", "max_state_tries", "max_adjoint_tries"}},
        {"gamma/fixed", {"type", "gamma1", "gamma2"}},
        {"gamma/scheduled", {"type", "gamma1", "gamma2", "schedule", "p"}},
        {"gamma/calibrated", {"type", "zeta_safety", "error_feedback", "feedback_target", "d_margin",
                              "first_probe_gap", "probe_growth", "loose_factor", "gamma_min", "gamma_max",
                              "max_change", "cost_split"}},
        {"gamma/certified", {"type", "zeta_safety", "cost_split", "max_inflation"}},
        {"direction", {"type", "curvature", "kappa", "powell_delta", "h0", "reset_after_fallbacks", "h8"}},
        {"h8", {"c1p", "c2p", "length", "test", "c3"}},
        // *_value: resolved values written back by build(), so a run's own config can be re-run
        {"step", {"type", "t", "b", "theta", "adapt", "lipschitz", "zeta", "theta_value", "adapt_value",
                  "zeta_value", "factor_value", "t_value"}},
        {"stop", {"grad_tol", "max_iters", "max_time", "divergence_factor", "stop_if_not_certified"}},
        {"output", {"dir", "iterations", "every", "fields", "reference_gradient", "check_h12_every", "snapshots"}},
    };
    const std::string id = variant.empty() ? section : section + "/" + variant;
    const auto it = keys.find(id);
    if (it == keys.end()) throw ConfigError("unknown " + section + " type '" + variant + "'");
    return it->second;
}

/// Optimal-string-alignment distance: Levenshtein plus transposition of adjacent characters
/// (the most common typo: "stpo" -> "stop").
std::size_t editDistance(const std::string& a, const std::string& b) {
    const std::size_t n = a.size(), m = b.size();
    std::vector<std::vector<std::size_t>> d(n + 1, std::vector<std::size_t>(m + 1));
    for (std::size_t i = 0; i <= n; ++i) d[i][0] = i;
    for (std::size_t j = 0; j <= m; ++j) d[0][j] = j;
    for (std::size_t i = 1; i <= n; ++i)
        for (std::size_t j = 1; j <= m; ++j) {
            d[i][j] = std::min({d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1)});
            if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1])
                d[i][j] = std::min(d[i][j], d[i - 2][j - 2] + 1);
        }
    return d[n][m];
}

void checkObject(const json& obj, const std::string& path, const KeySet& allowed) {
    if (!obj.is_object()) return;
    for (const auto& [key, value] : obj.items()) {
        if (allowed.count(key)) continue;
        std::string best;
        std::size_t bestD = 3;  // suggest only close matches
        for (const auto& k : allowed) {
            const std::size_t dd = editDistance(key, k);
            if (dd < bestD) bestD = dd, best = k;
        }
        const std::string full = path.empty() ? key : path + "." + key;
        std::string msg = "unknown configuration key '" + full + "'";
        if (!best.empty()) msg += " (did you mean '" + (path.empty() ? best : path + "." + best) + "'?)";
        throw ConfigError(msg);
    }
}

std::string typeOf(const json& user, const json& defaults, const char* key) {
    if (user.is_object() && user.contains(key) && user[key].is_string()) return user[key].get<std::string>();
    return defaults.contains(key) && defaults[key].is_string() ? defaults[key].get<std::string>() : std::string();
}

}  // namespace

void checkKnownKeys(const json& u, const json& d) {
    checkObject(u, "", sectionKeys("", ""));
    auto sec = [&](const char* k) -> const json& {
        static const json empty = json::object();
        return u.contains(k) ? u[k] : empty;
    };
    checkObject(sec("problem"), "problem", sectionKeys("problem", typeOf(sec("problem"), d.at("problem"), "type")));
    checkObject(sec("oracle"), "oracle", sectionKeys("oracle", ""));
    if (sec("oracle").contains("gamma")) {
        const json& dg = d.at("oracle").contains("gamma") ? d["oracle"]["gamma"] : json::object();
        const json& ug = u["oracle"]["gamma"];
        checkObject(ug, "oracle.gamma", sectionKeys("gamma", typeOf(ug, dg, "type")));
    }
    checkObject(sec("direction"), "direction", sectionKeys("direction", ""));
    if (sec("direction").contains("h8")) checkObject(u["direction"]["h8"], "direction.h8", sectionKeys("h8", ""));
    checkObject(sec("step"), "step", sectionKeys("step", ""));
    checkObject(sec("stop"), "stop", sectionKeys("stop", ""));
    checkObject(sec("output"), "output", sectionKeys("output", ""));
}

json resolve(const json& user, const std::vector<std::string>& overrides) {
    json u = user;
    for (const auto& o : overrides) applyOverride(u, o);
    const std::string preset = u.value("preset", std::string("recommended"));
    const std::string method = u.value("method", std::string("ibfgs"));
    require(u.contains("problem") && u["problem"].contains("type"), "configuration needs problem.type");
    const std::string ptype = u["problem"]["type"].get<std::string>();
    json c = presetDefaults(preset, ptype, method);
    checkKnownKeys(u, c);
    // a gamma of another type replaces the preset's instead of merging with its keys
    if (u.contains("oracle") && u["oracle"].contains("gamma") && c["oracle"].contains("gamma") &&
        typeOf(u["oracle"]["gamma"], c["oracle"]["gamma"], "type") != c["oracle"]["gamma"].value("type", ""))
        c["oracle"]["gamma"] = json::object();
    c.merge_patch(u);
    return c;
}

// -------------------------------------------------------------------------------- builder

std::unique_ptr<problems::Problem> buildProblem(const json& p) {
    const std::string type = get<std::string>(p, "type");
    if (type == "ode") {
        problems::SecondOrderOde::Options o;
        o.M = get<int>(p, "M");
        o.nP = get<int>(p, "nP");
        o.zRef = get<Vec>(p, "z_ref");
        o.lambda = get<double>(p, "lambda");
        o.lambdaTarget = get<double>(p, "lambda_target");
        const std::string om = get<std::string>(p, "omega");
        require(om == "thesis" || om == "legacy", "problem.omega must be 'thesis' or 'legacy'");
        o.omega = om == "thesis" ? problems::SecondOrderOde::OmegaFormula::Thesis
                                 : problems::SecondOrderOde::OmegaFormula::Legacy;
        o.stateGuess = parseGuess(get<std::string>(p, "state_guess"));
        o.adjointGuess = parseGuess(get<std::string>(p, "adjoint_guess"));
        return std::make_unique<problems::SecondOrderOde>(o);
    }
    if (type == "laplace") {
        problems::Laplace2D::Options o;
        o.M = get<int>(p, "M");
        o.degree = get<int>(p, "degree");
        o.zRef = get<Vec>(p, "z_ref");
        o.nu = get<int>(p, "nu");
        o.seed = get<std::uint64_t>(p, "seed");
        o.nAlpha = get<int>(p, "n_alpha");
        const std::string ar = get<std::string>(p, "alpha_range");
        require(ar == "thesis" || ar == "legacy", "problem.alpha_range must be 'thesis' or 'legacy'");
        o.alphaRange = ar == "thesis" ? problems::Laplace2D::AlphaRange::Thesis : problems::Laplace2D::AlphaRange::Legacy;
        o.stateGuess = parseGuess(get<std::string>(p, "state_guess"));
        o.adjointGuess = parseGuess(get<std::string>(p, "adjoint_guess"));
        const json& rs = p.at("gmres_restart");
        if (rs.is_string()) {
            require(rs.get<std::string>() == "legacy_adaptive", "gmres_restart: integer or 'legacy_adaptive'");
            o.restart.kind = linalg::GmresRestart::Kind::LegacyAdaptive;
        } else {
            o.restart.kind = linalg::GmresRestart::Kind::Fixed;
            o.restart.m = rs.get<int>();
            require(o.restart.m >= 1 && o.restart.m <= linalg::kMaxRestart, "gmres_restart must be in [1, 64]");
        }
        o.restart.maxRestarts = get<int>(p, "gmres_max_restarts");
        const std::string ro = p.value("gmres_reorth", std::string("always"));
        require(ro == "always" || ro == "selective", "gmres_reorth: always | selective");
        o.restart.reorth = ro == "always" ? linalg::GmresRestart::Reorth::Always : linalg::GmresRestart::Reorth::Selective;
        const json& po = p.at("precond_omega");
        if (po.is_string()) {
            const std::string s = po.get<std::string>();
            require(s == "line_sor" || s == "legacy_fit", "problem.precond_omega: number | line_sor | legacy_fit");
            o.precondRule = s == "line_sor" ? problems::Laplace2D::Options::PrecondOmega::LineSor
                                            : problems::Laplace2D::Options::PrecondOmega::LegacyFit;
        } else {
            o.precondOmega = po.get<double>();
            require(o.precondOmega > 0.0 && o.precondOmega < 2.0, "problem.precond_omega must be in (0, 2)");
        }
        return std::make_unique<problems::Laplace2D>(o);
    }
    throw ConfigError("unknown problem type '" + type + "'");
}

namespace {

std::unique_ptr<oracle::ToleranceController> buildGamma(const json& g, const problems::Problem& prob) {
    const std::string type = get<std::string>(g, "type");
    if (type == "fixed") return std::make_unique<oracle::FixedGamma>(get<double>(g, "gamma1"), get<double>(g, "gamma2"));
    if (type == "scheduled") {
        const std::string kind = get<std::string>(g, "schedule");
        const double p = g.value("p", 0.5);
        std::function<double(int)> phi;
        if (kind == "power") phi = [p](int k) { return std::pow(k + 1.0, -p); };
        else if (kind == "log") phi = [](int k) { return 1.0 / std::log(std::exp(1.0) + k); };
        else if (kind == "loglog") phi = [](int k) { return 1.0 / std::log(std::log(std::exp(std::exp(1.0)) + k)); };
        else throw ConfigError("gamma.schedule must be power | log | loglog");
        return std::make_unique<oracle::ScheduledGamma>(get<double>(g, "gamma1"), get<double>(g, "gamma2"), phi, kind);
    }
    if (type == "calibrated") {
        oracle::CalibratedGamma::Options o;
        o.safety = g.value("zeta_safety", o.safety);
        o.errorFeedback = g.value("error_feedback", o.errorFeedback);
        o.feedbackTarget = g.value("feedback_target", o.feedbackTarget);
        o.dMargin = g.value("d_margin", o.dMargin);
        o.firstProbeGap = g.value("first_probe_gap", o.firstProbeGap);
        o.probeGrowth = g.value("probe_growth", o.probeGrowth);
        o.looseFactor = g.value("loose_factor", o.looseFactor);
        o.gammaMin = g.value("gamma_min", o.gammaMin);
        o.gammaMax = g.value("gamma_max", o.gammaMax);
        o.maxChange = g.value("max_change", o.maxChange);
        o.costSplit = g.value("cost_split", o.costSplit);
        return std::make_unique<oracle::CalibratedGamma>(o);
    }
    if (type == "certified") {
        oracle::CertifiedGamma::Options o;
        o.safety = g.value("zeta_safety", o.safety);
        o.costSplit = g.value("cost_split", o.costSplit);
        o.maxInflation = g.value("max_inflation", o.maxInflation);
        require(o.maxInflation >= 0.0, "certified gamma: max_inflation must be >= 0");
        return std::make_unique<oracle::CertifiedGamma>(prob, o);
    }
    throw ConfigError("unknown gamma type '" + type + "' (fixed | scheduled | calibrated | certified)");
}

optim::H8Params parseH8(const json& h) {
    optim::H8Params p;
    p.c1p = get<double>(h, "c1p");
    p.c2p = get<double>(h, "c2p");
    const std::string len = get<std::string>(h, "length");
    require(len == "normalize" || len == "clip", "h8.length must be normalize | clip");
    p.length = len == "normalize" ? optim::H8Params::Length::Normalize : optim::H8Params::Length::Clip;
    p.c3 = h.value("c3", 0.0);
    const std::string t = h.value("test", std::string("after"));
    require(t == "after" || t == "before", "h8.test must be after | before");
    p.test = t == "after" ? optim::H8Params::TestPoint::AfterLength : optim::H8Params::TestPoint::BeforeLength;
    return p;
}

double tolOr(const json& o, const char* key) {  // number | "initial" (NaN, resolved by ARTEA) | "none"
    if (!o.contains(key)) return oracle::kNaN;
    const json& v = o.at(key);
    if (v.is_string()) {
        const std::string t = v.get<std::string>();
        require(t == "initial" || t == "none", std::string("oracle.") + key + ": number | initial | none");
        return t == "none" ? 1e300 : oracle::kNaN;
    }
    return v.get<double>();
}

}  // namespace

Experiment build(const json& c, const instrument::EventBus* bus) {
    Experiment e;
    e.config = c;
    e.problem = buildProblem(c.at("problem"));
    e.z0 = get<Vec>(c, "z0");
    require(e.z0.size() == e.problem->designDim(), "z0 has the wrong dimension for this problem");

    // ---- oracle ----
    const json& oc = c.at("oracle");
    const std::string otype = get<std::string>(oc, "type");
    if (otype == "fixed_tolerance") {
        e.oracle = std::make_unique<oracle::FixedToleranceOracle>(*e.problem, get<double>(oc, "tau_R"), get<double>(oc, "tau_psi"));
    } else if (otype == "artea") {
        oracle::ArteaParams prm;
        prm.rhoR = get<double>(oc, "rho_R");
        prm.rhoPsi = get<double>(oc, "rho_psi");
        prm.floorR = get<double>(oc, "floor_R");
        prm.floorPsi = get<double>(oc, "floor_psi");
        prm.ceilR = tolOr(oc, "ceil_R");
        prm.ceilPsi = tolOr(oc, "ceil_psi");
        prm.initialTolR = tolOr(oc, "initial_tau_R");
        prm.initialTolPsi = tolOr(oc, "initial_tau_psi");
        prm.maxStateTries = get<int>(oc, "max_state_tries");
        prm.maxAdjointTries = get<int>(oc, "max_adjoint_tries");
        e.oracle = std::make_unique<oracle::ArteaOracle>(*e.problem, buildGamma(oc.at("gamma"), *e.problem), prm);
    } else {
        throw ConfigError("unknown oracle type '" + otype + "' (artea | fixed_tolerance)");
    }

    // ---- direction ----
    const json& dc = c.at("direction");
    const std::string dtype = get<std::string>(dc, "type");
    std::unique_ptr<optim::DirectionRule> inner;
    if (dtype == "steepest_descent") {
        inner = std::make_unique<optim::SteepestDescent>();
    } else if (dtype == "bfgs") {
        optim::BfgsOptions b;
        const std::string cur = get<std::string>(dc, "curvature");
        if (cur == "skip_if_not_positive") b.curvature = optim::CurvaturePolicy::SkipIfNotPositive;
        else if (cur == "noise_aware_skip") b.curvature = optim::CurvaturePolicy::NoiseAwareSkip;
        else if (cur == "powell_damping") b.curvature = optim::CurvaturePolicy::PowellDamping;
        else if (cur == "legacy_heuristic") b.curvature = optim::CurvaturePolicy::LegacyHeuristic;
        else throw ConfigError("direction.curvature: skip_if_not_positive | noise_aware_skip | powell_damping | legacy_heuristic");
        b.kappa = dc.value("kappa", b.kappa);
        b.powellDelta = dc.value("powell_delta", b.powellDelta);
        const std::string h0 = get<std::string>(dc, "h0");
        require(h0 == "identity" || h0 == "shanno_phua", "direction.h0: identity | shanno_phua");
        b.h0 = h0 == "identity" ? optim::InitialScaling::Identity : optim::InitialScaling::ShannoPhua;
        b.resetAfterFallbacks = get<int>(dc, "reset_after_fallbacks");
        inner = std::make_unique<optim::Bfgs>(e.problem->designDim(), b);
    } else {
        throw ConfigError("unknown direction type '" + dtype + "' (steepest_descent | bfgs)");
    }
    auto dir = std::make_unique<optim::H8Safeguard>(std::move(inner), parseH8(dc.at("h8")));

    // ---- step (Sec. 7.1: inversely proportional to the number of measurements) ----
    const json& sc = c.at("step");
    optim::StepRule step;
    const std::string stype = get<std::string>(sc, "type");
    require(stype == "constant" || stype == "diminishing" || stype == "theory",
            "step.type: constant | diminishing | theory");
    step.kind = stype == "constant"      ? optim::StepRule::Kind::Constant
                : stype == "diminishing" ? optim::StepRule::Kind::Diminishing
                                         : optim::StepRule::Kind::Theory;
    step.b = sc.value("b", 1.0);
    if (step.kind == optim::StepRule::Kind::Theory) {
        // zeta of H.12 that the oracle guarantees: 0 for (essentially) exact gradients, the
        // calibrated target for ARTEA with CalibratedGamma; fixed gammas do not determine it.
        const optim::H8Params h8 = parseH8(dc.at("h8"));
        double zeta = 0.0;
        if (sc.contains("zeta") && sc["zeta"].is_number()) {
            zeta = sc["zeta"].get<double>();
        } else if (otype == "artea") {
            const json& g = oc.at("gamma");
            const std::string gt = get<std::string>(g, "type");
            require(gt == "calibrated" || gt == "certified",
                    "step.type = theory with a fixed or scheduled gamma: give step.zeta (H.12 constant)");
            const double defSafety = gt == "certified" ? oracle::CertifiedGamma::Options{}.safety
                                                       : oracle::CalibratedGamma::Options{}.safety;
            zeta = g.value("zeta_safety", defSafety) * h8.c1p / h8.c2p;  // the same zeta as the controller's
        }
        step.zeta = zeta;
        step.factor = optim::admissibleStepFactor(h8.c1p, h8.c2p, zeta);
        // theta < 1 leaves room for gamma > 0 in H.13 and for the error of the estimated L, which
        // is a lower bound of the Lipschitz constant on the level set unless F is quadratic.
        // "auto" (E06): 0.99 with exact L (quadratic F, nothing to re-estimate), otherwise 0.9 and
        // scheduled re-estimates (at 0.99 GD diverges on the ODE: L grows ~3 % along the path).
        const bool exactL = e.problem->constantHessian();
        const json& th = sc.at("theta");
        if (th.is_string()) {
            require(th.get<std::string>() == "auto", "step.theta: number in (0, 1) or 'auto'");
            step.theta = exactL ? 0.99 : 0.9;
        } else {
            step.theta = th.get<double>();
        }
        require(step.theta > 0 && step.theta < 1, "step.theta must be in (0, 1) (H.13 needs gamma > 0)");
        const json ad = sc.value("adapt", json(true));
        if (ad.is_string()) {
            require(ad.get<std::string>() == "auto", "step.adapt: true | false | 'auto'");
            step.adapt = !exactL;
        } else {
            step.adapt = ad.get<bool>();
        }
        e.config["step"]["theta_value"] = step.theta;
        e.config["step"]["adapt_value"] = step.adapt;
        const json& L = sc.at("lipschitz");
        if (L.is_number()) {
            step.lipschitz = L.get<double>();
        } else {
            require(L.get<std::string>() == "hessian", "step.lipschitz: number | hessian");
            const problems::Problem* prob = e.problem.get();
            step.lipschitzAt = [prob](const Vec& z) { return oracle::estimateCurvature(*prob, z).lipschitz; };
        }
        e.config["step"]["zeta_value"] = zeta;
        e.config["step"]["factor_value"] = step.factor;
    } else if (sc.at("t").is_string()) {
        const auto ns = static_cast<double>(e.problem->measurements().target.size());
        step.t = (e.problem->name() == "ode") ? 1.15 / c["problem"]["nP"].get<double>() : 3.5 / (ns - 2.0);
    } else {
        step.t = sc.at("t").get<double>();
    }
    if (step.kind != optim::StepRule::Kind::Theory) e.config["step"]["t_value"] = step.t;

    const json& st = c.at("stop");
    optim::StoppingRule stop;
    stop.gradTol = get<double>(st, "grad_tol");
    stop.maxIters = get<long>(st, "max_iters");
    stop.maxSeconds = get<double>(st, "max_time");
    stop.divergenceFactor = get<double>(st, "divergence_factor");
    stop.stopIfNotCertified = get<bool>(st, "stop_if_not_certified");

    e.optimizer = std::make_unique<optim::Igdmd>(*e.oracle, std::move(dir), step, stop, bus);
    return e;
}

}  // namespace simopt::app
