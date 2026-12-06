/// @file
/// Input layer: a run is described by one JSON document. Presets are JSON defaults; the user's
/// file and --set overrides are merged on top (RFC 7386 merge patch), and the fully resolved
/// document is stored with the results, so every run can be reproduced exactly.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "simopt/instrument/events.hpp"
#include "simopt/optim/igdmd.hpp"
#include "simopt/oracle/oracle.hpp"
#include "simopt/problems/problem.hpp"

namespace simopt::app {

using json = nlohmann::json;

/// Defaults for (preset, problem type, method). preset: "thesis" | "recommended";
/// problem: "ode" | "laplace"; method: "gd" | "igd" | "ibfgs".
json presetDefaults(const std::string& preset, const std::string& problem, const std::string& method);

/// Throws ConfigError for any key of the user document the builder does not read (with the
/// closest valid key as a suggestion). `defaults` supplies the types the user left out.
void checkKnownKeys(const json& user, const json& defaults);

/// user document (+ overrides "a.b.c=value") -> fully resolved configuration.
json resolve(const json& user, const std::vector<std::string>& overrides = {});

/// Applies "path.to.key=value" (value parsed as JSON, or taken as a string).
void applyOverride(json& doc, const std::string& assignment);

/// The object graph of one run, built from a resolved configuration (Builder).
struct Experiment {
    json config;
    std::unique_ptr<problems::Problem> problem;
    std::unique_ptr<oracle::GradientOracle> oracle;
    std::unique_ptr<optim::Igdmd> optimizer;
    Vec z0;
};

std::unique_ptr<problems::Problem> buildProblem(const json& problemCfg);
Experiment build(const json& resolved, const instrument::EventBus* bus);

}  // namespace simopt::app
