// Output layer: records events in memory during the run (outside the timed solves) and writes a
// versioned run directory at the end:
//   run.json          resolved configuration, problem description, summary, build information
//   iterations.csv    one row per recorded iteration (log-spaced decimation by default)
//   measurements.csv  measured points and targets
//   field_u.csv       final state (optional)
// The Python package simopt_analysis reads only these files.
#pragma once

#include <string>
#include <vector>

#include "simopt/app/config.hpp"

namespace simopt::app {

struct IterationRow {
    int k;
    double elapsed, objective, gradNorm, step;
    bool fallback, certified;
    int stateSolves, adjointSolves;
    long stateIters, adjointIters;
    double stateResidual, adjointResidual, tauR, tauPsi, gamma1, gamma2;
    double h12 = oracle::kNaN;  ///< ||g~ - grad F|| / ||grad F|| (diagnostic, optional)
};

class IterationRecorder final : public instrument::EventSink {
public:
    /// every = 0: log-spaced (all k < 1000, then ~900 per decade); every = n: each n-th iteration.
    /// With a problem and checkEvery = n > 0, every n-th recorded row also gets the H.12 ratio
    /// against a tight reference gradient (diagnostic: adds solves inside the timed loop).
    explicit IterationRecorder(long every = 0, const problems::Problem* problem = nullptr, long checkEvery = 0)
        : every_(every), problem_(problem), checkEvery_(checkEvery) {}
    bool wantsIteration(int k) const override { return keep(k); }
    void onIteration(const instrument::IterationEvent& e) override;
    const std::vector<IterationRow>& rows() const { return rows_; }

private:
    bool keep(int k) const;
    long every_;
    const problems::Problem* problem_;
    long checkEvery_;
    std::vector<IterationRow> rows_;
};

struct RunOutput {
    instrument::RunSummary summary;
    json record;  ///< contents of run.json
};

/// Builds, runs and (if output.dir is set) writes the run directory.
RunOutput runExperiment(const json& resolved, bool verbose = true);

/// Central finite differences vs adjoint gradient at z0 (tight tolerances).
json checkGradient(const json& resolved, double tol = 1e-12);

json buildInfo();

}  // namespace simopt::app
