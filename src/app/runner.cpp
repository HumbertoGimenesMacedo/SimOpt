#include "simopt/app/runner.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

#include "simopt/oracle/artea.hpp"
#include "simopt/oracle/calibrated_gamma.hpp"
#include "simopt/oracle/certified_gamma.hpp"
#include "simopt/version.hpp"

namespace simopt::app {

namespace fs = std::filesystem;

// ------------------------------------------------------------------------------- recorder

bool IterationRecorder::keep(int k) const {
    if (every_ > 0) return k % every_ == 0;
    if (k < 1000) return true;
    long step = 1;
    for (long v = k; v >= 1000; v /= 10) step *= 10;
    return k % step == 0;  // stride 10^(d-2) in [10^d, 10^(d+1)): 900 rows per decade
}

void IterationRecorder::onIteration(const instrument::IterationEvent& e) {
    const bool last = e.step == 0.0;
    if (!last && !keep(e.k)) return;
    const auto& o = *e.oracle;
    const auto& s = o.stats;
    rows_.push_back({e.k, e.elapsed, e.objective, e.gradNorm, e.step, e.fallback, o.certified,
                     s.stateSolves, s.adjointSolves, s.stateIters, s.adjointIters, s.stateResidual,
                     s.adjointResidual, s.tauR, s.tauPsi, s.gamma1, s.gamma2});
    if (problem_ && checkEvery_ > 0 && (rows_.size() - 1) % static_cast<std::size_t>(checkEvery_) == 0) {
        const auto ref = oracle::referenceGradient(*problem_, *e.z);
        rows_.back().h12 = norm2(o.grad - ref.grad) / ref.gradNorm;
    }
}

// ------------------------------------------------------------------------------- snapshots

SnapshotRecorder::SnapshotRecorder(const problems::Problem& p, const oracle::GradientOracle& o, int perDecade)
    : p_(p), o_(o), perDecade_(perDecade) {
    require(perDecade >= 1, "output.snapshots must be >= 1 (snapshots per decade of iterations)");
}

void SnapshotRecorder::advance(int k) {
    while (next_ <= k) {  // log-spaced, distinct, increasing
        const double v = std::round(std::pow(10.0, static_cast<double>(j_++) / perDecade_));
        if (v > 2e9) {
            next_ = -1;  // past any reachable k
            return;
        }
        next_ = static_cast<int>(v);
    }
}

void SnapshotRecorder::onIteration(const instrument::IterationEvent& e) {
    const bool last = e.step == 0.0;
    if (e.k != next_ && !last) return;
    layout_ = p_.stateField(o_.workspace());
    snaps_.push_back({e.k, e.elapsed, e.objective, e.gradNorm, *e.z, layout_.values});
    layout_.values.clear();
    advance(e.k);
}

// ---------------------------------------------------------------------------------- output

json buildInfo() {
    json b;
    b["simopt_version"] = SIMOPT_VERSION;
    b["git_commit"] = SIMOPT_GIT_COMMIT;
    b["compiler"] = SIMOPT_COMPILER;
    b["build_type"] = SIMOPT_BUILD_TYPE;
    b["cxx_flags"] = SIMOPT_CXX_FLAGS;
    return b;
}

namespace {

json toJson(const std::vector<std::pair<std::string, std::string>>& kv) {
    json j;
    for (const auto& [k, v] : kv) {
        try {
            j[k] = json::parse(v);
        } catch (...) {
            j[k] = v;
        }
    }
    return j;
}

json summaryJson(const instrument::RunSummary& s) {
    return {{"stop_reason", instrument::toString(s.reason)},
            {"converged", s.converged},
            {"iterations", s.iterations},
            {"z", s.z},
            {"objective", s.objective},
            {"grad_norm", s.gradNorm},
            {"seconds", s.seconds},
            {"cpu_seconds", s.cpuSeconds},
            {"state_solves", s.stateSolves},
            {"adjoint_solves", s.adjointSolves},
            {"state_iters", s.stateIters},
            {"adjoint_iters", s.adjointIters},
            {"state_seconds", s.stateSeconds},
            {"adjoint_seconds", s.adjointSeconds},
            {"fallbacks", s.fallbacks},
            {"uncertified", s.uncertified},
            {"probe_gradients", s.probeGradients},
            {"probe_seconds", s.probeSeconds},
            {"step_initial", s.stepInitial},
            {"step_final", s.stepFinal},
            {"lipschitz_initial", s.lipschitzInitial},
            {"lipschitz_final", s.lipschitzFinal}};
}

void writeIterations(const fs::path& file, const std::vector<IterationRow>& rows) {
    std::ofstream f(file);
    f << "k,elapsed,objective,grad_norm,step,fallback,certified,state_solves,adjoint_solves,"
         "state_iters,adjoint_iters,state_residual,adjoint_residual,tau_R,tau_psi,gamma1,gamma2,h12_ratio\n";
    f << std::setprecision(10);
    for (const auto& r : rows)
        f << r.k << ',' << r.elapsed << ',' << r.objective << ',' << r.gradNorm << ',' << r.step << ','
          << r.fallback << ',' << r.certified << ',' << r.stateSolves << ',' << r.adjointSolves << ','
          << r.stateIters << ',' << r.adjointIters << ',' << r.stateResidual << ',' << r.adjointResidual
          << ',' << r.tauR << ',' << r.tauPsi << ',' << r.gamma1 << ',' << r.gamma2 << ',' << r.h12 << '\n';
}

}  // namespace

RunOutput runExperiment(const json& resolved, bool verbose) {
    clock::calibrate();  // before anything is timed
    const json& out = resolved.at("output");
    instrument::EventBus bus;
    long every = 0;
    if (out.contains("every") && out["every"].is_number()) every = out["every"].get<long>();
    const bool recordIters = out.value("iterations", true);
    Experiment e = build(resolved, &bus);
    IterationRecorder rec(every, e.problem.get(), out.value("check_h12_every", 0L));
    if (recordIters) bus.subscribe(rec);
    std::unique_ptr<SnapshotRecorder> snaps;
    if (const int n = out.value("snapshots", 0); n > 0) {
        snaps = std::make_unique<SnapshotRecorder>(*e.problem, *e.oracle, n);
        bus.subscribe(*snaps);
    }
    if (verbose)
        std::cerr << "simopt: " << resolved["method"].get<std::string>() << " on " << e.problem->name()
                  << " (M=" << resolved["problem"]["M"] << ", preset " << resolved["preset"].get<std::string>()
                  << ")\n";
    RunOutput r;
    r.summary = e.optimizer->run(e.z0);
    const auto& s = r.summary;
    if (verbose)
        std::cerr << "simopt: " << instrument::toString(s.reason) << " after " << s.iterations
                  << " iterations, " << std::setprecision(4) << s.seconds << " s, |g~| = " << s.gradNorm
                  << ", F = " << s.objective << "\n";

    json& rec_ = r.record;
    rec_["schema_version"] = 1;
    rec_["config"] = e.config;
    rec_["problem"] = toJson(e.problem->describe());
    rec_["direction"] = e.optimizer->direction().describe();
    if (auto* a = dynamic_cast<const oracle::ArteaOracle*>(e.oracle.get())) {
        rec_["tolerance_controller"] = a->controller().describe();
        if (auto* cg = dynamic_cast<const oracle::CalibratedGamma*>(&a->controller()))
            rec_["calibration"] = {{"D_R", cg->dR()}, {"D_psi", cg->dPsi()}, {"w_R", cg->weightR()},
                                   {"probes", cg->probes()}, {"scale", cg->scale()}};
        if (auto* cc = dynamic_cast<const oracle::CertifiedGamma*>(&a->controller()))
            rec_["certification"] = {{"D_R", cc->dR()}, {"D_psi", cc->dPsi()}, {"w_R", cc->weightR()},
                                     {"recomputations", cc->recomputations()},
                                     {"constants_seconds", cc->constantsSeconds()},
                                     {"gradient_bound_misses", cc->gradientBoundMisses()}};
    }
    if (auto* b = dynamic_cast<const optim::Bfgs*>(&e.optimizer->direction().inner()))
        rec_["bfgs"] = {{"updates", b->updates()}, {"skips", b->skips()}, {"resets", b->resets()}};
    rec_["summary"] = summaryJson(s);
    if (out.value("reference_gradient", true) && !s.z.empty() && allFinite(s.z)) {
        const auto ref = oracle::referenceGradient(*e.problem, s.z);
        rec_["reference"] = {{"grad_norm", ref.gradNorm}, {"objective", ref.objective},
                             {"grad", ref.grad}, {"ok", ref.ok}};
        if (verbose) std::cerr << "simopt: reference |grad F(z*)| = " << ref.gradNorm << "\n";
    }
    rec_["build"] = buildInfo();

    const std::string dir = out.value("dir", std::string());
    if (!dir.empty()) {
        fs::create_directories(dir);
        std::ofstream(fs::path(dir) / "run.json") << std::setw(2) << rec_ << '\n';
        if (recordIters) writeIterations(fs::path(dir) / "iterations.csv", rec.rows());
        {
            const auto m = e.problem->measurements();
            std::ofstream f(fs::path(dir) / "measurements.csv");
            f << std::setprecision(17) << (m.y.empty() ? "index,x,target\n" : "index,x,y,target\n");
            for (std::size_t i = 0; i < m.index.size(); ++i) {
                f << m.index[i] << ',' << m.x[i] << ',';
                if (!m.y.empty()) f << m.y[i] << ',';
                f << m.target[i] << '\n';
            }
        }
        if (snaps && !snaps->snapshots().empty()) {
            // one line per snapshot: k, elapsed, F, |g~|, z_0..z_{n-1}, then the field values
            const auto& L = snaps->layout();
            const auto& ss = snaps->snapshots();
            std::ofstream f(fs::path(dir) / "snapshots.csv");
            f << std::setprecision(10);
            f << "# rows=" << L.rows << " cols=" << L.cols << " nz=" << ss.front().z.size()
              << " column-major; line 2: node coordinates; then k,elapsed,objective,grad_norm,z...,u...\n";
            for (std::size_t i = 0; i < L.x.size(); ++i) f << (i ? "," : "") << L.x[i];
            f << '\n';
            for (const auto& sn : ss) {
                f << sn.k << ',' << sn.elapsed << ',' << sn.objective << ',' << sn.gradNorm;
                for (double v : sn.z) f << ',' << v;
                for (double v : sn.u) f << ',' << v;
                f << '\n';
            }
        }
        if (out.value("fields", true)) {
            const auto fld = e.problem->stateField(e.oracle->workspace());
            std::ofstream f(fs::path(dir) / ("field_" + fld.name + ".csv"));
            f << std::setprecision(17);
            f << "# rows=" << fld.rows << " cols=" << fld.cols << " column-major; first line: node coordinates\n";
            for (std::size_t i = 0; i < fld.x.size(); ++i) f << (i ? "," : "") << fld.x[i];
            f << '\n';
            for (int c = 0; c < fld.cols; ++c) {
                for (int rr = 0; rr < fld.rows; ++rr)
                    f << (rr ? "," : "") << fld.values[static_cast<std::size_t>(c) * fld.rows + rr];
                f << '\n';
            }
        }
    }
    return r;
}

json checkGradient(const json& resolved, double tol) {
    auto p = buildProblem(resolved.at("problem"));
    const Vec z = resolved.at("z0").get<Vec>();
    const auto ref = oracle::referenceGradient(*p, z, tol);
    auto ws = p->makeWorkspace();
    SolveControl ctl;
    ctl.tol = tol;
    auto F = [&](const Vec& zz) {
        p->solveState(zz, ctl, *ws);
        return p->objective(zz, *ws);
    };
    Vec fd(z.size());
    for (std::size_t i = 0; i < z.size(); ++i) {
        const double h = 1e-6 * std::max(1.0, std::abs(z[i]));
        Vec zp = z, zm = z;
        zp[i] += h;
        zm[i] -= h;
        fd[i] = (F(zp) - F(zm)) / (2 * h);
    }
    return {{"adjoint", ref.grad}, {"finite_difference", fd},
            {"relative_error", norm2(ref.grad - fd) / std::max(1e-300, norm2(fd))}};
}

}  // namespace simopt::app
