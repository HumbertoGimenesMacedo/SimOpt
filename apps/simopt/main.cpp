// simopt command-line interface.
//
//   simopt run <config.json> [--set key.sub=value ...] [--out DIR] [--quiet]
//   simopt resolve <config.json> [--set ...]          print the fully resolved configuration
//   simopt check-gradient <config.json> [--set ...]   adjoint gradient vs finite differences at z0
//   simopt defaults <preset> <ode|laplace> <gd|igd|ibfgs>
//   simopt version
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "simopt/app/runner.hpp"
#include "simopt/version.hpp"

namespace {

using simopt::app::json;

int usage() {
    std::cerr << "usage:\n"
                 "  simopt run <config.json> [--set key.sub=value ...] [--out DIR] [--quiet]\n"
                 "  simopt resolve <config.json> [--set ...]\n"
                 "  simopt check-gradient <config.json> [--set ...]\n"
                 "  simopt defaults <thesis|recommended> <ode|laplace> <gd|igd|ibfgs>\n"
                 "  simopt version\n"
                 "A config file may be '-' to start from an empty document (then --set problem.type=... is required).\n"
                 "Please cite: H. G. Macedo, doctoral thesis, ITA/UNIFESP, 2026 (see CITATION.cff).\n";
    return 2;
}

json loadConfig(const std::string& path) {
    if (path == "-") return json::object();
    std::ifstream f(path);
    if (!f) throw simopt::ConfigError("cannot open configuration file '" + path + "'");
    return json::parse(f, nullptr, true, /*ignore_comments=*/true);
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> a(argv + 1, argv + argc);
    if (a.empty()) return usage();
    try {
        const std::string cmd = a[0];
        if (cmd == "version") {
            std::cout << "simopt " << SIMOPT_VERSION << " (" << SIMOPT_GIT_COMMIT << ")\n";
            return 0;
        }
        if (cmd == "defaults") {
            if (a.size() != 4) return usage();
            std::cout << std::setw(2) << simopt::app::presetDefaults(a[1], a[2], a[3]) << '\n';
            return 0;
        }
        if (a.size() < 2) return usage();
        std::vector<std::string> overrides;
        bool quiet = false;
        for (std::size_t i = 2; i < a.size(); ++i) {
            if (a[i] == "--set" && i + 1 < a.size()) overrides.push_back(a[++i]);
            else if (a[i] == "--out" && i + 1 < a.size()) overrides.push_back("output.dir=\"" + a[++i] + "\"");
            else if (a[i] == "--quiet") quiet = true;
            else {
                std::cerr << "unknown argument: " << a[i] << '\n';
                return usage();
            }
        }
        const json cfg = simopt::app::resolve(loadConfig(a[1]), overrides);
        if (cmd == "resolve") {
            std::cout << std::setw(2) << cfg << '\n';
            return 0;
        }
        if (cmd == "check-gradient") {
            std::cout << std::setw(2) << simopt::app::checkGradient(cfg) << '\n';
            return 0;
        }
        if (cmd == "run") {
            const auto r = simopt::app::runExperiment(cfg, !quiet);
            std::cout << std::setw(2) << r.record["summary"] << '\n';
            return r.summary.converged ? 0 : 1;
        }
        return usage();
    } catch (const simopt::ConfigError& e) {
        std::cerr << "configuration error: " << e.what() << '\n';
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 3;
    }
}
