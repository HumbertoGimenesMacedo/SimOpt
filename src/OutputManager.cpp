#include "OutputManager.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <fstream>
#include <filesystem>
#include <memory>


OutputManager::OutputManager(std::filesystem::path baseFolder, std::string folderName)
    : baseFolder_(std::move(baseFolder)),
      folderName_(std::move(folderName))
{
    createOutputFolders();
}

void OutputManager::registerObject(OutputRole role, std::shared_ptr<Serializable> object) {
    registry_[role].emplace_back(std::move(object));
}

void OutputManager::saveAll() const {
    for (const auto& [role, objects] : registry_) {
        std::filesystem::path roleFolder = timestampedFolder_ / getFolderName(role);
        for (const auto& obj : objects) {
            obj->toAll(roleFolder, roleFolder);  // You can later split metadata and CSV folders
        }
    }
}

void OutputManager::runPostProcessing() const {
    const std::filesystem::path plotInfoPath = timestampedFolder_ / "plots" / "plot_info.txt";
    const std::string scriptPath = "scripts/plot_from_info.py";

    if (!std::filesystem::exists(plotInfoPath)) {
        std::cerr << "[OutputManager] plot_info.txt not found. Skipping post-processing.\n";
        return;
    }

    std::string command = "python3 \"" + scriptPath + "\" \"" + plotInfoPath.string() + "\"";
    std::cout << "[OutputManager] Running post-processing: " << command << std::endl;

    int code = std::system(command.c_str());
    if (code != 0) {
        std::cerr << "[OutputManager] Plotting script failed with exit code " << code << "\n";
    }
}

const std::filesystem::path& OutputManager::getTimestampedFolder() const {
    return timestampedFolder_;
}

void OutputManager::createOutputFolders() {
    std::string timestamp = generateTimestamp();
    std::filesystem::path experimentFolder = baseFolder_ / folderName_;
    timestampedFolder_ = experimentFolder / timestamp;

    // Create main subfolders
    std::filesystem::create_directories(timestampedFolder_ / "input");
    std::filesystem::create_directories(timestampedFolder_ / "output");
    std::filesystem::create_directories(timestampedFolder_ / "plots");
    std::filesystem::create_directories(timestampedFolder_ / "logs");
}


std::string OutputManager::generateTimestamp() {
    auto now = std::chrono::system_clock::now();
    auto time = std::chrono::system_clock::to_time_t(now);
    std::tm tm = *std::localtime(&time);

    std::ostringstream oss;
    oss << std::put_time(&tm, "%Y%m%d_%H%M%S");
    return oss.str();
}

std::string OutputManager::getFolderName(OutputRole role) {
    switch (role) {
        case OutputRole::Input: return "input";
        case OutputRole::Output: return "output";
        default: return "unknown";
    }
}

void OutputManager::generatePlotInfo() const {
    const std::filesystem::path plotInfoPath = timestampedFolder_ / "plots" / "plot_info.txt";
    std::ofstream file(plotInfoPath);

    if (!file.is_open()) {
        std::cerr << "[OutputManager] Failed to write plot_info.txt\n";
        return;
    }

    file << "# =====================================================\n";
    file << "# Plot configuration file used by Python script\n";
    file << "# Each block defines a plot based on status.csv\n";
    file << "# =====================================================\n\n";

    const std::string source = "../output/status.csv";

    // === Locate OptStatus to check if history is enabled ===
    bool hasHistory = false;
    {
        const auto it = registry_.find(OutputRole::Output);
        if (it != registry_.end()) {
            for (const auto& obj : it->second) {
                if (auto status = dynamic_cast<OptStatus*>(obj.get())) {
                    hasHistory = status->getIsHistoryEnabled();
                    break;
                }
            }
        }
    }

    if (hasHistory) {
        auto writePlot = [&](const std::string& name,
                             const std::string& title,
                             const std::string& yfield,
                             const std::string& ylabel,
                             const std::string& type = "line",
                             const std::string& logscale = "",
                             const std::string& save = "") {
            file << "[" << name << "]\n";
            file << "title = " << title << "\n";
            file << "x = Iter\n";
            file << "y = " << yfield << "\n";
            file << "xlabel = Iteration\n";
            file << "ylabel = " << ylabel << "\n";
            file << "type = " << type << "\n";
            if (!logscale.empty()) file << "logscale = " << logscale << "\n";
            file << "save_as = " << (save.empty() ? (yfield + ".pdf") : save) << "\n";
            file << "source = " << source << "\n";
            file << "grid = true\n";
            file << "export_pgf = true\n\n";
        };

        writePlot("Fitness",      "Fitness over Iterations",              "Fitness",       "Fitness",         "line", "y");
        writePlot("GradNorm",     "Inexact Gradient Norm over Iterations","GradNorm",      "Gradient Norm",   "line", "y");
        writePlot("Time",         "Time over Iterations",                 "Time",          "Time (s)");
        writePlot("SolverCalls",  "Solver Calls per Iteration",           "SolverCalls",   "Solver Calls",    "dot");
        writePlot("AdjointCalls", "Adjoint Calls per Iteration",          "AdjointCalls",  "Adjoint Calls",   "dot");
    }

    // === Locate OptSettings ===
    const auto it = registry_.find(OutputRole::Input);
    OptSettings* settingsPtr = nullptr;
    if (it != registry_.end()) {
        for (const auto& obj : it->second) {
            settingsPtr = dynamic_cast<OptSettings*>(obj.get());
            if (settingsPtr) break;
        }
    }

    if (!settingsPtr) {
        throw std::runtime_error("[OutputManager] No OptSettings object found in registry.");
    }

    // === Info block with metadata ===
    file << "[Info]\n";
    file << "t = " << settingsPtr->getStepSize() << "\n";
    file << "tauPsiInit = " << settingsPtr->getTauPsiInit() << "\n";
    file << "tauRInit = " << settingsPtr->getTauRInit() << "\n";
    file << "epsOpt = " << settingsPtr->getGradTol() << "\n";
    file << "strategy = " << settingsPtr->stepStrategyToString(settingsPtr->getStepStrategy()) << "\n";
    file << "history = " << (hasHistory ? "true" : "false") << "\n\n";

    file.flush();
    std::cout << "\n\033[1;35m📊  Plot info saved to: " << plotInfoPath.string() << "\033[0m\n";
}

#include <fstream>
#include <iomanip>
#include <sstream>
#include <filesystem>
#include <memory>
#include "OutputManager.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"

void OutputManager::generateMarkdownReport() const {
    namespace fs = std::filesystem;

    // === Locate settings and status via dynamic role search ===
    std::shared_ptr<OptSettings> settings;
    std::shared_ptr<OptStatus> status;

    for (const auto& [role, vec] : registry_) {
        for (const auto& obj : vec) {
            if (!settings) {
                auto trySettings = std::dynamic_pointer_cast<OptSettings>(obj);
                if (trySettings) settings = trySettings;
            }

            if (!status) {
                auto tryStatus = std::dynamic_pointer_cast<OptStatus>(obj);
                if (tryStatus) status = tryStatus;
            }

            if (settings && status) break;
        }
        if (settings && status) break;
    }

    if (!settings || !status) {
        std::cerr << "[OutputManager] Cannot generate markdown: missing OptSettings or OptStatus\n";
        return;
    }

    // === Open markdown file ===
    const fs::path plotFolder = timestampedFolder_ / "plots";
    const fs::path reportPath = plotFolder / "report.md";
    std::ofstream md(reportPath);
    if (!md.is_open()) {
        std::cerr << "[OutputManager] Failed to open markdown file: " << reportPath << "\n";
        return;
    }

    std::ostringstream tmp;
    tmp << std::scientific << std::setprecision(5);

    // === Header ===
    md << "# 📊 Optimization Report\n\n";

    // === Settings Section ===
    md << "## ⚙️ Optimization Settings\n\n";
    tmp.str(""); tmp.clear(); tmp << settings->getGradTol();
    md << "- **Gradient Tolerance**       : `" << tmp.str() << "`\n";
    md << "- **Maximum Iterations**       : `" << settings->getMaxIters() << "`\n";
    md << "- **Maximum Time (s)**         : `" << settings->getMaxTime() << "`\n";

    md << "- **Step Size Strategy**       : `" << settings->stepStrategyToString(settings->getStepStrategy()) << "`\n";
    if (settings->getStepStrategy() == StepSizeStrategy::Fixed) {
        tmp.str(""); tmp.clear(); tmp << settings->getStepSize();
        md << "  - `t`                        : `" << tmp.str() << "`\n";
    } else if (settings->getStepStrategy() == StepSizeStrategy::Diminishing) {
        tmp.str(""); tmp.clear(); tmp << settings->getStepSize();
        md << "  - `t₀ / (k + 1)` with `t₀`   : `" << tmp.str() << "`\n";
    }

    tmp.str(""); tmp.clear(); tmp << settings->getTauRInit();
    md << "- **Initial $\\tau_R$**         : `" << tmp.str() << "`\n";

    tmp.str(""); tmp.clear(); tmp << settings->getTauPsiInit();
    md << "- **Initial $\\tau_\\Psi$**      : `" << tmp.str() << "`\n";

    // === Final Results ===
    md << "\n## ✅ Final Results\n\n";
    md << "- **Algorithm**               : `" << status->algorithmTypeToString(status->getAlgorithmType()) << "`\n";
    md << "- **Converged**               : `" << (status->getIsOptConverged() ? "Yes" : "No") << "`\n";
    md << "- **Stop Reason**             : `" << status->stopReasonToString(status->getOptStopReason()) << "`\n";
    md << "- **Iterations**              : `" << status->getOptIterations() << "`\n";

    tmp.str(""); tmp.clear(); tmp << status->getOptValue();
    md << "- **Final Objective**         : `" << tmp.str() << "`\n";

    tmp.str(""); tmp.clear(); tmp << status->getOptGradNorm();
    md << "- **Final Gradient Norm**     : `" << tmp.str() << "`\n";

    tmp.str(""); tmp.clear(); tmp << status->getOptTime();
    md << "- **Wall Time (s)**           : `" << tmp.str() << "`\n";

    tmp.str(""); tmp.clear(); tmp << status->getFinalResidualNorm();
    md << "- **Final Residual Norm**     : `" << tmp.str() << "`\n";

    tmp.str(""); tmp.clear(); tmp << status->getFinalAdjointResidual();
    md << "- **Final Adjoint Residual**  : `" << tmp.str() << "`\n";

    md << "- **Total Solver Calls**      : `" << status->getNumSolverCalls() << "`\n";
    md << "- **Total Adjoint Calls**     : `" << status->getNumAdjointCalls() << "`\n";

    // === Design Vectors ===
    md << "\n## 🔧 Design Vectors\n\n";
    md << "- **Initial Design**:\n\n";
    md << "```latex\n\\mathbf{z}_0 = "
       << std::scientific << std::setprecision(5) << settings->getZ0().t()
       << "\n```\n\n";

    md << "- **Optimized Design**:\n\n";
    md << "```latex\n\\mathbf{z}^* = "
       << std::scientific << std::setprecision(5) << status->getOptVector().t()
       << "\n```\n\n";

    // === Optional Plot Images ===
    md << "## 📈 Plots\n\n";

    const std::vector<std::pair<std::string, std::string>> plots = {
        {"Fitness Over Iterations",     "Fitness.png"},
        {"Gradient Norm Over Iterations", "GradNorm.png"},
        {"Solver Calls Per Iteration",  "SolverCalls.png"},
        {"Adjoint Calls Per Iteration", "AdjointCalls.png"},
        {"Combined Summary Plot",       "summary_plots.png"}
    };

    for (const auto& [title, filename] : plots) {
        fs::path fullPath = plotFolder / filename;
        if (fs::exists(fullPath)) {
            md << "### " << title << "\n";
            md << "![ " << title << " ](./" << filename << ")\n\n";
        }
    }

    // === Footer ===
    md << "\n---\n\n";
    md << "*📅 Report generated inside `" << plotFolder.string() << "`*\n";

    
    md.flush();
    std::cout << "\033[1;33m📄  Markdown report saved to: " << reportPath << "\033[0m\n";
}



