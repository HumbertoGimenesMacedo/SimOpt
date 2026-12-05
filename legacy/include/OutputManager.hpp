#ifndef OUTPUT_MANAGER_HPP
#define OUTPUT_MANAGER_HPP

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <filesystem>
#include "Serializable.hpp"  // Base interface for all serializable objects
#include "Simulator.hpp"
#include "OptStatus.hpp"
/**
 * @brief Functional roles for registered serializable objects.
 *
 * This defines the kind of data being stored, not the class type.
 */
enum class OutputRole {
    Input,   ///< All input-related data (e.g., OptSettings, SimulatorSettings)
    Output   ///< All output-related results (e.g., OptStatus, diagnostics)
};

/**
 * @brief Manages the saving of optimization inputs/outputs and metadata.
 *
 * This class coordinates the saving of all registered Serializable objects
 * into a structured directory hierarchy based on experiment name and timestamp.
 * It also provides hooks for optional post-processing.
 */
class OutputManager {
public:
    /**
     * @brief Construct the OutputManager with a base output folder and experiment name.
     *
     * This will create output directories in the form:
     *   - <baseFolder>/<folderName>/<timestamp>/input/
     *   - <baseFolder>/<folderName>/<timestamp>/output/
     *   - (optionally) plots/ and logs/
     *
     * @param baseFolder Root directory for all outputs (e.g., "outputs/").
     * @param folderName User-defined experiment name (e.g., "experiment_energy").
     */
    OutputManager(std::filesystem::path baseFolder, std::string folderName);

    /**
     * @brief Register a Serializable object to be saved under the given role.
     *
     * Multiple objects can be registered under the same role.
     *
     * @param role Functional role (Input or Output).
     * @param object Shared pointer to a Serializable object.
     */
    void registerObject(OutputRole role, std::shared_ptr<Serializable> object);
    /*
    template<typename StateType>
    void generateVideo(Simulator<StateType>& simulator,
                                    const std::string& videoName,
                                    int targetDurationSeconds) const {
        // === Locate OptStatus to check if history is enabled ===
        const OptStatus* statusPtr = nullptr;
        {
            const auto it = registry_.find(OutputRole::Output);
            if (it != registry_.end()) {
                for (const auto& obj : it->second) {
                    if (auto status = dynamic_cast<OptStatus*>(obj.get())) {
                        if (!status->getIsHistoryEnabled()) return;
                        statusPtr = status;
                        break;
                    }
                }
            }
        }
        if (!statusPtr) return;

        const auto& zHistory = statusPtr->getDesignHistory();
        if (zHistory.empty()) return;

        const double tauR = 1e-6;
        const std::filesystem::path videoFolder = timestampedFolder_ / "video";
        const std::filesystem::path frameFolder = videoFolder / "frames";
        std::filesystem::create_directories(frameFolder);

        for (std::size_t k = 0; k < zHistory.size(); ++k) {
            const arma::vec& z = zHistory[k];
            StateType u;
            SolverStatus solverStatus;
            simulator.solvePrimal(z, tauR, u, solverStatus);

            std::ostringstream filename;
            filename << "frame_" << std::setw(3) << std::setfill('0') << k;
            simulator.plotComparison(u, frameFolder.string(), filename.str(), Utils::PlotFormat::PNG);
        }

        int framerate = static_cast<int>(std::ceil(zHistory.size() / static_cast<double>(targetDurationSeconds)));
        std::ostringstream cmd;
        cmd << "ffmpeg -y -framerate " << framerate
            << " -i " << (frameFolder / "frame_%03d.png").string()
            << " -vf \"pad=ceil(iw/2)*2:ceil(ih/2)*2\" "
            << " -c:v libx264 -pix_fmt yuv420p "
            << (videoFolder / (videoName + ".mkv")).string();


        std::system(cmd.str().c_str());
    }*/

    template<typename StateType>
    void generateVideo(Simulator<StateType>& simulator,
                    const std::string& videoName,
                    int targetDurationSeconds = 10) const {
        // === Locate OptStatus to check if history is enabled ===
        const OptStatus* statusPtr = nullptr;
        {
            const auto it = registry_.find(OutputRole::Output);
            if (it != registry_.end()) {
                for (const auto& obj : it->second) {
                    if (auto status = dynamic_cast<OptStatus*>(obj.get())) {
                        if (!status->getIsHistoryEnabled()) return;
                        statusPtr = status;
                        break;
                    }
                }
            }
        }
        if (!statusPtr) return;

        const auto& zHistory = statusPtr->getDesignHistory();
        if (zHistory.empty()) return;

        const double tauR = 1e-6;
        const std::filesystem::path videoFolder = timestampedFolder_ / "video";
        const std::filesystem::path frameFolder = videoFolder / "frames";
        std::filesystem::create_directories(frameFolder);

        // === Dynamically select frames based on target duration ===
        const int fps = 30;
        const std::size_t totalFrames = zHistory.size();
        const std::size_t desiredFrames = targetDurationSeconds * fps;
        const std::size_t numFrames = std::min<std::size_t>(totalFrames, desiredFrames);

        std::vector<std::size_t> sampledIndices;
        for (std::size_t i = 0; i < numFrames; ++i) {
            double alpha = static_cast<double>(i) / (numFrames - 1);
            std::size_t idx = static_cast<std::size_t>(std::round(alpha * alpha * (totalFrames - 1)));
            sampledIndices.push_back(std::min(idx, totalFrames - 1));
        }
        std::sort(sampledIndices.begin(), sampledIndices.end());
        sampledIndices.erase(std::unique(sampledIndices.begin(), sampledIndices.end()), sampledIndices.end());

        // === Generate frames ===
        std::cout << "🎞️  Generating " << sampledIndices.size() << " video frames...\n";
        const std::size_t barWidth = 50;

        for (std::size_t frameIdx = 0; frameIdx < sampledIndices.size(); ++frameIdx) {
            std::size_t k = sampledIndices[frameIdx];
            const arma::vec& z = zHistory[k];

            StateType u;
            SolverStatus solverStatus;
            simulator.solvePrimal(z, tauR, u, solverStatus);

            std::ostringstream filename;
            filename << "frame_" << std::setw(4) << std::setfill('0') << frameIdx;
            simulator.plotComparison(u, frameFolder.string(), filename.str(), Utils::PlotFormat::PNG, false);

            // Draw progress bar
            float progress = static_cast<float>(frameIdx + 1) / sampledIndices.size();
            std::cout << "\r[";
            int pos = static_cast<int>(barWidth * progress);
            for (int i = 0; i < static_cast<int>(barWidth); ++i)
                std::cout << (i < pos ? "=" : " ");
            std::cout << "] " << std::fixed << std::setprecision(1) << (100.0f * progress) << "%";
            std::cout.flush();
        }

        std::cout << "\n✅ Frame generation complete.\n";

        // === Compute framerate ===
        const int framerate = fps;

        // === Generate .mp4 video ===
        const std::filesystem::path outputPath = videoFolder / (videoName + ".mp4");
        std::ostringstream cmd;
        cmd << "ffmpeg -y -framerate " << framerate
            << " -i " << (frameFolder / "frame_%04d.png").string()
            << " -vf \"pad=ceil(iw/2)*2:ceil(ih/2)*2\" "
            << " -c:v libx264 -pix_fmt yuv420p "
            << outputPath.string()
            << " > /dev/null 2>&1";

        int retCode = std::system(cmd.str().c_str());
        if (retCode != 0) {
            std::cerr << "\n❌ ffmpeg failed with return code: " << retCode << "\n";
        } else {
            std::cout << "🎞️  Video saved to: " << outputPath << "\n";
        }

        // === Cleanup PNGs ===
        std::cout << "🧹 Cleaning up temporary PNGs...\n";
        for (const auto& file : std::filesystem::directory_iterator(frameFolder)) {
            std::filesystem::remove(file.path());
        }
        std::filesystem::remove_all(frameFolder);
    }







    /**
     * @brief Save all registered objects to disk using the prepared folder structure.
     *
     * Each registered Serializable object will be saved into its corresponding
     * subdirectory (input/ or output/), with full support for CSV, JSON, and TXT.
     */
    void saveAll() const;

    /**
     * @brief Trigger post-processing after saving, such as external plotting scripts.
     *
     * This method is optional and is meant for user-defined actions after a save.
     */
    void runPostProcessing() const;

    /**
     * @brief Get the full path to the current timestamped output folder.
     *
     * @return Absolute path to the folder (e.g., outputs/experiment_name/20250710_135502/)
     */
    const std::filesystem::path& getTimestampedFolder() const;

    /**
     * @brief Generate a configuration file for Python-based post-processing plots.
     *
     * This method writes a `plot_info.txt` file inside the `plots/` subfolder of the
     * current timestamped run directory. The file defines how Python should construct
     * plots using data from `output/status.csv`.
     *
     * Plot definitions include Fitness, Gradient Norm, Time, Solver Calls, and Adjoint Calls,
     * all plotted against iteration count. Additional metadata from OptSettings is also included.
     *
     * This method is only active when compiled with the `HISTORY` macro defined.
     *
     * @param settings The OptSettings object containing metadata for annotation.
     */
    void generatePlotInfo() const;

    /**
     * @brief Generates a Markdown report summarizing optimization settings, results, and plots.
     *
     * This function searches the internal registry for both an `OptSettings` and an `OptStatus` object.
     * It then creates a `report.md` file inside the `plots/` subfolder of the current timestamped run.
     *
     * The report includes:
     * - Optimization configuration (gradient tolerance, step strategy, etc.)
     * - Final results (objective, gradient norm, iterations, residuals, etc.)
     * - Design vectors: initial (\f$\mathbf{z}_0\f$) and optimized (\f$\mathbf{z}^*\f$), in scientific notation
     * - Links to generated plots (only shown if history is enabled)
     *
     * @note Requires that both `OptSettings` and `OptStatus` are registered in the internal registry.
     * If either is missing, the function exits early with a warning.
     *
     * @warning Assumes `plotsFolder_` has already been initialized correctly via `saveAll()`.
     */
    void generateMarkdownReport() const;
    
private:
    std::filesystem::path baseFolder_;     ///< Base path (e.g., "outputs/")
    std::string folderName_;               ///< Name of the experiment (e.g., "laplace_test")
    std::filesystem::path timestampedFolder_; ///< Full path to the current timestamped folder

    std::unordered_map<OutputRole, std::vector<std::shared_ptr<Serializable>>> registry_;

    /**
     * @brief Create output directories for input, output, plots, and logs.
     */
    void createOutputFolders();

    /**
     * @brief Generate a timestamp string formatted as YYYYMMDD_HHMMSS.
     *
     * Used to name folders uniquely for each run.
     *
     * @return Timestamp string (e.g., "20250710_135502").
     */
    static std::string generateTimestamp();

    /**
     * @brief Get the folder name string corresponding to the OutputRole.
     *
     * @param role Input or Output
     * @return Folder name string (e.g., "input" or "output")
     */
    static std::string getFolderName(OutputRole role);
};

#endif // OUTPUT_MANAGER_HPP