#ifndef OUTPUT_MANAGER_HPP
#define OUTPUT_MANAGER_HPP

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <filesystem>
#include "Serializable.hpp"  // Base interface for all serializable objects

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
 * into a timestamped directory structure, including CSV, JSON, and TXT formats.
 * It can also trigger optional post-processing such as plotting.
 */
class OutputManager {
public:
    /**
     * @brief Construct the OutputManager with a base output folder.
     *
     * @param baseFolder Root folder where timestamped subfolders will be created.
     */
    explicit OutputManager(std::filesystem::path baseFolder);

    /**
     * @brief Register a Serializable object to be saved under the given role.
     *
     * The same role may be registered with multiple objects.
     *
     * @param role Functional role (Input or Output).
     * @param object Shared pointer to a Serializable object.
     */
    void registerObject(OutputRole role, std::shared_ptr<Serializable> object);

    /**
     * @brief Save all registered objects to disk using a timestamped folder structure.
     *
     * Output is saved to:
     *   - <baseFolder>/<timestamp>/input/
     *   - <baseFolder>/<timestamp>/output/
     *
     * JSON, CSV, and TXT will be used if implemented by the Serializable object.
     */
    void saveAll() const;

    /**
     * @brief Trigger a post-processing script (e.g., plotting) after saving.
     *
     * This is optional and can be skipped if post-processing is not required.
     */
    void runPostProcessing() const;

    /**
     * @brief Get the full path to the current timestamped output folder.
     */
    const std::filesystem::path& getTimestampedFolder() const;

private:
    std::filesystem::path baseFolder_;
    std::filesystem::path timestampedFolder_;
    std::unordered_map<OutputRole, std::vector<std::shared_ptr<Serializable>>> registry_;

    /**
     * @brief Create the timestamped output folder and input/output subfolders.
     */
    void createOutputFolders();

    /**
     * @brief Convert the current time to a timestamp string (e.g., 20250709_163412).
     */
    static std::string generateTimestamp();

    /**
     * @brief Get the folder name (input/output) for the given OutputRole.
     */
    static std::string getFolderName(OutputRole role);
};

#endif // OUTPUT_MANAGER_HPP