#ifndef SIMULATOR_HPP
#define SIMULATOR_HPP

#include <armadillo>
#include "SolverStatus.hpp"
#include "Utils.hpp"
/**
 * @file Simulator.hpp
 * @brief Abstract base template class for simulation models with customizable state types.
 * 
 * @tparam StateType The type representing the primal/adjoint state (e.g., arma::vec or arma::mat).
 * 
 * This class defines the interface for PDE solvers and optimization workflows where
 * the state type may vary between different simulations.
 * 
 * @date 2025
 * @author Humberto
 */
template<typename StateType>
class Simulator {
public:
    /**
     * @brief Virtual destructor.
     */
    virtual ~Simulator() = default;

    /**
     * @brief Perform any necessary initialization before solving.
     *
     * This may include mesh generation, precomputing matrices, or setting up coefficients.
     */
    virtual void initialize() = 0;

    /**
     * @brief Creates a zero-initialized state of appropriate size for the simulation.
     * 
     * @return Zero-initialized state of type `StateType`.
     */
    virtual StateType createZeroState() const = 0;


    /**
     * @brief Generate a comparison plot of the current solution.
     *
     * @param uOpt     The solution state (matrix or vector).
     * @param folder   Output folder path.
     * @param filename Output filename (without extension).
     */
    virtual void plotComparison(const StateType& uOpt,
                            const std::string& folder,
                            const std::string& filename,
                            Utils::PlotFormat format,
                            bool verbose) const = 0;

    /**
     * @brief Solves the primal PDE/system for the given design parameters.
     * 
     * @param[in]  z      Design vector.
     * @param[in]  tauR   Solver tolerance for the primal system.
     * @param[out] u      Primal solution (state).
     * @param[out] status Solver status information.
     */
    virtual void solvePrimal(const arma::vec& z,
                             double tauR,
                             StateType& u,
                             SolverStatus& status) = 0;

    /**
     * @brief Evaluates the objective function for a given state and design.
     * 
     * @param[in]  u  Primal solution.
     * @param[in]  z  Design vector.
     * @param[out] f  Objective function value.
     */
    virtual void evaluateObjective(const StateType& u,
                                   const arma::vec& z,
                                   double& f) const = 0;

    /**
     * @brief Solves the adjoint system given the design vector and primal state.
     * 
     * @param[in]  z       Design vector.
     * @param[in]  u       Primal solution.
     * @param[in]  tauPsi  Tolerance for the adjoint solver.
     * @param[out] dFdz    Gradient of the objective function with respect to z.
     * @param[out] adjRes  Final residual of the adjoint solver.
     */
    virtual void solveAdjoint(const arma::vec& z,
                              const StateType& u,
                              double tauPsi,
                              arma::vec& dFdz,
                              double& adjRes) = 0;

    /**
     * @brief Computes the gradient of the objective function using exact primal and adjoint solves.
     *
     * @param[in]  z       Design vector.
     * @param[in]  tauR    Tolerance for the primal solver.
     * @param[in]  tauPsi  Tolerance for the adjoint solver.
     * @param[out] u       Primal solution.
     * @param[out] dFdz    Computed gradient vector of the objective function.
     * @param[out] adjRes  Adjoint residual norm (meaningful for iterative adjoint solves).
     * @param[out] status  Solver status from the primal solve.
     */
    virtual void evaluateGradient(const arma::vec& z,
                                  double tauR,
                                  double tauPsi,
                                  StateType& u,
                                  arma::vec& dFdz,
                                  double& adjRes,
                                  SolverStatus& status) = 0;

    /**
     * @brief Computes the objective gradient using central finite differences.
     *
     * Estimates the gradient \f$ \nabla F(\mathbf{z}) \f$ component-wise:
     * \f[
     * \frac{\partial F}{\partial z_i} \approx \frac{F(z + \varepsilon e_i) - F(z - \varepsilon e_i)}{2\varepsilon}
     * \f]
     *
     * @param[in]  z      Design vector.
     * @param[in]  eps    Perturbation step size.
     * @param[in]  tauR   Tolerance for the primal solver.
     * @param[out] dFdz   Estimated gradient (size z.n_elem) or directional derivative if p is provided.
     * @param[in]  p      Optional direction vector for computing directional derivatives.
     */
    void computeFiniteDifferenceGradient(const arma::vec& z,
                                         double eps,
                                         double tauR,
                                         arma::vec& dFdz,
                                         const arma::vec* p = nullptr);

    /**
     * @brief Returns the number of design variables (dimension of z).
     * 
     * @return Number of design parameters.
     */
    virtual int getDesignDim() const = 0;

    /**
     * @brief Returns the number of interior grid points in the simulation.
     * 
     * @return Grid size (e.g., number of mesh points without boundaries).
     */
    virtual int getGridSize() const = 0;
};

#endif // SIMULATOR_HPP