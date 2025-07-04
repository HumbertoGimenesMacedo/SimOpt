#ifndef SIMULATOR_HPP
#define SIMULATOR_HPP

#include <armadillo>
#include "SolverStatus.hpp"

/**
 * @file Simulator.hpp
 * @brief Abstract base class defining the interface for simulation-based optimization problems.
 * @author Humberto
 * @date 2025
 */

/**
 * @class Simulator
 * @brief Abstract base class for defining simulation models in optimization workflows.
 *
 * A Simulator defines methods to evaluate the objective function, solve the state equation,
 * compute gradients (via adjoint or finite differences), and perform any necessary initialization.
 */
class Simulator {
public:
    /**
     * @brief Virtual destructor.
     */
    virtual ~Simulator() = default;

    /**
     * @brief Perform any initialization needed before solving.
     *
     * This may include assembling matrices, generating the mesh, or precomputing static data.
     */
    virtual void initialize() = 0;

    /**
     * @brief Solve the primal PDE/system with given design parameters.
     * 
     * @param z Design vector.
     * @param tauR Tolerance for the solve.
     * @param u Output: solution matrix (e.g., PDE state).
     * @param status Output: status of the solver.
     */
    virtual void solvePrimal(const arma::vec& z, double tauR,
                             arma::mat& u, SolverStatus& status) = 0;

    /**
     * @brief Evaluate the objective function for given state and design.
     * 
     * @param u Primal solution.
     * @param z Design vector.
     * @return Objective function value.
     */
    virtual void evaluateObjective(const arma::mat& u, const arma::vec& z, double& f) const = 0;

    /**
     * @brief Solve the adjoint system and compute the gradient.
     *
     * @param u Primal solution (must be provided).
     * @param tauPsi Tolerance for the adjoint solve.
     * @param dFdz Output: gradient of the objective with respect to z.
     * @param adjointResidual Output: final residual norm of the adjoint system (if iterative).
     */
    virtual void solveAdjoint(const arma::mat& u, double tauPsi,
                              arma::vec& dFdz, double& adjointResidual) = 0;

    /**
     * @brief Evaluate the gradient using the adjoint method.
     * 
     * This function internally calls solvePrimal and solveAdjoint.
     * 
     * @param z Design vector.
     * @param tauPsi Tolerance used in both primal and adjoint solves.
     * @param dFdz Output: gradient vector.
     * @param adjointResidual Output: residual norm from adjoint (if iterative).
     */
    virtual void evaluateGradient(const arma::vec& z, double tauPsi,
                                 arma::vec& dFdz, double& adjointResidual) = 0;

    /**
     * @brief Compute gradient using finite differences (for validation).
     * 
     * This method internally evaluates the objective function at perturbed design vectors.
     * 
     * @param z Design vector.
     * @param epsilon Perturbation size for finite differences.
     * @param dFdz Output: approximated gradient vector.
     */
    virtual void computeFiniteDifferenceGradient(const arma::vec& z, double epsilon, double tauR,
                                                 arma::vec& dFdz) = 0;
};

#endif // SIMULATOR_HPP
