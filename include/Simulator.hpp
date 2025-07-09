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
     * @brief Creates a zero-initialized primal state with appropriate dimensions.
     * 
     * This function should be implemented by each concrete simulator to return
     * a zero-filled matrix or vector suitable for holding the primal solution.
     * 
     * @return arma::mat A zero-initialized state object.
     */
    virtual arma::mat createZeroState() const = 0;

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
     * @brief Evaluate the objective gradient using exact primal and adjoint solves.
     *
     * @param[in]  z         Current design vector.
     * @param[in]  tauR      Tolerance for the primal solver.
     * @param[in]  tauPsi    Tolerance for the adjoint solver.
     * @param[out] u         Primal solution (filled after primal solve).
     * @param[out] dFdz      Gradient vector (filled after adjoint solve).
     * @param[out] adjRes    Norm of the adjoint residual.
     * @param[out] status    Status of the primal solve.
     */
    virtual void evaluateGradient(const arma::vec& z,
                                double tauR,
                                double tauPsi,
                                arma::mat& u,
                                arma::vec& dFdz,
                                double& adjRes,
                                SolverStatus& status) = 0;


    /**
     * @brief Computes the gradient of the objective function using central finite differences.
     *
     * This method estimates the gradient \( \nabla F(\mathbf{z}) \) by solving the forward
     * problem at perturbed parameter values and applying a symmetric (central) finite difference.
     *
     * @param z      Parameter vector \( \mathbf{z} \in \mathbb{R}^n \).
     * @param eps    Finite difference step size \( \varepsilon > 0 \).
     * @param tauR   Solver tolerance for the primal problem.
     * @param dFdz   Output gradient vector. If computing a full gradient, this will be of size `z.n_elem`.
     *               If computing a directional derivative, this will be a scalar (size 1).
     * @param p      (Optional) Pointer to a direction vector \( \mathbf{p} \in \mathbb{R}^n \).
     *               If provided, the method computes the directional derivative \( \nabla F(\mathbf{z})^\top \mathbf{p} \)
     *               and stores it in `dFdz(0)`. If null, the full gradient is computed component-wise.
     */
    void computeFiniteDifferenceGradient(const arma::vec& z,
                                        double eps,
                                        double tauR,
                                        arma::vec& dFdz,
                                        const arma::vec* p = nullptr);

    /**
     * @brief Returns the number of design variables (dimension of z).
    */
    virtual int getDesignDim() const = 0;

    /**
     * @brief Returns the number of interior grid points (M).
     */
    virtual int getGridSize() const = 0;
};
#endif // SIMULATOR_HPP