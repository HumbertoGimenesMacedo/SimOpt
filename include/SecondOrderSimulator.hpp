#ifndef SECOND_ORDER_SIMULATOR_HPP
#define SECOND_ORDER_SIMULATOR_HPP

#include "Simulator.hpp"
#include "AdjointMethod.hpp"  // Assumes AdjointMethod is declared in this header

/**
 * @class SecondOrderSimulator
 * @brief Concrete simulator for a 1D second-order system over a spatial domain [0, L].
 *
 * The mesh consists of P = M + 2 uniformly spaced points including boundaries.
 * The objective is to match the simulated solution with a reference profile
 * obtained by evaluating an analytical solution (using zRef) at nP sampled points.
 */
class SecondOrderSimulator : public Simulator {
public:
    /**
     * @brief Constructor for the 1D second-order simulator.
     * 
     * @param M       Number of interior grid points (total points = M + 2).
     * @param L       Domain length.
     * @param nP      Number of reference sample points.
     * @param zRef    Reference design vector used to generate the target profile
     *                (default: {1, -3, 1, 1, 1, -5, 0, 0}).
     * @param method  Adjoint method to use (default: ITERATIVE).
     */
    SecondOrderSimulator(int M, double L, int nP,
                         const arma::vec& zRef = arma::vec{1, -3, 1, 1, 1, -5, 0, 0},
                         AdjointMethod method = AdjointMethod::ITERATIVE);

    /**
     * @brief Initialize the simulator before any solve.
     *
     * This may include grid generation, allocating buffers, or any necessary precomputations.
     */
    void initialize() override;

    /**
     * @brief Create a zero-filled primal state of appropriate dimensions.
     * 
     * @return arma::mat A zero-initialized matrix for the primal solution.
     */
    arma::mat createZeroState() const override;

    /**
     * @brief Solve the forward (primal) system using the current design vector.
     * 
     * @param z      Design vector.
     * @param tauR   Tolerance for the forward solver.
     * @param u      Output: solution matrix (primal state).
     * @param status Output: solver status and metadata.
     */
    void solvePrimal(const arma::vec& z, double tauR,
                     arma::mat& u, SolverStatus& status) override;

    /**
     * @brief Evaluates the objective function as the squared error at sampled points.
     *
     * The objective is:
     * \f[
     *   F(\mathbf{z}) = \sum_{i \in \mathcal{S}} \left( u_i - u^\text{ref}_i \right)^2
     * \f]
     *
     * @param u Primal solution vector (size P_)
     * @param z Design vector (not used in this method)
     * @param f Output: scalar objective value
     */
    void evaluateObjective(const arma::mat& u, const arma::vec& z, double& f) const override;

    /**
     * @brief Solve the adjoint system and compute the gradient.
     * 
     * @param u               Primal solution (input).
     * @param tauPsi          Adjoint solver tolerance.
     * @param dFdz            Output: gradient of the objective w.r.t. design.
     * @param adjointResidual Output: final residual norm from the adjoint solve.
     */
    void solveAdjoint(const arma::mat& u, double tauPsi,
                      arma::vec& dFdz, double& adjointResidual) override;

    /**
     * @brief Perform both primal and adjoint solves to compute the gradient.
     *
     * @param z       Current design vector.
     * @param tauR    Tolerance for the primal solver.
     * @param tauPsi  Tolerance for the adjoint solver.
     * @param u       Output: primal solution.
     * @param dFdz    Output: objective gradient.
     * @param adjRes  Output: adjoint residual norm.
     * @param status  Output: solver status from the primal solve.
     */
    void evaluateGradient(const arma::vec& z,
                          double tauR,
                          double tauPsi,
                          arma::mat& u,
                          arma::vec& dFdz,
                          double& adjRes,
                          SolverStatus& status) override;

    /**
     * @brief Get the number of design variables.
     * 
     * @return Number of components in z (typically 8).
     */
    int getDesignDim() const override;

    /**
     * @brief Get the number of interior grid points.
     * 
     * @return M (not including boundary points).
     */
    int getGridSize() const override;

    /**
     * @brief Evaluates the analytical solution at a given point x for the design vector z.
     *
     * This method computes the value of a parameterized analytical function derived from
     * a second-order linear differential equation with constant coefficients and additional
     * polynomial terms. The analytical expression depends on the entries of the design vector z,
     * which must be of size 8 and follow a specific structure:
     * 
     * - z(0) to z(2): coefficients related to the homogeneous exponential solution
     * - z(3) to z(5): coefficients for the particular polynomial solution
     * - z(6), z(7): boundary conditions or function values at endpoints
     *
     * The final expression includes:
     * - two exponentials weighted by k1 and k2
     * - a quadratic polynomial
     * - constant correction terms to ensure consistency with boundary data
     * 
     * @param z Design vector of size 8.
     * @param x Spatial point where the solution is evaluated.
     * @return Value of the analytical solution at x.
     */
    double analyticalSolution(const arma::vec& z, double x) const;

    /**
     * @brief Get the current reference design vector \f$ \mathbf{z}_{\text{ref}} \f$.
     * 
     * @return const arma::vec& Reference to the current zRef_ vector.
     */
    const arma::vec& getZRef() const;

    /**
     * @brief Set a new reference design vector \f$ \mathbf{z}_{\text{ref}} \f$.
     * 
     * This will replace the internal zRef_ but does NOT reinitialize any dependent data.
     * If you change the reference, you must manually call initialize() again if needed.
     * 
     * @param zRef New reference design vector (should have size 8).
     */
    void setZRef(const arma::vec& zRef);

    /**
     * @brief Returns the spatial grid vector x_ of size P = M + 2.
     * 
     * This grid includes boundary points: x = 0, dx, 2dx, ..., L.
     * Useful for evaluating solutions or comparing against analytical values.
     * 
     * @return const reference to the grid vector
     */
    const arma::vec& getGrid() const;

    /**
     * @brief Solves the discrete adjoint system using a direct (Thomas) method.
     *
     * This method solves the adjoint equation associated with the second-order
     * simulation model, assuming the primal solution `u` is already available
     * and the design vector `z` is provided.
     *
     * The gradient of the objective function with respect to the design
     * variables is computed and stored in `dFdz`.
     *
     * @param z      Design vector used in the simulation.
     * @param u      Primal solution vector corresponding to the state equation.
     * @param dFdz   Output vector that will hold the gradient of the objective
     *               with respect to the design vector.
     */
    void solveAdjointDirect(const arma::vec& z,
                            const arma::vec& u,
                            arma::vec& dFdz);

    /**
     * @brief Solves the adjoint problem iteratively and computes the gradient of the objective.
     *
     * This method computes the adjoint vector \f$ \boldsymbol{\psi} \f$ by solving the
     * linear adjoint system arising from the discretization of the PDE using an
     * iterative tridiagonal solver. It then evaluates the gradient \f$ \nabla F(\mathbf{z}) \f$
     * via the adjoint approach.
     *
     * The computed adjoint satisfies:
     * \f[
     * \left( a_{\text{bar}} \cdot \psi_{j-1} + b_{\text{bar}} \cdot \psi_j + c_{\text{bar}} \cdot \psi_{j+1} \right)
     * = \frac{\partial F}{\partial u_j}, \quad \text{for interior } j
     * \f]
     * where the coefficients \f$ a_{\text{bar}}, b_{\text{bar}}, c_{\text{bar}} \f$ depend on \f$ \mathbf{z} \f$.
     *
     * @param z        Current design vector \f$ \mathbf{z} \in \mathbb{R}^8 \f$.
     * @param u        Primal solution vector \f$ \mathbf{u} \in \mathbb{R}^{M+2} \f$.
     * @param tauPsi   Tolerance for the iterative adjoint solver.
     * @param dFdz     Output gradient vector \f$ \nabla F(\mathbf{z}) \f$ (size 8).
     * @param adjRes   Output residual norm of the adjoint solution.
     */
    void solveAdjointIterative(const arma::vec& z,
                            const arma::vec& u,
                            double tauPsi,
                            arma::vec& dFdz,
                            double& adjRes);

protected:
      // === Mesh and Domain ===

    int M_;           ///< Number of interior grid points (excluding boundaries)
    int P_;           ///< Total number of grid points including boundaries (P = M + 2)
    double L_;        ///< Length of the spatial domain [0, L]
    int nP_;          ///< Number of points sampled from the domain for comparison with the reference

    arma::vec x_;     ///< Spatial grid vector of size P, uniformly spaced in [0, L]
    arma::vec xS_;    ///< Squared mesh points, i.e., x_i² for each grid point x_i

    // === Reference Data ===

    arma::vec zRef_;      ///< Reference design vector (size 8), used to compute target solution
    arma::uvec S_;        ///< Indices of the sampled points within the grid (size nP_)
    arma::vec refValues_; ///< Reference values at sampled locations (same size as S_)

    // === Finite Difference Constants ===

    double dx_;           ///< Grid spacing between adjacent points (dx = L / (M + 1))
    double dxSquare_;     ///< Square of the grid spacing (dx²)
    double invDxSquare_;  ///< Inverse of dx², commonly used in second derivative approximations
    double inv2Dx_;       ///< Inverse of 2·dx, commonly used in central difference gradients

    // === Adjoint Method ===

    AdjointMethod method_; ///< Method used to solve the adjoint system (e.g., ITERATIVE or ANALYTIC)

    arma::vec xRef_;  ///< Sampled spatial coordinates from the grid (subset of x_)
    arma::vec uRef_;  ///< Analytical reference values evaluated at xRef_ using zRef_

    // === Solver Working Vectors ===

    arma::vec phi_;    ///< Steady-state solution vector (primal state at convergence)
    arma::vec lPhi_;   ///< Residual vector evaluated at phi_
    arma::vec c_;      ///< Correction vector (used in iterative updates or defect correction)

    double spectralFactor_;  ///< Spectral factor cos(pi / (M + 1)), used for tuning SOR or preconditioners

        // === Solver convergence parameters ===

    static constexpr double IMPROV_THRESHOLD     = 1.0 - 1e-4;  ///< Required improvement factor to reset stagnation
    static constexpr int    MAX_STAGNATION       = 10;          ///< Max allowed iterations without significant improvement
    static constexpr int    MAX_SOLVER_ITERATIONS = 1000000;        ///< Hard limit on solver iterations per call
};
#endif // SECOND_ORDER_SIMULATOR_HPP
