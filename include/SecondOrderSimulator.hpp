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
class SecondOrderSimulator : public Simulator<arma::vec>{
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
                         const arma::vec& zRef = arma::vec{1, -3, -4, 1, 1, 5, 0, 0},
                         AdjointMethod method = AdjointMethod::ITERATIVE);

    /**
     * @brief Initialize the simulator before any solve.
     *
     * This may include grid generation, allocating buffers, or any necessary precomputations.
     */
    void initialize() override;

    arma::vec createZeroState() const override;

    /**
     * @brief Solve the forward (primal) system using the current design vector.
     * 
     * @param z      Design vector.
     * @param tauR   Tolerance for the forward solver.
     * @param u      Output: solution matrix (primal state).
     * @param status Output: solver status and metadata.
     */
    void solvePrimal(const arma::vec& z, double tauR,
                     arma::vec& u, SolverStatus& status) override;

    /// Plot optimized solution against reference and save in the given folder
    void plotComparison(const arma::vec& uOpt,
                    const std::string& folder,
                    const std::string& filename,
                    Utils::PlotFormat format,
                    bool verbose) const override;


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
    void evaluateObjective(const arma::vec& u, const arma::vec& z, double& f) const override;

    /**
     * @brief Solves the adjoint system using the selected adjoint method (direct or iterative).
     *
     * This overload expects the primal solution `u` as a vector.
     *
     * @param z        Design parameter vector.
     * @param u        Primal solution vector.
     * @param tauPsi   Tolerance for the adjoint iterative solver (ignored in direct mode).
     * @param dFdz     Output: computed gradient of the objective function w.r.t. design variables.
     * @param adjRes   Output: residual of the adjoint system (set to -1 if direct method is used).
     */
    void solveAdjoint(const arma::vec& z,
                    const arma::vec& u,
                    double tauPsi,
                    arma::vec& dFdz,
                    double& adjRes) override;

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
      void evaluateGradient(const arma::vec& z, double tauR, double tauPsi,
                          arma::vec& u, arma::vec& dFdz, double& adjRes, SolverStatus& status) override;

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

    /**
     * @brief Solves a linear tridiagonal system using the SOR (Successive Over-Relaxation) method with boundary zero padding.
     *
     * This method solves a linear system \( A \mathbf{y} = \mathbf{d} \), where \( A \) is a tridiagonal matrix of size \( M \times M \)
     * with constant coefficients:
     * - Sub-diagonal: \( aBar \)
     * - Main diagonal: \( bBar \)
     * - Super-diagonal: \( cBar \)
     *
     * The right-hand side is given by `dBar` (size \( M \)), and the solution \( \mathbf{y} \) is embedded in a vector
     * of size \( M + 2 \) (`sol`), where the first and last elements are always zero (zero boundary padding).
     *
     * Internally, the method applies the SOR iteration to the interior points (indices 1 to \( M \)), using:
     * - A relaxation factor computed based on the spectral radius approximation.
     * - Forward recurrence to compute corrections efficiently.
     * - A residual norm check to stop when the 2-norm of the residual falls below the given tolerance `tol`.
     *
     * The method reuses internal preallocated working vectors (`y_`, `cTri_`, and `lY_`) to reduce allocation overhead across multiple calls.
     *
     * @param[in]  aBar  Constant coefficient for the sub-diagonal elements of \( A \).
     * @param[in]  bBar  Constant coefficient for the main diagonal elements of \( A \).
     * @param[in]  cBar  Constant coefficient for the super-diagonal elements of \( A \).
     * @param[in]  dBar  Right-hand side vector of the system \( \mathbf{d} \), with size \( M \).
     * @param[in]  tol   Convergence tolerance on the residual norm (2-norm of the residual vector).
     * @param[out] sol   Output solution vector of size \( M + 2 \), containing:
     *                   - Interior solution in indices 1 to \( M \).
     *                   - Zero-padded boundaries at indices 0 and \( M + 1 \).
     * @param[out] rb    Output final residual norm achieved upon convergence or maximum iterations.
     *
     * @note The maximum number of iterations is controlled by `MAX_SOLVER_ITERATIONS`.
     *       If convergence is not achieved within this limit, the last computed solution is returned.
     * @note The method assumes the solver-related working vectors have been properly initialized,
     *       typically done in the class's `initialize()` method.
     */
    void tridiagonalSolver(double aBar, double bBar, double cBar,
                        const arma::vec& dBar, double tol,
                        arma::vec& sol, double& rb);
    
    /**
     * @brief Sets the adjoint method strategy (Direct or Iterative).
     *
     * This binds the internal adjoint solver function pointer to the appropriate method.
     *
     * @param method The desired adjoint method (AdjointMethod::DIRECT or AdjointMethod::ITERATIVE).
     */
    void setAdjointMethod(AdjointMethod method);

/// Getter for sampled spatial coordinates (xRef_)
const arma::vec& getXRef() const;

/// Getter for reference analytical solution values (uRef_)
const arma::vec& getURef() const;
        
protected:
    // === Mesh and Domain ===

    int    M_;     ///< Number of interior grid points (excluding boundaries)
    int    P_;     ///< Total number of grid points including boundaries (P = M + 2)
    double L_;     ///< Length of the spatial domain [0, L]
    int    nP_;    ///< Number of points sampled from the domain for comparison with the reference

    arma::vec x_;  ///< Spatial grid vector of size P, uniformly spaced in [0, L]
    arma::vec xS_; ///< Squared mesh points, i.e., \( x_i^2 \) for each grid point \( x_i \)

    // === Finite Difference Constants ===

    double dx_;           ///< Grid spacing between adjacent points (dx = L / (M + 1))
    double dxSquare_;     ///< Square of the grid spacing (dx²)
    double invDxSquare_;  ///< Inverse of dx², commonly used in second derivative approximations
    double inv2Dx_;       ///< Inverse of 2·dx, commonly used in central difference gradients

    // === Reference Data ===

    arma::vec zRef_;  ///< Reference design vector (size 8), used to compute target solution
    arma::uvec S_;    ///< Indices of the sampled points within the grid (size nP_)
    arma::vec xRef_;  ///< Sampled spatial coordinates from the grid (subset of x_)
    arma::vec uRef_;  ///< Analytical reference values evaluated at xRef_ using zRef_

    // === Adjoint Method Configuration ===

    AdjointMethod method_; ///< Method used to solve the adjoint system (e.g., ITERATIVE or ANALYTIC)

    // === Primal Solver Working Vectors ===

    arma::vec phi_;  ///< Steady-state solution vector (primal state at convergence)
    arma::vec lPhi_; ///< Residual vector evaluated at phi_
    arma::vec c_;    ///< Correction vector (used in iterative updates or defect correction)

    double spectralFactor_;  ///< Spectral factor cos(pi / (M + 1)), used for tuning SOR or preconditioners

    // === Adjoint Iterative Solver Working Vectors ===

    arma::vec y_;     ///< Working vector used in the iterative tridiagonal solver (size M_ + 2)
    arma::vec cTri_;  ///< Correction vector for the recurrence step in the tridiagonal solver (size M_ + 2)
    arma::vec lY_;    ///< Residual vector in the tridiagonal solver iterations (size M_ + 2)

    double lambda_ = 10.0;  // Default weight

     /**
     * @brief Function wrapper for the adjoint solver strategy.
     * 
     * Binds to either `solveAdjointDirect` or `solveAdjointIterative` depending on the configured method.
     * Signature: (u, tauPsi, dFdz, adjRes)
     */
    std::function<void(const arma::vec& z,
                   const arma::vec& u,
                   double tauPsi,
                   arma::vec& dFdz,
                   double& adjRes)> adjointSolverFunc_;

    // === Solver Convergence Parameters ===

    static constexpr double IMPROV_THRESHOLD      = 1.0 - 1e-4; ///< Required improvement factor to reset stagnation
    static constexpr int    MAX_STAGNATION        = 10;         ///< Max allowed iterations without significant improvement
    static constexpr int    MAX_SOLVER_ITERATIONS = 10000000;    ///< Hard limit on solver iterations per call
      static const int MAX_REDUCTIONS = 36;

    double xScale_, xScaleSquare_;
    arma::vec xNormalized_, xNormalizedSquared_;
    double dxNormalized_, dxSquareNormalized_;


};
#endif // SECOND_ORDER_SIMULATOR_HPP
