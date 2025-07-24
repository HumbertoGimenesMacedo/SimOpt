#ifndef LAPLACESIMULATOR_HPP
#define LAPLACESIMULATOR_HPP

#include "Simulator.hpp"
#include "LinearAlgebra.hpp"
#include "AdjointMethod.hpp"
#include <armadillo>

/**
 * @class LaplaceSimulator
 * @brief Concrete simulator for Laplace PDE with a polynomial boundary condition.
 */
class LaplaceSimulator : public Simulator<arma::mat> {
public:

    /**
     * @brief Construct a Laplace simulator.
     * @param L Domain length.
     * @param M Grid size.
     * @param p Polynomial degree for the non-zero boundary condition.
     */
    LaplaceSimulator(double L, int M, int p, AdjointMethod method = AdjointMethod::ITERATIVE);

    /**
     * @brief Destructor.
     */
    ~LaplaceSimulator() override = default;

    /**
     * @brief Initialize internal data structures (mesh, matrices, etc.).
     */
    void initialize() override;

    
    


    /**
     * @brief Generate a “cloud” of sample points for the Dirichlet boundary,
     *        evaluate the analytic solution at those points, and mark them in
     *        the Z_ and selected_ arrays.
     *
     * This method performs a Latin-Hypercube–style sampling over the M_+1 bins:
     *  - Builds subinterval “bins” along each axis using x_,
     *  - Randomly selects one of the four corners of each bin, without replacement,
     *  - Evaluates the analytic solution at each sampled (x,y),
     *  - Maps each (x,y) back to the nearest grid indices,
     *  - Stores the solution in Z_(row,col) and sets selected_(row,col)=true,
     *  - Finally, forces the two corner points (0,S) and (S,S) to be included.
     *
     * @note Uses x_, M_, Z_, selected_ and the analytic_solution(...) helper.
     */
    void generateCloud();

    /**
     * @brief Compute the analytic solution of the Laplace problem at given sample points.
     *
     * This helper evaluates the series solution
     * \f[
     *   u(x,y) \;=\;\sum_{n=1,3,5,\dots} \frac{8}{n^3\pi^3\sinh(n\pi)}\,
     *             \sinh(n\pi\,x)\,\sin(n\pi\,y),
     * \f]
     * truncating once terms fall below a tolerance.
     *
     * @param samples A 2×N matrix where row 0 holds x-coordinates and row 1 holds y-coordinates.
     * @return An arma::vec of length N containing u(x_i,y_i) for each column of `samples`.
     */
    arma::vec analyticalSolution(const arma::mat& samples) const;

    /**
     * @brief Solve the primal Laplace equation.
     * @param z Design vector.
     * @param tauR Residual tolerance.
     * @param u Output solution matrix.
     * @param status Status object filled with solver information.
     */
    void solvePrimal(const arma::vec& z, double tauR,
                     arma::mat& u, SolverStatus& status) override;

    /**
     * @brief Evaluate the objective function.
     * @param u Primal solution.
     * @param z Design vector.
     * @return Scalar objective value.
     */
    void evaluateObjective(const arma::mat& u, const arma::vec& z, double& f) const  override;

    /**
     * @brief Solves the adjoint system using the configured adjoint method (direct or iterative).
     *
     * This overload expects the primal solution `u` as a **matrix**, consistent with LaplaceSimulator's formulation.
     *
     * @param z        Design parameter vector.
     * @param u        Primal solution matrix.
     * @param tauPsi   Tolerance for the adjoint iterative solver (ignored in direct mode).
     * @param dFdz     Output: computed gradient of the objective function w.r.t. design variables.
     * @param adjRes   Output: residual of the adjoint system (set to -1 if direct method is used).
     */
    void solveAdjoint(const arma::vec& z, const arma::mat& u, double tauPsi,
                      arma::vec& dFdz, double& adjRes) override;

    /**
     * @brief Evaluate the gradient of the objective function for the Laplace model.
     *
     * Performs a full solve of the primal PDE system using `tauR` as the tolerance,
     * and then solves the adjoint system using `tauPsi`. The resulting gradient is
     * stored in `dFdz`, and `u` contains the final primal state. The adjoint residual
     * norm is returned in `adjRes`, and the primal solver status is provided in `status`.
     *
     * @param[in]  z         Current design vector.
     * @param[in]  tauR      Tolerance for the primal solver.
     * @param[in]  tauPsi    Tolerance for the adjoint solver.
     * @param[out] u         Primal solution (filled after primal solve).
     * @param[out] dFdz      Gradient vector (filled after adjoint solve).
     * @param[out] adjRes    Norm of the adjoint residual.
     * @param[out] status    Status of the primal solve.
     */
     void evaluateGradient(const arma::vec& z, double tauR, double tauPsi,
                          arma::mat& u, arma::vec& dFdz, double& adjRes, SolverStatus& status) override;

    
    arma::mat createZeroState() const override;

    void plotComparison(const arma::mat& uOpt,
                    const std::string& folder,
                    const std::string& filename,
                    Utils::PlotFormat format,
                    bool verbose) const override;
    
    /**
     * @brief Sets the adjoint method used by the simulator (DIRECT or ITERATIVE).
     * 
     * This allows changing the adjoint strategy after construction, without 
     * needing to recreate the simulator object.
     *
     * @param method The adjoint method to use.
     */
    void setAdjointMethod(AdjointMethod method);
                          

    /**
     * @brief Set the domain length \f$L\f$.
     * @param L Domain length (must be positive and finite).
     * @throws std::invalid_argument if L is not valid.
     */
    void setDomainLength(double L);

    /**
     * @brief Set the number of interior grid points \f$M\f$.
     * @param M Number of interior points (must be ≥ 1).
     * @throws std::invalid_argument if M is invalid.
     */
    void setNumInteriorPoints(int M);

    /**
     * @brief Set the polynomial degree \f$p\f$ for boundary condition.
     * @param p Degree of the polynomial (must be ≥ 0).
     * @throws std::invalid_argument if p is negative.
     */
    void setPolynomialDegree(int p);

    #ifdef UNIT_TESTING
        /**
         * @brief Get a const reference to the sparse matrix Tt (for unit testing only).
         */
        const arma::sp_mat& getTtSparse() const { return Tt_sparse_; }

        /**
         * @brief Get a const reference to the sparse matrix B (for unit testing only).
         */
        const arma::sp_mat& getBSparse() const { return B_sparse_; }
    #endif

    /**
     * @brief Get the dimension of the design variable \f$z\f$.
     * 
     * This corresponds to \f$p + 1\f$, where \f$p\f$ is the polynomial degree
     * used in the boundary condition representation.
     * 
     * @return int The number of design variables.
     */
    int getDesignDim() const override;

    /**
     * @brief Get the number of interior grid points \f$M\f$.
     * 
     * This is the spatial discretization resolution used in the simulation.
     * 
     * @return int The number of interior points (excluding boundaries).
     */
    int getGridSize() const override;
private:
    // === Problem Setup ===
    double L_; ///< Domain length
    int M_;    ///< Number of interior points
    int p_;    ///< Degree of boundary polynomial
    int N_;    ///< Number of elements in beta sequence
    int P_;    ///< Total grid points in one direction (M + 2)

    // === Mesh Geometry ===
    double h_;           ///< Grid spacing
    double hSquared_;    ///< h^2
    double invHSquared_; ///< 1/h^2
    double offDiag_;     ///< -1/h^2 (off-diagonal value)
    arma::vec x_;        ///< Discrete x coordinates
    arma::vec points_;   ///< Points used in ADI method

    // === Beta Sequence for ADI ===
    double betaL_, betaH_;
    arma::vec betaSequence_;

    // === Mesh Spans ===
    arma::span interior_;
    arma::span interiorp1_;
    arma::span interiorm1_;

    // === ADI Solver Matrices ===
    arma::mat bandMatrix_;
    arma::mat f_;
    arma::mat phi_, lPhi_, c_;

    // === State and Boundary Conditions ===
    arma::mat Z_;         ///< Reference values
    arma::mat selected_; ///< Selection mask (Boolean)

    // === Linear System Components ===
    arma::mat Tt_, B_;
    arma::sp_mat Tt_sparse_, B_sparse_;

    // === Gradient Calculation ===
    arma::mat dRdz_;

    // === Algorithm Parameters ===
    double omega_;

    /// How much the residual must shrink (factor of “best”) to reset stagnation.
    static constexpr double IMPROV_THRESHOLD    = 0.9999;

    /// How many iterations in a row you can go without improvement.
    static constexpr int    MAX_STAGNATION      = 10;

    /// Absolute cap on ADI iterations before giving up.
    static constexpr int    MAX_SOLVER_ITERATIONS = 1000000;

    int gmresRestart = 4;
    int gmresMaxIter = 500;

    int nInterior_;
    int startInterior_, endInterior_;
    int startBottom_, endBottom_;

    // Pointer to the selected adjoint method
    std::function<void(const arma::vec& z,
                   const arma::mat& u,
                   double tauPsi,
                   arma::vec& dFdz,
                   double& adjRes)> adjointSolverFunc_;


    void solveAdjointDirect(const arma::mat& u, arma::vec& dFdz);
    void solveAdjointIterative(const arma::mat& u, double tauPsi,
                            arma::vec& dFdz, double& adjRes);


};

#endif // LAPLACESIMULATOR_HPP