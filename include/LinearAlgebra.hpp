#ifndef LINEARALGEBRA_HPP
#define LINEARALGEBRA_HPP

#include <armadillo>

/**
 * @file LinearAlgebra.hpp
 * @brief Collection of static linear‐algebra helper routines (Thomas, GMRES, block‐Thomas).
 */
class LinearAlgebra {
public:

    /**
     * @brief Solve a tridiagonal system with constant coefficients using the Thomas algorithm.
     *
     * The system has the form:
     * \f[
     * a \cdot x_{i-1} + b \cdot x_i + c \cdot x_{i+1} = d_i \quad \text{for } i = 0, \dots, n-1
     * \f]
     * with boundary assumptions:
     * - \( x_{-1} = 0 \)
     * - \( x_n = 0 \)
     *
     * This function uses the Thomas algorithm (a specialized Gaussian elimination) for constant diagonals.
     *
     * @param a Sub-diagonal value (same for all rows).
     * @param b Main diagonal value (same for all rows).
     * @param c Super-diagonal value (same for all rows).
     * @param d Right-hand side vector (length n).
     * @param u Output: solution vector (length n).
     */
    static void scalarThomas(double a, double b, double c,
                                 const arma::vec& d, arma::vec& u);
    
    /**
     * @brief Solve a tridiagonal system with constant coefficients using the Thomas algorithm, with refinement.
     *
     * This overload includes residual-based iterative refinement to improve solution accuracy.
     *
     * @param a Sub-diagonal value (same for all rows).
     * @param b Main diagonal value (same for all rows).
     * @param c Super-diagonal value (same for all rows).
     * @param d Right-hand side vector (length n).
     * @param u Output: solution vector (length n).
     * @param refine Whether to perform iterative refinement.
     * @param maxIter Maximum number of refinement steps.
     * @param tol Tolerance for early stopping based on residual norm.
     */
    static void scalarThomas(double a, double b, double c,
                             const arma::vec& d, arma::vec& u,
                             bool refine, int maxIter = 2, double tol = 1e-12);
    
    /**
     * @brief Compute residual vector r = d - A·u for scalar tridiagonal systems.
     *
     * Assumes A has constant coefficients (a, b, c) and boundary conditions \( u_{-1} = u_n = 0 \).
     *
     * @param a Sub-diagonal coefficient.
     * @param b Main diagonal coefficient.
     * @param c Super-diagonal coefficient.
     * @param d Right-hand side vector.
     * @param u Current solution vector.
     * @param r Output residual vector.
     */
    static void computeResidualScalar(double a, double b, double c,
                                      const arma::vec& d, const arma::vec& u,
                                      arma::vec& r);
    
    /**
     * @brief Compute the residual vector \f$ \mathbf{r} = \mathbf{d} - A \mathbf{u} \f$,
     *        where \f$ A \f$ is a block tridiagonal matrix with block entries defined by T and B.
     *
     * Assumes the solution vector \p u is zero-padded with Dirichlet boundary values,
     * and has size \f$ (M + 2) \times n \f$. The right-hand side vector \p d has size \f$ M \times n \f$.
     *
     * @param T Block on the main diagonal (n × n)
     * @param B Block on the sub- and super-diagonals (n × n)
     * @param d Right-hand side vector (length = M × n)
     * @param u Solution vector with Dirichlet padding (length = (M+2) × n)
     * @param r Output residual vector (length = M × n)
     */
    static void computeResidual(const arma::mat& T,
                                 const arma::mat& B,
                                 const arma::vec& d,
                                 const arma::vec& u,
                                 arma::vec& r);
    
    /**
     * @brief Solves a block tridiagonal linear system with zero boundary conditions using the Thomas algorithm.
     *
     * This method solves a system of the form:
     * \f[
     * \begin{bmatrix}
     * T      & B      &        &        \\
     * B      & T      & B      &        \\
     *        & \ddots & \ddots & \ddots \\
     *        &        & B      & T
     * \end{bmatrix}
     * \begin{bmatrix}
     * u_1 \\
     * u_2 \\
     * \vdots \\
     * u_M
     * \end{bmatrix}
     * =
     * \begin{bmatrix}
     * d_1 \\
     * d_2 \\
     * \vdots \\
     * d_M
     * \end{bmatrix}
     * \f]
     * with implicit homogeneous Dirichlet boundary conditions \f$ u_0 = u_{M+1} = 0 \f$.
     *
     * The blocks T and B are dense matrices of size \f$ p \times p \f$.
     * The solution is returned in a vector \f$ u \f$ of size \f$ (M+2) \cdot p \f$, with boundary entries zeroed.
     *
     * @param T Diagonal block matrix (size p × p), repeated along the main diagonal.
     * @param B Off-diagonal block matrix (size p × p), appears below and above the diagonal.
     * @param d Right-hand side vector of size M · p.
     * @param u Output vector of size (M+2) · p, filled with the solution. Boundary entries are set to zero.
     */
    static void blockThomas(const arma::mat& T,
                            const arma::mat& B,
                            const arma::vec& d,
                            arma::vec& u);
    
    static void blockThomas(const arma::mat& T,
                            const arma::mat& B,
                            const arma::vec& d,
                            arma::vec& u, 
                            bool refine,        ///< whether to apply iterative refinement
                            int maxIter = 2,    ///< number of passes
                            double tol = 1e-12  ///< residual tolerance
                            );
    
    /**
     * @brief Computes the block-sparse matrix-vector product y = A * x,
     *        where A is a block-tridiagonal matrix implicitly defined by
     *        repeated diagonal block Tt and off-diagonal block B.
     *
     * The system has M interior blocks of size P×P. Vector x is assumed to be
     * of size M×P, and the output y will also be of size M×P.
     *
     * This function infers the block size P from Tt, and the number of blocks M
     * from x.n_elem / P.
     *
     * @param Tt     Sparse main diagonal block (P×P)
     * @param B      Sparse off-diagonal block (P×P)
     * @param x      Input vector of size M×P (flattened)
     * @param y      Output vector of size M×P (flattened), will be overwritten
     * @param zeroY  If true, clears y before writing the result
     */
    static void blockSparseProduct(const arma::sp_mat& Tt,
                                const arma::sp_mat& B,
                                const arma::vec& x,
                                arma::vec& y,
                                bool zeroY = true);

    /**
     * @brief Applies a block SOR (Successive Over-Relaxation) preconditioner.
     *
     * Solves approximately \( \mathbf{z} = \mathbf{M}^{-1} \mathbf{v} \), where \( \mathbf{M} \)
     * is a block lower-triangular approximation of a block-tridiagonal matrix from the discretized
     * Laplace problem. Each block corresponds to a 1D Laplacian, and the internal part is solved
     * using the Thomas algorithm.
     *
     * The method assumes the system is divided into \( M \) blocks of size \( P \), with
     * \( P = \texttt{B.n_rows} \) and \( M = \texttt{v.n_elem} / P \). 
     * 
     * @param[in]  B  Sparse off-diagonal block matrix of size \( P \times P \)
     *                (typically corresponds to the coupling between neighboring blocks).
     * @param[in]  v  Input right-hand side vector of size \( M \cdot P \).
     * @param[out] z  Output vector of size \( M \cdot P \). Overwritten with the result.
     *
     * @note The relaxation factor \( \omega \) is computed empirically as:
     *       \f$ \omega = \mathrm{clamp}\left(2.08188 - \frac{2.52909}{M^{0.59664}}, 1.0, 2.0\right) \f$
     */
    static void sorPreconditioner(const arma::sp_mat& B,
                                const arma::vec& v,
                                arma::vec& z);

     /**
     * @brief Performs Arnoldi iteration with left preconditioning to generate an orthonormal basis of the Krylov subspace.
     *
     * Given a vector \f$ z \f$, the method constructs an orthonormal basis \f$ Q \f$ and an upper Hessenberg matrix \f$ H \f$
     * such that:
     * \f[
     *     M^{-1} A Q_m = Q_{m+1} H_m
     * \f]
     * where:
     * - \f$ A \f$ is a linear operator applied via the `applyA` callback.
     * - \f$ M^{-1} \f$ is the left preconditioner, applied via the `applyPrecond` callback.
     *
     * @param z Initial vector to start the Krylov basis generation (must be non-zero).
     * @param m Maximum number of Arnoldi iterations (dimension of Krylov subspace).
     * @param[out] Q Matrix whose columns form an orthonormal basis of the generated Krylov subspace.
     * @param[out] H Upper Hessenberg matrix resulting from the Arnoldi process.
     * @param[out] k_arnold Number of actual iterations performed (can be less than m if breakdown occurs).
     * @param applyA Function that applies A to a given vector (e.g., a lambda or function pointer).
     * @param applyPrecond Function that applies M⁻¹ (preconditioner) to a given vector.
     */
    static void arnoldi(const arma::vec& z, int m,
                       arma::mat& Q, arma::mat& H, int& k_arnold,
                       const std::function<void(const arma::vec&, arma::vec&)>& applyA,
                       const std::function<void(const arma::vec&, arma::vec&)>& applyPrecond);

    
    /**
     * @brief Implements the GMRES method with restarts and left preconditioning.
     *
     * Solves the linear system \f$ A x = b \f$ approximately using the GMRES method
     * preconditioned on the left with an SOR-based block preconditioner.
     *
     * @param b              Right-hand side vector.
     * @param tol            Convergence tolerance on the true residual norm.
     * @param m              Dimension of Krylov subspace (Arnoldi iterations).
     * @param maxRestart     Maximum number of GMRES restarts.
     * @param x              Output solution vector (will be modified).
     * @param finalResidual  Output value of final true residual norm.
     * @param Tt             Sparse matrix on block diagonal.
     * @param B              Sparse matrix on block sub-diagonal.
     */
    static void gmres(const arma::vec& b, double tol, int m, int maxRestart,
                    arma::vec& x, double& finalResidual,
                    const arma::sp_mat& Tt,
                    const arma::sp_mat& B);

    static void arnoldi(const arma::vec& z, int m,
                            arma::mat& Q, arma::mat& H, int& k_arnold,
                            const std::function<void(const arma::vec&, arma::vec&)>& applyA,
                            const std::function<void(const arma::vec&, arma::vec&)>& applyPrecond,
                            double tol, double& projectedResidualOut);
    
     static   void primalSystemProduct(const arma::vec& x, arma::vec& y,
                         double a, double b, double c);

static void solveBidiagonalPreconditioner(const arma::vec& v, arma::vec& z,
                                   double a, double b);

static void gmres1D(const arma::vec& b, double tol, int dummy_m, int maxRestart,
           arma::vec& x, double& finalResidual,
           double a, double b_diag, double c);

};

#endif // LINEARALGEBRA_HPP
