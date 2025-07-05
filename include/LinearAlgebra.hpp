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
     * @brief Solve a constant‐coefficient tridiagonal system via the Thomas algorithm.
     *
     * Solves  
     * \f[ a\,u_{i-1} + b\,u_i + c\,u_{i+1} = d_i,\quad i=0,\dots,n-1, \f]  
     * for \f$\{u_i\}\f$, assuming scalar sub‐, main‐, and super‐diagonal entries.
     *
     * @param aBar Sub‐diagonal constant \f$a\f$.
     * @param bBar Main‐diagonal constant \f$b\f$ (must be non‐zero).
     * @param cBar Super‐diagonal constant \f$c\f$.
     * @param dBar Right‐hand side vector of length \f$n\f$.
     * @param u    Output solution vector of length \f$n\f$.
     * @throws std::invalid_argument if \f$bBar==0\f$ or sizes mismatch.
     */
    static void scalarThomas(double aBar,
                       double bBar,
                       double cBar,
                       const arma::vec& dBar,
                       arma::vec& u);
    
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
     * @brief Performs a block sparse matrix-vector product y = Ax where A has a block-tridiagonal structure  
     *        with Tt as the main block matrix and B the off-diagonal matrix.
     * The output vector y is updated in-place as:
     *   y_i = Tt * x_i
     *       + B * x_{i-1} (if i > 0)
     *       + B * x_{i+1} (if i < M-1)
     *
     * @param M Number of blocks.
     * @param P Block size (number of rows/cols per block).
     * @param Tt Main block matrix (size PxP).
     * @param B Off-diagonal block matrix (size PxP).
     * @param x Input vector (size M*P).
     * @param y Output vector (size M*P).
     * @param zeroY If true, initializes y to zeros before accumulation.
     */
    static void blockSparseProduct(int M, int P,
                                         const arma::sp_mat& Tt,
                                         const arma::sp_mat& B,
                                         const arma::vec& x,
                                         arma::vec& y,
                                         bool zeroY = true);

    /**
     * @brief Applies a block SOR (Successive Over-Relaxation) preconditioner.
     *
     * Solves for \( \mathbf{z} = \mathbf{M}^{-1} \mathbf{v} \), where \( \mathbf{M} \)
     * approximates the block-tridiagonal system matrix in the Laplace problem.
     * Each block is a 1D Laplacian solved efficiently using the Thomas algorithm.
     *
     * @param M Number of blocks (grid in x-direction)
     * @param P Block size (grid in y-direction, including boundaries)
     * @param B Sparse off-diagonal block coupling matrix
     * @param v Input vector (right-hand side), of size M * P
     * @param z Output vector (solution approximation), same size as v
     */
    static void sorPreconditioner(int M, int P,
                                const arma::sp_mat& B,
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
     * @param M              Number of blocks (grid points along one direction).
     * @param P              Block size (typically M + 2).
     * @param Tt             Sparse matrix on block diagonal.
     * @param B              Sparse matrix on block sub-diagonal.
     */
    static void gmres(const arma::vec& b, double tol, int m, int maxRestart,
                    arma::vec& x, double& finalResidual,
                    int M, int P,
                    const arma::sp_mat& Tt,
                    const arma::sp_mat& B);

};

#endif // LINEARALGEBRA_HPP
