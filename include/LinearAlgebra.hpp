#ifndef LINEARALGEBRA_HPP
#define LINEARALGEBRA_HPP

#include <armadillo>
#include <petscksp.h>

/**
 * @file LinearAlgebra.hpp
 * @brief Collection of static linear‐algebra helper routines (Thomas, GMRES, block‐Thomas).
 */
class LinearAlgebra {
public:

    /// \brief Context for PETSc GMRES using shell matrix and custom preconditioner.
    struct GmresContext {
        int M;                       ///< Number of blocks in block-tridiagonal system
        int P;                       ///< Size of each block
        const arma::sp_mat* Tt;      ///< Pointer to Tᵗ matrix
        const arma::sp_mat* B;       ///< Pointer to B matrix

        arma::vec x_arma;            ///< Reusable buffer for input vector
        arma::vec y_arma;            ///< Reusable buffer for output vector
        std::vector<PetscInt> indices;  ///< Reusable index vector

        /// \brief Initialize internal buffers based on M and P
        void initializeBuffers() {
            int n = M * P;
            x_arma.set_size(n);
            y_arma.set_size(n);
            indices.resize(n);
            std::iota(indices.begin(), indices.end(), 0);
        }
    };

    /// \brief PETSc shell matrix multiplication using custom blockSparseProduct.
    /// \param A PETSc shell matrix.
    /// \param x Input vector.
    /// \param y Output vector A * x.
    /// \return 0 on success.
    static PetscErrorCode ApplyA(Mat A, Vec x, Vec y);

    /// \brief PETSc shell preconditioner using custom SOR.
    /// \param pc PETSc preconditioner context.
    /// \param x Input vector.
    /// \param y Output vector M^{-1} * x.
    /// \return 0 on success.
    static PetscErrorCode ApplyPrecond(PC pc, Vec x, Vec y);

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
     * @brief Solve a block‐tridiagonal system (block‐Thomas).
     *
     * Given blocks \p T (sub‐ and super‐diagonal) and \p B (main‐diagonal),
     * solves the system for a right‐hand side \p d (length = M × n).  
     * The output \p u has length = (M+2) × n.
     *
     * @param T Block sub‐ and super‐diagonal matrix (size n×n).
     * @param B Block main‐diagonal matrix (size n×n).
     * @param d Right‐hand side vector of length M × n.
     * @param u Output solution vector of length (M+2) × n.
     * @throws std::invalid_argument if dimensions are incompatible.
     */
    static void blockThomas(const arma::mat& T,
                                  const arma::mat& B,
                                  const arma::vec& d,
                                  arma::vec& u);
    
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
