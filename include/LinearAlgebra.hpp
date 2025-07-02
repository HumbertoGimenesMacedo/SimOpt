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
     * @brief GMRES solver with restarts.
     *
     * Approximately solve A x = b via GMRES of dimension \p m, restarting up to
     * \p maxRestart times.  Uses an internal copy of the system matrix.
     *
     * @param b             Right‐hand side vector.
     * @param tol           Convergence tolerance on the residual norm.
     * @param m             Dimension of the Krylov subspace before restart.
     * @param maxRestart    Maximum number of restarts allowed.
     * @param x             On entry: initial guess (length n). On exit: approximate solution.
     * @param finalResidual On exit: \f$\|b - A x\|\f$.
     * @throws std::runtime_error if the method fails to converge within the allowed restarts.
     */
    static void gmres(const arma::vec& b,
                          double tol,
                          int m,
                          int maxRestart,
                          arma::vec& x,
                          double& finalResidual);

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
};

#endif // LINEARALGEBRA_HPP
