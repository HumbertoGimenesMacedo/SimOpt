/// @file
/// Local curvature of the reduced objective: Hessian by central differences of tight adjoint
/// gradients, and its spectrum. Its spectral radius is the local Lipschitz constant of grad F,
/// the L of Prop. 2.2 / H.6 that bounds the admissible step (H.13). For problems whose state is
/// linear in z (Laplace2D) the Hessian is constant and the estimate is exact up to rounding.
#pragma once

#include "simopt/oracle/oracle.hpp"

namespace simopt::oracle {

struct CurvatureEstimate {
    Mat hessian;
    Vec eigenvalues;           ///< ascending
    double lipschitz = kNaN;   ///< max |eigenvalue|
    double condition = kNaN;   ///< max |ev| / min |ev|
    int gradients = 0;         ///< reference gradients spent
    double seconds = 0.0;
};

CurvatureEstimate estimateCurvature(const problems::Problem& p, const Vec& z, double tol = 1e-11,
                                    double relStep = 1e-4);

}  // namespace simopt::oracle
