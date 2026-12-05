#include "Simulator.hpp"

template <typename StateType>
void Simulator<StateType>::computeFiniteDifferenceGradient(
    const arma::vec& z,
    double eps,
    double tauR,
    arma::vec& dFdz,
    const arma::vec* p
)
{
    const std::size_t n = z.n_elem;

    if (p == nullptr) {
        // === Canonical basis: standard component-wise FD ===
        dFdz.set_size(n);
        for (std::size_t i = 0; i < n; ++i) {
            arma::vec zPlus  = z;
            arma::vec zMinus = z;
            zPlus(i)  += eps;
            zMinus(i) -= eps;

            StateType uPlus, uMinus;
            SolverStatus statusPlus, statusMinus;

            solvePrimal(zPlus, tauR, uPlus, statusPlus);
            solvePrimal(zMinus, tauR, uMinus, statusMinus);

            double fPlus, fMinus;
            evaluateObjective(uPlus, zPlus, fPlus);
            evaluateObjective(uMinus, zMinus, fMinus);

            dFdz(i) = (fPlus - fMinus) / (2.0 * eps);
        }
    } else {
        // === Directional derivative along vector *p ===
        double fPlus, fMinus;
        arma::vec zPlus  = z + eps * (*p);
        arma::vec zMinus = z - eps * (*p);

        StateType uPlus, uMinus;
        SolverStatus statusPlus, statusMinus;

        solvePrimal(zPlus, tauR, uPlus, statusPlus);
        solvePrimal(zMinus, tauR, uMinus, statusMinus);

        evaluateObjective(uPlus, zPlus, fPlus);
        evaluateObjective(uMinus, zMinus, fMinus);

        dFdz.set_size(1);  // only one scalar directional derivative
        dFdz(0) = (fPlus - fMinus) / (2.0 * eps);
    }
}

template class Simulator<arma::mat>;
template class Simulator<arma::vec>;