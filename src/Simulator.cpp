#include "Simulator.hpp"

void Simulator::computeFiniteDifferenceGradient(const arma::vec& z,
                                                        double eps,
                                                        double tauR,
                                                        arma::vec& dFdz) {
    const std::size_t n = z.n_elem;
    dFdz.set_size(n);

    for (std::size_t i = 0; i < n; ++i) {
        arma::vec zPlus  = z;
        arma::vec zMinus = z;
        zPlus(i)  += eps;
        zMinus(i) -= eps;

        // === Solve at z + eps e_i ===
        arma::mat uPlus;
        SolverStatus statusPlus;
        solvePrimal(zPlus, tauR, uPlus, statusPlus);

        double fPlus;
        evaluateObjective(uPlus, zPlus, fPlus);

        // === Solve at z - eps e_i ===
        arma::mat uMinus;
        SolverStatus statusMinus;
        solvePrimal(zMinus, tauR, uMinus, statusMinus);

        double fMinus;
        evaluateObjective(uMinus, zMinus, fMinus);

        // === Central Difference Approximation ===
        dFdz(i) = (fPlus - fMinus) / (2.0 * eps);
    }
}