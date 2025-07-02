#include "catch.hpp"
#include "LinearAlgebra.hpp"
#include <armadillo>

TEST_CASE("LinearAlgebra::thomas solves constant‐coefficient tridiagonal systems", "[thomas]") {
    arma::arma_rng::set_seed(123);

    for (int n : {5, 10, 50}) {
        // constant sub‐/main‐/super‐diagonals
        double aBar = -1.0;
        double bBar = 10.0;
        double cBar = -1.0;

        // build the full A matrix
        arma::mat A = arma::mat(n, n, arma::fill::zeros);
        for (int i = 0; i < n; ++i) {
            A(i,i) = bBar;
            if (i+1 < n) {
                A(i+1,i) = aBar;
                A(i,i+1) = cBar;
            }
        }

        // random RHS
        arma::vec d = arma::randu<arma::vec>(n);

        // Armadillo solution
        arma::vec x_expected = arma::solve(A, d);

        // Thomas solution
        arma::vec x_thomas;
        REQUIRE_NOTHROW(LinearAlgebra::scalarThomas(aBar, bBar, cBar, d, x_thomas));

        // compare entry‐wise
        for (int i = 0; i < n; ++i) {
            REQUIRE(x_thomas[i] == Approx(x_expected[i]).epsilon(1e-8));
        }
    }
}
