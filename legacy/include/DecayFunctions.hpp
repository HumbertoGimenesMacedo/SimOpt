#ifndef DECAY_FUNCTIONS_HPP
#define DECAY_FUNCTIONS_HPP

#include <functional>

/**
 * @class DecayFunctions
 * @brief Provides a collection of static methods that generate callable decay functions,
 *        commonly used to adjust tolerances, step sizes, or other quantities over iterations.
 *
 * All methods return a `std::function<double(int)>` that maps an iteration index `k`
 * (starting at 0) to a scalar value.
 */
class DecayFunctions {
public:

    /**
     * @brief Log-Log decay function: \f$ f(k) = \frac{A}{\log(\log(k + 3))} \f$
     *
     * Use case: Slow decay ideal for very stable, gradually reducing tolerances.
     *
     * @param A Scaling constant (default: 1e5).
     * @return A decay function dependent on the outer iteration index.
     */
    static std::function<double(int)> logLogDecay(double A = 1e5);

    /**
     * @brief Log decay function: \f$ f(k) = \frac{B}{\log(k + 3)} \f$
     *
     * Use case: Moderate decay rate, good balance between stability and convergence pressure.
     *
     * @param B Scaling constant (default: 1.0).
     * @return A decay function dependent on the outer iteration index.
     */
    static std::function<double(int)> logDecay(double B = 1.0);

    /**
     * @brief Polynomial decay: \f$ f(k) = \frac{1}{(k + 1)^\alpha} \f$
     *
     * Use case: Classical decay for inexact methods and learning rates.
     *
     * @param alpha Power exponent (default: 1.0).
     * @return A decay function dependent on the outer iteration index.
     */
    static std::function<double(int)> polyDecay(double alpha = 1.0);

    /**
     * @brief Constant function: \f$ f(k) = \text{value} \f$
     *
     * Use case: Used when you want a fixed value across all iterations.
     *
     * @param value Constant value to return.
     * @return A constant decay function.
     */
    static std::function<double(int)> constant(double value);

    /**
     * @brief Exponential decay: \f$ f(k) = A \cdot e^{- \beta k} \f$
     *
     * Use case: Strong early decay that flattens over time. Useful for aggressive early convergence.
     *
     * @param A Initial value (default: 1.0).
     * @param beta Exponential rate (default: 0.1).
     * @return A decay function dependent on the outer iteration index.
     */
    static std::function<double(int)> exponentialDecay(double A = 1.0, double beta = 0.1);

    /**
     * @brief Reciprocal linear decay: \f$ f(k) = \frac{A}{k + c} \f$
     *
     * Use case: Linear-like decay with tunable shift. Less aggressive than exponential.
     *
     * @param A Scaling constant (default: 1.0).
     * @param c Shift to avoid singularity at zero (default: 1.0).
     * @return A decay function dependent on the outer iteration index.
     */
    static std::function<double(int)> reciprocalLinearDecay(double A = 1.0, double c = 1.0);

    /**
     * @brief Step decay: \f$ f(k) = \text{initialValue} \cdot (\text{decayFactor})^{\lfloor k / \text{stepInterval} \rfloor} \f$
     *
     * Use case: Used in learning rate schedules or coarse-to-fine optimization.
     *
     * @param initialValue Starting value (default: 1.0).
     * @param decayFactor Factor multiplied at each step (default: 0.5).
     * @param stepInterval Number of iterations before each drop (default: 10).
     * @return A stepwise decay function.
     */
    static std::function<double(int)> stepDecay(double initialValue = 1.0,
                                                double decayFactor = 0.5,
                                                int stepInterval = 10);

    /**
     * @brief Inverse square root decay: \f$ f(k) = \frac{A}{\sqrt{k + 1}} \f$
     *
     * Use case: Gentle decay used to maintain progress in noisy or unstable problems.
     *
     * @param A Scaling constant (default: 1.0).
     * @return A decay function dependent on the outer iteration index.
     */
    static std::function<double(int)> inverseSqrtDecay(double A = 1.0);

    /**
     * @brief Damped cosine annealing decay:
     * \f$ f(k) = A \cdot e^{-\alpha k} \cdot \left(0.5 + 0.5 \cos\left( \frac{\pi k}{T} \right) \right) \f$
     *
     * Use case: Cyclical decay with gradually vanishing amplitude, often used in annealing schedules.
     *
     * @param A Initial amplitude (default: 1.0).
     * @param T Period of cosine cycle in iterations (default: 100).
     * @param alpha Damping rate (default: 0.01). Higher values lead to faster decay.
     * @return A function that evaluates the damped cosine decay at iteration k.
     */
    static std::function<double(int)> cosineDecay(double A = 1.0, int T = 100, double alpha = 0.01);

    /**
     * @brief Log-polynomial hybrid decay: \f$ f(k) = \frac{A}{\log(k + c) \cdot (k + 1)^\alpha} \f$
     *
     * Use case: Combines slow initial decay (via log) with stronger long-term decay (via power).
     *
     * @param A Scaling constant (default: 1.0).
     * @param alpha Power exponent (default: 0.5).
     * @param c Log shift to avoid singularity (default: 3.0).
     * @return A hybrid decay function.
     */
    static std::function<double(int)> logPolyDecay(double A = 1.0,
                                                   double alpha = 0.5,
                                                   double c = 3.0);
};

#endif // DECAY_FUNCTIONS_HPP