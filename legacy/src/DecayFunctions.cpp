#include "DecayFunctions.hpp"
#include <cmath>
#include <stdexcept>

std::function<double(int)> DecayFunctions::logLogDecay(double A) {
    return [A](int k) {
        double logK = std::log(k + 3);
        return A / std::log(logK);
    };
}

std::function<double(int)> DecayFunctions::logDecay(double B) {
    return [B](int k) {
        return B / std::log(k + 3);
    };
}

std::function<double(int)> DecayFunctions::polyDecay(double alpha) {
    return [alpha](int k) {
        return 1.0 / std::pow(k + 1.0, alpha);
    };
}

std::function<double(int)> DecayFunctions::constant(double value) {
    return [value](int) {
        return value;
    };
}

std::function<double(int)> DecayFunctions::exponentialDecay(double A, double beta) {
    return [A, beta](int k) {
        return A * std::exp(-beta * k);
    };
}

std::function<double(int)> DecayFunctions::reciprocalLinearDecay(double A, double c) {
    return [A, c](int k) {
        return A / (k + c);
    };
}

std::function<double(int)> DecayFunctions::stepDecay(double initialValue, double decayFactor, int stepInterval) {
    return [initialValue, decayFactor, stepInterval](int k) {
        int numSteps = k / stepInterval;
        return initialValue * std::pow(decayFactor, numSteps);
    };
}

std::function<double(int)> DecayFunctions::inverseSqrtDecay(double A) {
    return [A](int k) {
        return A / std::sqrt(k + 1.0);
    };
}

std::function<double(int)> DecayFunctions::cosineDecay(double A, int T, double alpha) {
    return [A, T, alpha](int k) -> double {
        double decay = std::exp(-alpha * k);
        double cosine = 0.5 + 0.5 * std::cos(M_PI * static_cast<double>(k) / T);
        return A * decay * cosine;
    };
}

std::function<double(int)> DecayFunctions::logPolyDecay(double A, double alpha, double c) {
    return [A, alpha, c](int k) {
        double denom = std::log(k + c) * std::pow(k + 1.0, alpha);
        return A / denom;
    };
}