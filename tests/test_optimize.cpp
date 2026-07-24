// Tests for the numerical optimizer (nn/optimize.hpp).
// Exits non-zero if any check fails.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "nn/optimize.hpp"

namespace {

using nn::opt::Scalar;
using nn::opt::Vec;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "ok: " << msg << "\n";
    }
}

Scalar sphere(const Vec& x) {
    Scalar s = 0;
    for (Scalar v : x) s += v * v;
    return s;
}

Scalar rosenbrock(const Vec& x) {
    const Scalar a = 1 - x[0];
    const Scalar b = x[1] - x[0] * x[0];
    return a * a + 100 * b * b;
}

Scalar rastrigin(const Vec& x) {
    using std::numbers::pi;
    Scalar s = 10.0 * static_cast<Scalar>(x.size());
    for (Scalar v : x) s += v * v - 10.0 * std::cos(2.0 * pi * v);
    return s;
}

Scalar himmelblau(const Vec& x) {
    const Scalar a = x[0] * x[0] + x[1] - 11;
    const Scalar b = x[0] + x[1] * x[1] - 7;
    return a * a + b * b;
}

// A convex bowl must be solved from any start, landing at the origin.
void test_sphere() {
    const auto r = nn::opt::minimize(sphere, {5.0, -4.0, 3.0});
    check(r.fx < 1e-8, "sphere reaches ~0 (f=" + std::to_string(r.fx) + ")");
    Scalar d = 0;
    for (Scalar v : r.x) d += v * v;
    check(std::sqrt(d) < 1e-4, "sphere minimizer near origin");
}

// The Rosenbrock banana valley: a local method should still reach (1, 1).
void test_rosenbrock() {
    const auto r = nn::opt::minimize(rosenbrock, {-1.2, 1.0});
    check(r.fx < 1e-6, "rosenbrock reaches ~0 (f=" + std::to_string(r.fx) + ")");
    check(std::abs(r.x[0] - 1.0) < 1e-2 && std::abs(r.x[1] - 1.0) < 1e-2,
          "rosenbrock minimizer near (1,1)");
}

// A single local run from a bad start typically gets stuck above the global
// minimum; multi-start should find the global minimum near f = 0.
void test_rastrigin_multistart() {
    std::mt19937 rng(1);
    const auto r =
        nn::opt::minimize_multistart(rastrigin, 2, -5.12, 5.12, 200, rng);
    check(r.fx < 1e-4,
          "rastrigin multistart finds global ~0 (f=" + std::to_string(r.fx) + ")");
}

// Himmelblau has four equal minima; from a start the method must reach one of
// them (f = 0), not necessarily a specific one.
void test_himmelblau() {
    const auto r = nn::opt::minimize(himmelblau, {1.0, 1.0});
    check(r.fx < 1e-6, "himmelblau reaches a minimum ~0 (f=" +
                           std::to_string(r.fx) + ")");
}

}  // namespace

int main() {
    test_sphere();
    test_rosenbrock();
    test_rastrigin_multistart();
    test_himmelblau();

    if (g_failures == 0) {
        std::cout << "\nAll optimizer tests passed.\n";
        return EXIT_SUCCESS;
    }
    std::cout << "\n" << g_failures << " test(s) failed.\n";
    return EXIT_FAILURE;
}
