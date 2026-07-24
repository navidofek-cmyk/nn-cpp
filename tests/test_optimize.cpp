// Tests for the numerical optimizer (nn/optimize.hpp).
// Exits non-zero if any check fails.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "nn/neural_network.hpp"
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

// Integration: a neural network learns a landscape (a Gaussian well), then the
// optimizer finds the minimum of that LEARNED surface. If the network learned
// the shape well, its minimum sits close to the true well center.
void test_optimizer_on_learned_surface() {
    // True surface: single well at (0.5, -0.4).
    auto g = [](Scalar x, Scalar y) {
        return -std::exp(-((x - 0.5) * (x - 0.5) + (y + 0.4) * (y + 0.4)) / 0.3);
    };

    std::vector<nn::Vector> in, tg;
    constexpr std::size_t side = 15;
    for (std::size_t i = 0; i < side; ++i) {
        for (std::size_t j = 0; j < side; ++j) {
            const Scalar x = -2.0 + 4.0 * static_cast<Scalar>(i) / (side - 1);
            const Scalar y = -2.0 + 4.0 * static_cast<Scalar>(j) / (side - 1);
            in.push_back({x, y});
            tg.push_back({g(x, y)});
        }
    }

    nn::NeuralNetwork net(2,
                          {
                              {24, nn::activations::tanh()},
                              {24, nn::activations::tanh()},
                              {1, nn::activations::identity()},
                          },
                          /*seed=*/5);
    nn::TrainingConfig cfg;
    cfg.epochs = 2500;
    cfg.learning_rate = 0.02;
    cfg.batch_size = 32;
    net.train(in, tg, cfg);

    // Minimize the learned surface (with a soft box penalty to stay in domain).
    nn::opt::ObjFn learned = [&net](const nn::opt::Vec& p) {
        Scalar pen = 0;
        for (Scalar v : p) {
            const Scalar over = std::max(std::abs(v) - 2.0, 0.0);
            pen += over * over;
        }
        return net.predict(p)[0] + 50.0 * pen;
    };
    std::mt19937 rng(3);
    const auto r = nn::opt::minimize_multistart(learned, 2, -2.0, 2.0, 60, rng);

    const Scalar dx = r.x[0] - 0.5;
    const Scalar dy = r.x[1] + 0.4;
    check(std::sqrt(dx * dx + dy * dy) < 0.3,
          "optimizer finds the learned well near its true center");
}

}  // namespace

int main() {
    test_sphere();
    test_rosenbrock();
    test_rastrigin_multistart();
    test_himmelblau();
    test_optimizer_on_learned_surface();

    if (g_failures == 0) {
        std::cout << "\nAll optimizer tests passed.\n";
        return EXIT_SUCCESS;
    }
    std::cout << "\n" << g_failures << " test(s) failed.\n";
    return EXIT_FAILURE;
}
