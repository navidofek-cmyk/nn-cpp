// Minimal self-contained tests for the neural network library.
// Exits with a non-zero status if any check fails.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "nn/neural_network.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "ok: " << msg << "\n";
    }
}

// The network should be able to learn the XOR function, a classic test that
// requires a hidden layer (it is not linearly separable).
void test_xor() {
    std::vector<nn::Vector> inputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    std::vector<nn::Vector> targets = {{0}, {1}, {1}, {0}};

    nn::NeuralNetwork net(2,
                          {
                              {8, nn::activations::tanh()},
                              {1, nn::activations::sigmoid()},
                          },
                          /*seed=*/7);

    nn::TrainingConfig cfg;
    cfg.epochs = 5000;
    cfg.learning_rate = 0.1;
    cfg.batch_size = 4;
    net.train(inputs, targets, cfg);

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const double pred = net.predict(inputs[i])[0];
        const double truth = targets[i][0];
        check(std::abs(pred - truth) < 0.15,
              "XOR sample " + std::to_string(i) + " (pred=" +
                  std::to_string(pred) + ")");
    }
}

// Training should drive the mean-squared error down on a smooth 1-D function.
void test_sine_regression() {
    std::vector<nn::Vector> inputs, targets;
    for (int i = 0; i < 60; ++i) {
        const double x = -3.14159 + 2 * 3.14159 * i / 59.0;
        inputs.push_back({x});
        targets.push_back({std::sin(x)});
    }

    nn::NeuralNetwork net(1,
                          {
                              {24, nn::activations::tanh()},
                              {1, nn::activations::identity()},
                          },
                          /*seed=*/11);

    const double before = net.loss(inputs, targets);

    nn::TrainingConfig cfg;
    cfg.epochs = 2000;
    cfg.learning_rate = 0.02;
    cfg.batch_size = 12;
    net.train(inputs, targets, cfg);

    const double after = net.loss(inputs, targets);
    check(after < before, "sine loss decreased (before=" +
                              std::to_string(before) + ", after=" +
                              std::to_string(after) + ")");
    check(after < 0.01, "sine loss is small (after=" + std::to_string(after) + ")");
}

// Output dimensionality and basic invariants.
void test_shapes() {
    nn::NeuralNetwork net(3,
                          {
                              {5, nn::activations::relu()},
                              {2, nn::activations::identity()},
                          });
    check(net.input_size() == 3, "input size");
    check(net.output_size() == 2, "output size");
    const auto& out = net.predict(std::vector<double>{0.1, 0.2, 0.3});
    check(out.size() == 2, "prediction size");
}

}  // namespace

int main() {
    test_shapes();
    test_xor();
    test_sine_regression();

    if (g_failures == 0) {
        std::cout << "\nAll tests passed.\n";
        return EXIT_SUCCESS;
    }
    std::cout << "\n" << g_failures << " test(s) failed.\n";
    return EXIT_FAILURE;
}
