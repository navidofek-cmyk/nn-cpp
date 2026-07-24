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

// Generalization: train on one set of points, then check the error on points
// the network never saw during training (a held-out validation set). Low error
// on unseen data means the network learned the shape of the function, not just
// memorized the training samples.
void test_generalization() {
    // Training points: 40 samples on [-pi, pi] at even positions.
    std::vector<nn::Vector> train_in, train_tg;
    for (int i = 0; i < 40; ++i) {
        const double x = -3.14159 + 2 * 3.14159 * i / 39.0;
        train_in.push_back({x});
        train_tg.push_back({std::sin(x)});
    }
    // Validation points: 25 samples at DIFFERENT positions (offset), so they do
    // not coincide with the training points.
    std::vector<nn::Vector> val_in, val_tg;
    for (int i = 0; i < 25; ++i) {
        const double x = -3.0 + 6.0 * (i + 0.5) / 25.0;
        val_in.push_back({x});
        val_tg.push_back({std::sin(x)});
    }

    nn::NeuralNetwork net(1,
                          {
                              {24, nn::activations::tanh()},
                              {1, nn::activations::identity()},
                          },
                          /*seed=*/13);

    nn::TrainingConfig cfg;
    cfg.epochs = 3000;
    cfg.learning_rate = 0.02;
    cfg.batch_size = 8;
    net.train(train_in, train_tg, cfg);

    // Error on the validation set (unseen data) must be small.
    const double val_loss = net.loss(val_in, val_tg);
    check(val_loss < 0.02,
          "generalizes to unseen data (val loss=" + std::to_string(val_loss) + ")");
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
    test_generalization();
    test_sine_regression();

    if (g_failures == 0) {
        std::cout << "\nAll tests passed.\n";
        return EXIT_SUCCESS;
    }
    std::cout << "\n" << g_failures << " test(s) failed.\n";
    return EXIT_FAILURE;
}
