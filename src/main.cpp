// Demo: approximate several mathematical functions with a small MLP.
//
// For each target function we build a fresh network, train it on samples drawn
// from the function's domain, and then print a table comparing the network's
// prediction against the true value on a handful of test points.

#include <cmath>
#include <cstdio>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

#include "nn/neural_network.hpp"

namespace {

using nn::Scalar;
using nn::Vector;

// A single-variable approximation task on the domain [lo, hi].
struct Task1D {
    std::string name;
    std::function<Scalar(Scalar)> fn;
    Scalar lo;
    Scalar hi;
};

// Evenly-spaced training samples across [lo, hi].
void make_dataset_1d(const Task1D& task,
                     std::size_t count,
                     std::vector<Vector>& inputs,
                     std::vector<Vector>& targets) {
    inputs.clear();
    targets.clear();
    inputs.reserve(count);
    targets.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const Scalar t = static_cast<Scalar>(i) / static_cast<Scalar>(count - 1);
        const Scalar x = task.lo + t * (task.hi - task.lo);
        inputs.push_back({x});
        targets.push_back({task.fn(x)});
    }
}

// Report mean-absolute and max error over a dense grid, plus a small table.
void evaluate_1d(nn::NeuralNetwork& net, const Task1D& task) {
    constexpr std::size_t grid = 200;
    Scalar mae = 0;
    Scalar max_err = 0;
    for (std::size_t i = 0; i < grid; ++i) {
        const Scalar t = static_cast<Scalar>(i) / static_cast<Scalar>(grid - 1);
        const Scalar x = task.lo + t * (task.hi - task.lo);
        const Scalar pred = net.predict(std::vector<Scalar>{x})[0];
        const Scalar err = std::abs(pred - task.fn(x));
        mae += err;
        max_err = std::max(max_err, err);
    }
    mae /= static_cast<Scalar>(grid);

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "  mean abs error = " << mae
              << ",  max abs error = " << max_err << "\n";
    std::cout << "      x        f(x)      net(x)      |err|\n";
    for (int i = 0; i <= 8; ++i) {
        const Scalar t = static_cast<Scalar>(i) / 8.0;
        const Scalar x = task.lo + t * (task.hi - task.lo);
        const Scalar truth = task.fn(x);
        const Scalar pred = net.predict(std::vector<Scalar>{x})[0];
        std::cout << "  " << std::setw(8) << x
                  << "  " << std::setw(9) << truth
                  << "  " << std::setw(9) << pred
                  << "  " << std::setw(9) << std::abs(pred - truth) << "\n";
    }
    std::cout << "\n";
}

void run_task_1d(const Task1D& task) {
    std::cout << "=== Approximating f(x) = " << task.name
              << "  on [" << task.lo << ", " << task.hi << "] ===\n";

    std::vector<Vector> inputs, targets;
    make_dataset_1d(task, 120, inputs, targets);

    // Two hidden tanh layers give plenty of capacity for smooth 1-D functions;
    // a linear output lets the network represent arbitrary ranges.
    nn::NeuralNetwork net(
        /*input_size=*/1,
        {
            {32, nn::activations::tanh()},
            {32, nn::activations::tanh()},
            {1, nn::activations::identity()},
        },
        /*seed=*/1234);

    nn::TrainingConfig cfg;
    cfg.epochs = 8000;
    cfg.learning_rate = 0.03;
    cfg.batch_size = 16;
    cfg.report_every = 1000;
    cfg.on_epoch = [](std::size_t epoch, Scalar loss) {
        std::cout << "    epoch " << std::setw(5) << epoch
                  << "  loss = " << std::scientific << std::setprecision(3)
                  << loss << std::defaultfloat << "\n";
    };

    net.train(inputs, targets, cfg);
    evaluate_1d(net, task);
}

// A two-variable task on [lo, hi]^2.
struct Task2D {
    std::string name;
    std::function<Scalar(Scalar, Scalar)> fn;
    Scalar lo;
    Scalar hi;
};

void run_task_2d(const Task2D& task) {
    std::cout << "=== Approximating f(x, y) = " << task.name
              << "  on [" << task.lo << ", " << task.hi << "]^2 ===\n";

    constexpr std::size_t side = 24;  // side*side training points on a grid
    std::vector<Vector> inputs, targets;
    inputs.reserve(side * side);
    targets.reserve(side * side);
    for (std::size_t i = 0; i < side; ++i) {
        for (std::size_t j = 0; j < side; ++j) {
            const Scalar tx = static_cast<Scalar>(i) / static_cast<Scalar>(side - 1);
            const Scalar ty = static_cast<Scalar>(j) / static_cast<Scalar>(side - 1);
            const Scalar x = task.lo + tx * (task.hi - task.lo);
            const Scalar y = task.lo + ty * (task.hi - task.lo);
            inputs.push_back({x, y});
            targets.push_back({task.fn(x, y)});
        }
    }

    nn::NeuralNetwork net(
        /*input_size=*/2,
        {
            {48, nn::activations::tanh()},
            {48, nn::activations::tanh()},
            {1, nn::activations::identity()},
        },
        /*seed=*/2025);

    nn::TrainingConfig cfg;
    cfg.epochs = 3000;
    cfg.learning_rate = 0.02;
    cfg.batch_size = 32;
    cfg.report_every = 500;
    cfg.on_epoch = [](std::size_t epoch, Scalar loss) {
        std::cout << "    epoch " << std::setw(5) << epoch
                  << "  loss = " << std::scientific << std::setprecision(3)
                  << loss << std::defaultfloat << "\n";
    };

    net.train(inputs, targets, cfg);

    Scalar mae = 0, max_err = 0;
    for (const auto& in : inputs) {
        const Scalar truth = task.fn(in[0], in[1]);
        const Scalar pred = net.predict(in)[0];
        const Scalar err = std::abs(pred - truth);
        mae += err;
        max_err = std::max(max_err, err);
    }
    mae /= static_cast<Scalar>(inputs.size());
    std::cout << std::fixed << std::setprecision(5);
    std::cout << "  mean abs error = " << mae
              << ",  max abs error = " << max_err << "\n";
    std::cout << "        x         y      f(x,y)     net(x,y)\n";
    for (int k = 0; k <= 5; ++k) {
        const Scalar t = static_cast<Scalar>(k) / 5.0;
        const Scalar x = task.lo + t * (task.hi - task.lo);
        const Scalar y = task.lo + (1 - t) * (task.hi - task.lo);
        const Scalar truth = task.fn(x, y);
        const Scalar pred = net.predict(std::vector<Scalar>{x, y})[0];
        std::cout << "  " << std::setw(8) << x
                  << "  " << std::setw(8) << y
                  << "  " << std::setw(9) << truth
                  << "  " << std::setw(9) << pred << "\n";
    }
    std::cout << "\n";
}

}  // namespace

int main() {
    using std::numbers::pi;

    const std::vector<Task1D> tasks_1d = {
        {"sin(x)", [](Scalar x) { return std::sin(x); }, -pi, pi},
        {"x^2", [](Scalar x) { return x * x; }, -1.0, 1.0},
        {"exp(-x^2)  (gaussian bump)",
         [](Scalar x) { return std::exp(-x * x); }, -3.0, 3.0},
        {"0.5*sin(3x) + 0.5",
         [](Scalar x) { return 0.5 * std::sin(3.0 * x) + 0.5; }, -pi, pi},
    };

    for (const auto& task : tasks_1d) {
        run_task_1d(task);
    }

    const Task2D task_2d{
        "sin(x) * cos(y)",
        [](Scalar x, Scalar y) { return std::sin(x) * std::cos(y); },
        -pi, pi};
    run_task_2d(task_2d);

    std::cout << "Done. Each network was trained from scratch on samples of "
                 "its target function.\n";
    return 0;
}
