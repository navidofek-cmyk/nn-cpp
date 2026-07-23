#ifndef NN_NEURAL_NETWORK_HPP
#define NN_NEURAL_NETWORK_HPP

// A small, dependency-free feed-forward neural network (multi-layer
// perceptron) with back-propagation, written in modern C++20.
//
// The design goals are clarity and self-containment rather than raw
// performance: everything lives in this single header, uses only the
// standard library, and is easy to read end-to-end.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace nn {

using Scalar = double;
using Vector = std::vector<Scalar>;

// ---------------------------------------------------------------------------
// Activation functions
// ---------------------------------------------------------------------------
//
// Each activation bundles the function `f` together with its derivative `df`.
// The derivative is expressed in terms of the *activated* value `y = f(x)`
// where that is convenient (as it is for sigmoid and tanh), and otherwise in
// terms of the pre-activation `x`.

struct Activation {
    // f(x): applied to the pre-activation.
    std::function<Scalar(Scalar)> f;
    // df(x, y): derivative, given pre-activation x and post-activation y = f(x).
    std::function<Scalar(Scalar, Scalar)> df;
    std::string name;
};

namespace activations {

inline Activation sigmoid() {
    return {
        [](Scalar x) { return Scalar{1} / (Scalar{1} + std::exp(-x)); },
        [](Scalar /*x*/, Scalar y) { return y * (Scalar{1} - y); },
        "sigmoid",
    };
}

inline Activation tanh() {
    return {
        [](Scalar x) { return std::tanh(x); },
        [](Scalar /*x*/, Scalar y) { return Scalar{1} - y * y; },
        "tanh",
    };
}

inline Activation relu() {
    return {
        [](Scalar x) { return x > Scalar{0} ? x : Scalar{0}; },
        [](Scalar x, Scalar /*y*/) { return x > Scalar{0} ? Scalar{1} : Scalar{0}; },
        "relu",
    };
}

inline Activation leaky_relu(Scalar alpha = Scalar{0.01}) {
    return {
        [alpha](Scalar x) { return x > Scalar{0} ? x : alpha * x; },
        [alpha](Scalar x, Scalar /*y*/) { return x > Scalar{0} ? Scalar{1} : alpha; },
        "leaky_relu",
    };
}

inline Activation identity() {
    return {
        [](Scalar x) { return x; },
        [](Scalar /*x*/, Scalar /*y*/) { return Scalar{1}; },
        "identity",
    };
}

}  // namespace activations

// ---------------------------------------------------------------------------
// A single fully-connected layer
// ---------------------------------------------------------------------------

class Layer {
public:
    Layer(std::size_t in_size, std::size_t out_size, Activation activation)
        : in_size_(in_size),
          out_size_(out_size),
          activation_(std::move(activation)),
          weights_(out_size * in_size),
          biases_(out_size, Scalar{0}),
          pre_activation_(out_size),
          output_(out_size),
          delta_(out_size) {}

    // Initialise weights using He/Xavier-style scaling based on fan-in.
    template <class RNG>
    void initialize(RNG& rng) {
        const Scalar limit = std::sqrt(Scalar{6} / static_cast<Scalar>(in_size_ + out_size_));
        std::uniform_real_distribution<Scalar> dist(-limit, limit);
        for (auto& w : weights_) {
            w = dist(rng);
        }
        std::fill(biases_.begin(), biases_.end(), Scalar{0});
    }

    // Forward pass: compute output = activation(W * input + b).
    const Vector& forward(std::span<const Scalar> input) {
        for (std::size_t o = 0; o < out_size_; ++o) {
            Scalar sum = biases_[o];
            const std::size_t row = o * in_size_;
            for (std::size_t i = 0; i < in_size_; ++i) {
                sum += weights_[row + i] * input[i];
            }
            pre_activation_[o] = sum;
            output_[o] = activation_.f(sum);
        }
        return output_;
    }

    std::size_t in_size() const noexcept { return in_size_; }
    std::size_t out_size() const noexcept { return out_size_; }

    const Vector& output() const noexcept { return output_; }
    const Vector& pre_activation() const noexcept { return pre_activation_; }

    Vector& delta() noexcept { return delta_; }
    const Vector& delta() const noexcept { return delta_; }

    const Activation& activation() const noexcept { return activation_; }

    Vector& weights() noexcept { return weights_; }
    const Vector& weights() const noexcept { return weights_; }
    Vector& biases() noexcept { return biases_; }
    const Vector& biases() const noexcept { return biases_; }

private:
    std::size_t in_size_;
    std::size_t out_size_;
    Activation activation_;

    Vector weights_;         // row-major, shape [out_size, in_size]
    Vector biases_;          // shape [out_size]
    Vector pre_activation_;  // cached z = W*x + b from the last forward pass
    Vector output_;          // cached a = f(z) from the last forward pass
    Vector delta_;           // cached error term used during back-propagation
};

// ---------------------------------------------------------------------------
// The network
// ---------------------------------------------------------------------------

// Describes one layer when constructing a network topology.
struct LayerSpec {
    std::size_t neurons;
    Activation activation;
};

struct TrainingConfig {
    std::size_t epochs = 2000;
    Scalar learning_rate = Scalar{0.05};
    std::size_t batch_size = 16;     // 0 or >= dataset means full-batch
    bool shuffle = true;
    unsigned seed = 42;
    // Optional callback invoked every `report_every` epochs with (epoch, loss).
    std::function<void(std::size_t, Scalar)> on_epoch = nullptr;
    std::size_t report_every = 100;
};

class NeuralNetwork {
public:
    // Build a network from an input size and an ordered list of layers.
    NeuralNetwork(std::size_t input_size, std::vector<LayerSpec> specs, unsigned seed = 42)
        : input_size_(input_size), rng_(seed) {
        if (specs.empty()) {
            throw std::invalid_argument("network must have at least one layer");
        }
        std::size_t prev = input_size;
        layers_.reserve(specs.size());
        for (auto& spec : specs) {
            layers_.emplace_back(prev, spec.neurons, std::move(spec.activation));
            prev = spec.neurons;
        }
        output_size_ = prev;
        for (auto& layer : layers_) {
            layer.initialize(rng_);
        }
    }

    std::size_t input_size() const noexcept { return input_size_; }
    std::size_t output_size() const noexcept { return output_size_; }

    // Run a full forward pass and return the network output.
    const Vector& predict(std::span<const Scalar> input) {
        if (input.size() != input_size_) {
            throw std::invalid_argument("predict: input size mismatch");
        }
        std::span<const Scalar> current = input;
        for (auto& layer : layers_) {
            current = layer.forward(current);
        }
        return layers_.back().output();
    }

    // Mean-squared error over a dataset.
    Scalar loss(const std::vector<Vector>& inputs, const std::vector<Vector>& targets) {
        if (inputs.size() != targets.size()) {
            throw std::invalid_argument("loss: inputs/targets size mismatch");
        }
        Scalar total = 0;
        for (std::size_t s = 0; s < inputs.size(); ++s) {
            const Vector& out = predict(inputs[s]);
            for (std::size_t o = 0; o < out.size(); ++o) {
                const Scalar diff = out[o] - targets[s][o];
                total += diff * diff;
            }
        }
        return total / static_cast<Scalar>(inputs.size());
    }

    // Train with mini-batch stochastic gradient descent.
    void train(const std::vector<Vector>& inputs,
               const std::vector<Vector>& targets,
               const TrainingConfig& cfg) {
        if (inputs.size() != targets.size()) {
            throw std::invalid_argument("train: inputs/targets size mismatch");
        }
        if (inputs.empty()) {
            throw std::invalid_argument("train: empty dataset");
        }

        const std::size_t n = inputs.size();
        std::size_t batch = cfg.batch_size == 0 ? n : std::min(cfg.batch_size, n);

        std::vector<std::size_t> order(n);
        for (std::size_t i = 0; i < n; ++i) {
            order[i] = i;
        }

        std::mt19937 rng(cfg.seed);

        for (std::size_t epoch = 0; epoch < cfg.epochs; ++epoch) {
            if (cfg.shuffle) {
                std::shuffle(order.begin(), order.end(), rng);
            }

            for (std::size_t start = 0; start < n; start += batch) {
                const std::size_t end = std::min(start + batch, n);
                zero_gradients();
                for (std::size_t k = start; k < end; ++k) {
                    const std::size_t idx = order[k];
                    accumulate_gradient(inputs[idx], targets[idx]);
                }
                apply_gradients(cfg.learning_rate, end - start);
            }

            if (cfg.on_epoch &&
                (epoch % cfg.report_every == 0 || epoch + 1 == cfg.epochs)) {
                cfg.on_epoch(epoch, loss(inputs, targets));
            }
        }
    }

private:
    void zero_gradients() {
        if (grad_weights_.empty()) {
            grad_weights_.resize(layers_.size());
            grad_biases_.resize(layers_.size());
            for (std::size_t l = 0; l < layers_.size(); ++l) {
                grad_weights_[l].assign(layers_[l].weights().size(), Scalar{0});
                grad_biases_[l].assign(layers_[l].biases().size(), Scalar{0});
            }
            return;
        }
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            std::fill(grad_weights_[l].begin(), grad_weights_[l].end(), Scalar{0});
            std::fill(grad_biases_[l].begin(), grad_biases_[l].end(), Scalar{0});
        }
    }

    // Forward + backward for a single sample, adding into the gradient buffers.
    void accumulate_gradient(const Vector& input, const Vector& target) {
        predict(input);

        // Output layer delta: dL/dz = (a - t) * f'(z).
        Layer& out_layer = layers_.back();
        const Vector& out = out_layer.output();
        const Vector& out_pre = out_layer.pre_activation();
        Vector& out_delta = out_layer.delta();
        for (std::size_t o = 0; o < out.size(); ++o) {
            const Scalar error = out[o] - target[o];
            out_delta[o] = error * out_layer.activation().df(out_pre[o], out[o]);
        }

        // Propagate deltas backwards through the hidden layers.
        for (std::size_t l = layers_.size(); l-- > 1;) {
            Layer& next = layers_[l];
            Layer& cur = layers_[l - 1];
            const Vector& cur_out = cur.output();
            const Vector& cur_pre = cur.pre_activation();
            Vector& cur_delta = cur.delta();
            const Vector& next_w = next.weights();
            const Vector& next_delta = next.delta();

            for (std::size_t i = 0; i < cur.out_size(); ++i) {
                Scalar sum = 0;
                for (std::size_t o = 0; o < next.out_size(); ++o) {
                    sum += next_w[o * next.in_size() + i] * next_delta[o];
                }
                cur_delta[i] = sum * cur.activation().df(cur_pre[i], cur_out[i]);
            }
        }

        // Accumulate weight/bias gradients from the deltas.
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            Layer& layer = layers_[l];
            const Vector& delta = layer.delta();
            std::span<const Scalar> layer_input =
                (l == 0) ? std::span<const Scalar>(input)
                         : std::span<const Scalar>(layers_[l - 1].output());
            Vector& gw = grad_weights_[l];
            Vector& gb = grad_biases_[l];
            const std::size_t in = layer.in_size();
            for (std::size_t o = 0; o < layer.out_size(); ++o) {
                const std::size_t row = o * in;
                for (std::size_t i = 0; i < in; ++i) {
                    gw[row + i] += delta[o] * layer_input[i];
                }
                gb[o] += delta[o];
            }
        }
    }

    void apply_gradients(Scalar learning_rate, std::size_t batch_count) {
        const Scalar scale = learning_rate / static_cast<Scalar>(batch_count);
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            Layer& layer = layers_[l];
            Vector& w = layer.weights();
            Vector& b = layer.biases();
            const Vector& gw = grad_weights_[l];
            const Vector& gb = grad_biases_[l];
            for (std::size_t i = 0; i < w.size(); ++i) {
                w[i] -= scale * gw[i];
            }
            for (std::size_t i = 0; i < b.size(); ++i) {
                b[i] -= scale * gb[i];
            }
        }
    }

    std::size_t input_size_;
    std::size_t output_size_ = 0;
    std::mt19937 rng_;
    std::vector<Layer> layers_;

    std::vector<Vector> grad_weights_;
    std::vector<Vector> grad_biases_;
};

}  // namespace nn

#endif  // NN_NEURAL_NETWORK_HPP
