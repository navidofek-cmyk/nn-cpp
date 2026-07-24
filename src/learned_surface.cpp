// Demo: síť + optimalizátor dohromady.
//
// Nejdřív neuronová síť naučí kopcovitou 2D krajinu se dvěma údolími (jedno
// mělké, jedno hluboké). Pak optimalizátor z nn/optimize.hpp hledá minimum
// NAUČENÉ krajiny (tj. výstupu sítě) — sestupuje po gradientu dolů.
//
// Pointa: z jednoho počátku sklouzne do nejbližšího údolí (třeba toho mělkého);
// teprve multi-start z mnoha náhodných počátků najde to hluboké — a přitom
// prohledává krajinu, kterou se síť NAUČILA, ne tu skutečnou.

#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "nn/neural_network.hpp"
#include "nn/optimize.hpp"

namespace {

using Scalar = double;
using Vec = std::vector<Scalar>;

// Skutečná krajina: dvě gaussovská údolí. Hluboké je v (0.6, 0.6) s hodnotou
// ~-1, mělké v (-0.7, -0.5) s hodnotou ~-0.6. Globální minimum je to hluboké.
Scalar true_surface(Scalar x, Scalar y) {
    const Scalar deep =
        -1.0 * std::exp(-((x - 0.6) * (x - 0.6) + (y - 0.6) * (y - 0.6)) / 0.3);
    const Scalar shallow =
        -0.6 * std::exp(-((x + 0.7) * (x + 0.7) + (y + 0.5) * (y + 0.5)) / 0.3);
    return deep + shallow;
}

std::string fmt(const Vec& p) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "(%.4f, %.4f)", p[0], p[1]);
    return buf;
}

}  // namespace

int main() {
    using nn::opt::Result;

    std::cout << "=== Sit se nauci krajinu, optimalizator v ni najde nejhlubsi udoli ===\n\n";

    // --- 1) Natrénuj síť na skutečné krajině (grid vzorků na [-2, 2]^2) -----
    constexpr std::size_t side = 25;
    std::vector<nn::Vector> inputs, targets;
    for (std::size_t i = 0; i < side; ++i) {
        for (std::size_t j = 0; j < side; ++j) {
            const Scalar x = -2.0 + 4.0 * static_cast<Scalar>(i) / (side - 1);
            const Scalar y = -2.0 + 4.0 * static_cast<Scalar>(j) / (side - 1);
            inputs.push_back({x, y});
            targets.push_back({true_surface(x, y)});
        }
    }

    nn::NeuralNetwork net(2,
                          {
                              {48, nn::activations::tanh()},
                              {48, nn::activations::tanh()},
                              {1, nn::activations::identity()},
                          },
                          /*seed=*/2024);
    nn::TrainingConfig cfg;
    cfg.epochs = 4000;
    cfg.learning_rate = 0.02;
    cfg.batch_size = 32;
    net.train(inputs, targets, cfg);
    std::cout << "Sit natrenovana (final loss = " << std::scientific
              << std::setprecision(3) << net.loss(inputs, targets)
              << std::defaultfloat << ").\n\n";

    // --- 2) Naučená krajina jako cílová funkce pro optimalizátor -----------
    // Měkká pokuta drží hledání uvnitř natrénovaného oboru [-2, 2]^2 (mimo něj
    // síť extrapoluje a údaj nedává smysl).
    nn::opt::ObjFn learned = [&net](const nn::opt::Vec& p) {
        Scalar penalty = 0;
        for (Scalar v : p) {
            const Scalar over = std::max(std::abs(v) - 2.0, 0.0);
            penalty += over * over;
        }
        return net.predict(p)[0] + 50.0 * penalty;
    };

    // --- 3a) Jeden běh z blízkosti mělkého údolí → uvázne v něm ------------
    const Result one = nn::opt::minimize(learned, {-1.2, -1.2});
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Jeden beh z (-1.2000, -1.2000):\n"
              << "   naucene minimum " << fmt(one.x)
              << ",  net = " << one.fx
              << ",  skutecna vyska = " << true_surface(one.x[0], one.x[1]) << "\n"
              << "   (sklouzl do MELKEHO udoli)\n\n";

    // --- 3b) Multi-start → najde hluboké údolí ----------------------------
    std::mt19937 rng(11);
    const Result best =
        nn::opt::minimize_multistart(learned, 2, -2.0, 2.0, 120, rng);
    std::cout << "Multi-start (120 behu z nahodnych bodu):\n"
              << "   naucene minimum " << fmt(best.x)
              << ",  net = " << best.fx
              << ",  skutecna vyska = " << true_surface(best.x[0], best.x[1]) << "\n\n";

    // --- 4) Porovnání se skutečným hlubokým minimem -----------------------
    const Vec true_min = {0.6, 0.6};
    const Scalar dx = best.x[0] - true_min[0];
    const Scalar dy = best.x[1] - true_min[1];
    std::cout << "Skutecne hluboke minimum je " << fmt(true_min)
              << ",  vyska = " << true_surface(true_min[0], true_min[1]) << ".\n"
              << "Sit se naucila krajinu tak dobre, ze jeji minimum je vzdalene jen "
              << std::sqrt(dx * dx + dy * dy) << " od skutecneho.\n";
    return 0;
}
