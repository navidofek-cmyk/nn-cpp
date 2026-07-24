// Demo: minimalizace klasických „ošklivých" testovacích funkcí.
//
// Stejný princip, jakým se učí neuronová síť (jdi po gradientu dolů), se tu
// používá k hledání minima funkcí. Ukazujeme dvě věci:
//
//   * na hladkém, ale protáhlém údolí (Rosenbrockova „banánová" funkce) najde
//     lokální metoda (konjugované gradienty) globální minimum sama;
//   * na funkcích s HROMADOU lokálních minim (Rastrigin, Ackley) jeden běh z
//     jednoho bodu uvázne v nejbližší jámě — teprve multi-start (mnoho běhů z
//     náhodných počátků) najde to globální.

#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "nn/optimize.hpp"

namespace {

using nn::opt::Scalar;
using nn::opt::Vec;

// Vypíše bod jako (x, y, ...).
std::string fmt_point(const Vec& x) {
    std::string s = "(";
    for (std::size_t i = 0; i < x.size(); ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.4f", x[i]);
        s += buf;
        if (i + 1 < x.size()) s += ", ";
    }
    return s + ")";
}

// Euklidovská vzdálenost dvou bodů.
Scalar dist_to(const Vec& a, const Vec& b) {
    Scalar s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) s += (a[i] - b[i]) * (a[i] - b[i]);
    return std::sqrt(s);
}

// ---------------------------------------------------------------------------
//  Testovací funkce
// ---------------------------------------------------------------------------

// Sphere: nejjednodušší, jedno minimum v počátku, f=0.
Scalar sphere(const Vec& x) {
    Scalar s = 0;
    for (Scalar v : x) s += v * v;
    return s;
}

// Rosenbrock („banán"): úzké zakřivené údolí; globální minimum (1,1), f=0.
// f(x,y) = (1 - x)^2 + 100 (y - x^2)^2
Scalar rosenbrock(const Vec& x) {
    const Scalar a = 1 - x[0];
    const Scalar b = x[1] - x[0] * x[0];
    return a * a + 100 * b * b;
}

// Rastrigin: pravidelná mřížka lokálních minim; globální minimum v počátku, f=0.
Scalar rastrigin(const Vec& x) {
    using std::numbers::pi;
    Scalar s = 10.0 * static_cast<Scalar>(x.size());
    for (Scalar v : x) s += v * v - 10.0 * std::cos(2.0 * pi * v);
    return s;
}

// Ackley: skoro rovná plocha s hlubokou jámou v počátku a spoustou vln; f=0 v (0,0).
Scalar ackley(const Vec& x) {
    using std::numbers::pi;
    using std::numbers::e;
    const Scalar n = static_cast<Scalar>(x.size());
    Scalar sq = 0, cs = 0;
    for (Scalar v : x) {
        sq += v * v;
        cs += std::cos(2.0 * pi * v);
    }
    return -20.0 * std::exp(-0.2 * std::sqrt(sq / n)) - std::exp(cs / n) + 20.0 + e;
}

// Himmelblau: ČTYŘI rovnocenná globální minima (f=0), např. (3, 2).
// f(x,y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2
Scalar himmelblau(const Vec& x) {
    const Scalar a = x[0] * x[0] + x[1] - 11;
    const Scalar b = x[0] + x[1] * x[1] - 7;
    return a * a + b * b;
}

// ---------------------------------------------------------------------------
//  Pomocné výpisy
// ---------------------------------------------------------------------------

// Jeden běh z daného počátku (lokální minimalizace).
void run_single(const nn::opt::ObjFn& f, const Vec& start, const Vec& global_min) {
    const nn::opt::Result r = nn::opt::minimize(f, start);
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "  jeden beh z " << fmt_point(start) << ":\n"
              << "      nalezeno x = " << fmt_point(r.x)
              << ",  f = " << r.fx
              << "   (vzdalenost od globalu = " << dist_to(r.x, global_min) << ")\n";
}

// Multi-start: mnoho běhů z náhodných počátků v [lo,hi]^dim, ponech nejlepší.
void run_multistart(const nn::opt::ObjFn& f, std::size_t dim, Scalar lo, Scalar hi,
                    std::size_t restarts, unsigned seed, const Vec& global_min) {
    std::mt19937 rng(seed);
    const nn::opt::Result r =
        nn::opt::minimize_multistart(f, dim, lo, hi, restarts, rng);
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "  multi-start (" << restarts << " behu z nahodnych bodu):\n"
              << "      nejlepsi x = " << fmt_point(r.x)
              << ",  f = " << r.fx
              << "   (vzdalenost od globalu = " << dist_to(r.x, global_min) << ")\n";
}

}  // namespace

int main() {
    std::cout << "=== Minimalizace funkci gradientni metodou ===\n\n";

    // 1) Sphere — triviální, jedno minimum.
    std::cout << "--- Sphere:  f(x) = sum x_i^2,  globalni minimum (0,0), f=0 ---\n";
    run_single(sphere, {4.0, -3.0}, {0.0, 0.0});
    std::cout << "\n";

    // 2) Rosenbrock — banánové údolí; lokální metoda ho zvládne sama.
    std::cout << "--- Rosenbrock (\"banan\"):  uzke zakrivene udoli, globalni minimum (1,1), f=0 ---\n";
    run_single(rosenbrock, {-1.2, 1.0}, {1.0, 1.0});
    run_single(rosenbrock, {3.0, 3.0}, {1.0, 1.0});
    std::cout << "\n";

    // 3) Rastrigin — spousta lokálních minim; jeden běh uvázne, multi-start ne.
    std::cout << "--- Rastrigin:  mrizka lokalnich minim, globalni minimum (0,0), f=0 ---\n";
    run_single(rastrigin, {-4.5, -3.75}, {0.0, 0.0});               // uvázne v lokálním minimu
    run_multistart(rastrigin, 2, -5.12, 5.12, 200, 1, {0.0, 0.0});  // najde globál
    std::cout << "\n";

    // 4) Ackley — skoro rovná plocha s vlnami; opět multi-start.
    std::cout << "--- Ackley:  mnoho vln, hluboka jama v (0,0), f=0 ---\n";
    run_single(ackley, {-4.5, -2.25}, {0.0, 0.0});                   // uvázne v lokálním minimu
    run_multistart(ackley, 2, -5.0, 5.0, 200, 7, {0.0, 0.0});        // najde globál
    std::cout << "\n";

    // 5) Himmelblau — čtyři rovnocenná minima; lokální metoda najde nejbližší.
    std::cout << "--- Himmelblau:  ctyri globalni minima (f=0), napr. (3, 2) ---\n";
    run_single(himmelblau, {1.0, 1.0}, {3.0, 2.0});
    run_single(himmelblau, {-3.0, -3.0}, {-3.779310, -3.283186});
    std::cout << "\n";

    std::cout << "Hotovo. Banane (Rosenbrock) staci jeden beh; funkcim s mnoha\n"
                 "lokalnimi minimy pomuze multi-start z nahodnych pocatku.\n";
    return 0;
}
