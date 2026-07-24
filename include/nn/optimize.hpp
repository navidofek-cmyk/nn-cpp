#ifndef NN_OPTIMIZE_HPP
#define NN_OPTIMIZE_HPP

// A small, dependency-free numerical optimizer for minimizing scalar
// functions of several real variables, written in modern C++20.
//
// The same idea that trains the neural network in this project -- follow the
// gradient downhill -- is used here to minimize arbitrary test functions.
// Two ingredients make it robust:
//
//   * a nonlinear conjugate-gradient direction (Polak-Ribiere+) with an
//     Armijo backtracking line search, which copes with ill-conditioned
//     valleys such as the Rosenbrock "banana"; and
//   * random-restart multi-start, which turns the local method into a global
//     one for functions riddled with local minima (Rastrigin, Ackley, ...).
//
// Gradients are obtained by central finite differences, so any callable that
// maps a std::vector<double> to a double can be optimized -- no hand-written
// derivatives required.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <random>
#include <vector>

namespace nn::opt {

using Scalar = double;
using Vec = std::vector<Scalar>;

// Objective: maps a point to the scalar value being minimized.
using ObjFn = std::function<Scalar(const Vec&)>;

// --- small vector helpers -------------------------------------------------

inline Scalar dot(const Vec& a, const Vec& b) {
    Scalar s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

inline Scalar norm(const Vec& a) { return std::sqrt(dot(a, a)); }

// Central-difference gradient: g_i = (f(x + h e_i) - f(x - h e_i)) / 2h.
inline Vec gradient(const ObjFn& f, const Vec& x, Scalar h = 1e-6) {
    Vec g(x.size());
    Vec probe = x;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const Scalar xi = x[i];
        probe[i] = xi + h;
        const Scalar fp = f(probe);
        probe[i] = xi - h;
        const Scalar fm = f(probe);
        probe[i] = xi;  // restore
        g[i] = (fp - fm) / (2 * h);
    }
    return g;
}

struct Options {
    std::size_t max_iters = 2000;  // hard cap on iterations
    Scalar grad_tol = 1e-8;        // stop when ||grad|| < grad_tol
    Scalar h = 1e-6;               // finite-difference step
    Scalar ls_init = 1.0;          // initial line-search step length
    Scalar ls_shrink = 0.5;        // step shrink factor per backtrack
    Scalar ls_c = 1e-4;            // Armijo sufficient-decrease constant
    std::size_t ls_max = 60;       // max backtracking steps
};

struct Result {
    Vec x;                // best point found
    Scalar fx;            // objective value there
    std::size_t iters;    // iterations performed
    bool converged;       // true if ||grad|| fell below grad_tol
};

// Armijo backtracking line search along a descent direction d.
// Returns a step length a such that f(x + a d) <= f(x) + c*a*(grad . d).
inline Scalar line_search(const ObjFn& f, const Vec& x, Scalar fx,
                          const Vec& g, const Vec& d, const Options& o) {
    const Scalar gd = dot(g, d);  // directional derivative (< 0 for a descent dir)
    Scalar a = o.ls_init;
    Vec trial(x.size());
    for (std::size_t k = 0; k < o.ls_max; ++k) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            trial[i] = x[i] + a * d[i];
        }
        if (f(trial) <= fx + o.ls_c * a * gd) {
            return a;
        }
        a *= o.ls_shrink;
    }
    return a;  // give up shrinking; take the smallest step tried
}

// Minimize f starting from x0 using Polak-Ribiere+ conjugate gradients.
inline Result minimize(const ObjFn& f, Vec x, const Options& o = {}) {
    Vec g = gradient(f, x, o.h);
    Vec d(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        d[i] = -g[i];  // first direction: steepest descent
    }
    Scalar fx = f(x);

    std::size_t it = 0;
    for (; it < o.max_iters; ++it) {
        if (norm(g) < o.grad_tol) {
            return {x, fx, it, true};
        }
        // Make sure d is a descent direction; if not, reset to steepest descent.
        if (dot(g, d) >= 0) {
            for (std::size_t i = 0; i < x.size(); ++i) {
                d[i] = -g[i];
            }
        }
        const Scalar a = line_search(f, x, fx, g, d, o);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += a * d[i];
        }
        const Vec g_new = gradient(f, x, o.h);

        // Polak-Ribiere+ update: beta = max(0, g_new . (g_new - g) / (g . g)).
        const Scalar denom = dot(g, g);
        Scalar beta = 0;
        if (denom > 0) {
            beta = std::max(Scalar{0}, (dot(g_new, g_new) - dot(g_new, g)) / denom);
        }
        for (std::size_t i = 0; i < x.size(); ++i) {
            d[i] = -g_new[i] + beta * d[i];
        }
        g = g_new;
        fx = f(x);
    }
    return {x, fx, it, norm(g) < o.grad_tol};
}

// Multi-start: run `minimize` from `restarts` random points in [lo, hi]^dim
// and keep the best result. This is what lets the local method escape the
// many local minima of functions like Rastrigin and Ackley.
template <class RNG>
Result minimize_multistart(const ObjFn& f, std::size_t dim, Scalar lo, Scalar hi,
                           std::size_t restarts, RNG& rng, const Options& o = {}) {
    std::uniform_real_distribution<Scalar> dist(lo, hi);
    Result best;
    best.fx = std::numeric_limits<Scalar>::infinity();
    best.iters = 0;
    best.converged = false;
    for (std::size_t r = 0; r < restarts; ++r) {
        Vec x0(dim);
        for (auto& v : x0) {
            v = dist(rng);
        }
        Result res = minimize(f, x0, o);
        if (res.fx < best.fx) {
            best = res;
        }
    }
    return best;
}

}  // namespace nn::opt

#endif  // NN_OPTIMIZE_HPP
