// Demo: aproximace několika matematických funkcí malým MLP.
//
// Pro každou cílovou funkci postavíme novou síť, natrénujeme ji na vzorcích
// z definičního oboru funkce a pak vypíšeme tabulku porovnávající predikci
// sítě se skutečnou hodnotou na několika testovacích bodech.
//
// Pozn.: u každého řádku je uveden typ proměnné a jeho význam (učební verze).

#include <cmath>       // std::sin, std::cos, std::exp, std::abs
#include <cstdio>      // C vstup/výstup (zde ponecháno pro úplnost)
#include <functional>  // std::function – obal na uloženou funkci/lambdu
#include <iomanip>     // std::setw, std::setprecision, std::fixed – formátování výpisu
#include <iostream>    // std::cout – standardní výstup
#include <numbers>     // std::numbers::pi – konstanta π (C++20)
#include <string>      // std::string – textový řetězec (název úlohy)
#include <vector>      // std::vector – dynamické pole (dataset)

#include "nn/neural_network.hpp"  // naše knihovna: NeuralNetwork, activations, TrainingConfig

namespace {  // anonymní jmenný prostor – vše níže je viditelné jen v tomto souboru

using nn::Scalar;  // Scalar = double (reálné číslo) – zkrácené jméno z knihovny
using nn::Vector;  // Vector = std::vector<double> – jednorozměrné pole reálných čísel

// ---------------------------------------------------------------------------
//  Jednorozměrná úloha: vstup x, výstup f(x), na oboru [lo, hi]
// ---------------------------------------------------------------------------
struct Task1D {                          // popis jedné 1D aproximační úlohy
    std::string name;                    // name:std::string – lidský popis funkce ("sin(x)")
    std::function<Scalar(Scalar)> fn;    // fn: double -> double – samotná cílová funkce
    Scalar lo;                           // lo:double – dolní mez definičního oboru
    Scalar hi;                           // hi:double – horní mez definičního oboru
};

// Rovnoměrně rozmístěné trénovací vzorky napříč [lo, hi].
void make_dataset_1d(const Task1D& task,          // task:const Task1D& – úloha (jen ke čtení)
                     std::size_t count,           // count:size_t – kolik vzorků vytvořit
                     std::vector<Vector>& inputs,  // inputs:výstupní parametr – sem uložíme vstupy
                     std::vector<Vector>& targets) {  // targets:výstupní parametr – sem uložíme cíle
    inputs.clear();                     // vyprázdni případný předchozí obsah vstupů
    targets.clear();                    // vyprázdni cíle
    inputs.reserve(count);              // předalokuj kapacitu (optimalizace, žádná realokace v cyklu)
    targets.reserve(count);             // totéž pro cíle
    for (std::size_t i = 0; i < count; ++i) {  // i:size_t – index vzorku
        const Scalar t = static_cast<Scalar>(i) / static_cast<Scalar>(count - 1);  // t:double – parametr 0..1
        const Scalar x = task.lo + t * (task.hi - task.lo);  // x:double – bod v [lo, hi] (lineární interpolace)
        inputs.push_back({x});          // vstup je vektor délky 1: {x}
        targets.push_back({task.fn(x)});  // cíl je vektor délky 1: {f(x)}
    }
}

// ---------------------------------------------------------------------------
//  Rozdělení na trénovací a validační data (train / validation split)
// ---------------------------------------------------------------------------
//  Validace = data, která síť při učení NEVIDÍ. Jen na nich se pozná, jestli se
//  síť naučila obecný tvar funkce (generalizace), nebo si jen zapamatovala
//  trénovací body (přeučení, „overfitting").
struct Split {                              // výsledek rozdělení datasetu
    std::vector<Vector> train_in, train_tg;  // trénovací část (síť se z ní učí)
    std::vector<Vector> val_in, val_tg;      // validační část (síť ji nikdy nevidí)
};

// Každý `stride`-tý vzorek dá stranou jako validační, zbytek je trénovací.
Split split_holdout(const std::vector<Vector>& in,   // in:vstupy celého datasetu
                    const std::vector<Vector>& tg,   // tg:cíle celého datasetu
                    std::size_t stride) {            // stride:size_t – např. 5 = 20 % do validace
    Split s;                                          // s:Split – výsledek
    for (std::size_t i = 0; i < in.size(); ++i) {     // i:size_t – index vzorku
        if (i % stride == 0) {                        // každý stride-tý…
            s.val_in.push_back(in[i]);                // …jde do validace
            s.val_tg.push_back(tg[i]);
        } else {                                      // ostatní…
            s.train_in.push_back(in[i]);              // …jdou do tréninku
            s.train_tg.push_back(tg[i]);
        }
    }
    return s;                                         // vrať rozdělený dataset
}

// Střední a maximální absolutní chyba sítě na dané množině (in, tg).
struct ErrStats { Scalar mae; Scalar max_err; };     // dvojice: průměrná a největší chyba
ErrStats eval_set(nn::NeuralNetwork& net,            // net:síť
                  const std::vector<Vector>& in,     // in:vstupy množiny
                  const std::vector<Vector>& tg) {   // tg:cíle množiny
    Scalar mae = 0, mx = 0;                           // mae, mx:double – akumulátory
    for (std::size_t s = 0; s < in.size(); ++s) {     // s:size_t – index vzorku
        const Scalar e = std::abs(net.predict(in[s])[0] - tg[s][0]);  // e:double – absolutní chyba
        mae += e;                                     // přičti do sumy
        mx = std::max(mx, e);                         // aktualizuj maximum
    }
    return { mae / static_cast<Scalar>(in.size()), mx };  // {průměr, maximum}
}

// Spočítá střední a maximální absolutní chybu na husté mřížce + malou tabulku.
void evaluate_1d(nn::NeuralNetwork& net, const Task1D& task) {  // net:síť (mění cache při predikci); task:úloha
    constexpr std::size_t grid = 200;   // grid:size_t – počet bodů husté mřížky pro měření chyby (konstanta)
    Scalar mae = 0;                     // mae:double – akumulátor střední absolutní chyby (mean abs error)
    Scalar max_err = 0;                 // max_err:double – největší nalezená absolutní chyba
    for (std::size_t i = 0; i < grid; ++i) {  // i:size_t – index bodu mřížky
        const Scalar t = static_cast<Scalar>(i) / static_cast<Scalar>(grid - 1);  // t:double – parametr 0..1
        const Scalar x = task.lo + t * (task.hi - task.lo);  // x:double – testovací bod
        const Scalar pred = net.predict(std::vector<Scalar>{x})[0];  // pred:double – predikce sítě (1. složka výstupu)
        const Scalar err = std::abs(pred - task.fn(x));  // err:double – absolutní odchylka od skutečné hodnoty
        mae += err;                     // přičti do sumy chyb
        max_err = std::max(max_err, err);  // aktualizuj maximum
    }
    mae /= static_cast<Scalar>(grid);   // vyděl počtem bodů -> průměr

    std::cout << std::fixed << std::setprecision(5);  // formát: pevná desetinná čárka, 5 míst
    std::cout << "  mean abs error = " << mae         // vypiš střední absolutní chybu
              << ",  max abs error = " << max_err << "\n";  // a maximální chybu
    std::cout << "      x        f(x)      net(x)      |err|\n";  // hlavička tabulky
    for (int i = 0; i <= 8; ++i) {      // i:int – 9 vzorových řádků tabulky (0..8)
        const Scalar t = static_cast<Scalar>(i) / 8.0;  // t:double – parametr 0..1
        const Scalar x = task.lo + t * (task.hi - task.lo);  // x:double – bod tabulky
        const Scalar truth = task.fn(x);  // truth:double – skutečná hodnota f(x)
        const Scalar pred = net.predict(std::vector<Scalar>{x})[0];  // pred:double – predikce sítě
        std::cout << "  " << std::setw(8) << x        // sloupec x (šířka 8)
                  << "  " << std::setw(9) << truth    // sloupec f(x)
                  << "  " << std::setw(9) << pred      // sloupec net(x)
                  << "  " << std::setw(9) << std::abs(pred - truth) << "\n";  // sloupec |err|
    }
    std::cout << "\n";                  // prázdný řádek za tabulkou
}

// Postaví, natrénuje a vyhodnotí síť pro jednu 1D úlohu.
void run_task_1d(const Task1D& task) {  // task:const Task1D& – zadání úlohy
    std::cout << "=== Approximating f(x) = " << task.name  // vytiskni hlavičku s názvem funkce
              << "  on [" << task.lo << ", " << task.hi << "] ===\n";  // a s definičním oborem

    std::vector<Vector> inputs, targets;  // inputs, targets:vektory vektorů – celý dataset
    make_dataset_1d(task, 150, inputs, targets);  // vygeneruj 150 vzorků
    const Split data = split_holdout(inputs, targets, 5);  // 20 % (30 bodů) do validace, 80 % (120) do tréninku

    // Dvě skryté vrstvy tanh dají dost kapacity na hladké 1D funkce;
    // lineární výstup (identity) umí reprezentovat libovolný rozsah hodnot.
    nn::NeuralNetwork net(              // net:NeuralNetwork – nová síť s topologií 1->32->32->1
        /*input_size=*/1,              // rozměr vstupu = 1 (jedna proměnná x)
        {                               // seznam vrstev (LayerSpec):
            {32, nn::activations::tanh()},      // skrytá vrstva: 32 neuronů, aktivace tanh
            {32, nn::activations::tanh()},      // skrytá vrstva: 32 neuronů, aktivace tanh
            {1, nn::activations::identity()},   // výstupní vrstva: 1 neuron, lineární
        },
        /*seed=*/1234);                // semínko RNG pro reprodukovatelnou inicializaci vah

    nn::TrainingConfig cfg;            // cfg:TrainingConfig – nastavení tréninku
    cfg.epochs = 8000;                 // epochs:size_t – počet průchodů celým datasetem
    cfg.learning_rate = 0.03;          // learning_rate:double – velikost kroku gradientu
    cfg.batch_size = 16;               // batch_size:size_t – velikost mini-dávky
    cfg.report_every = 1000;           // report_every:size_t – hlásit ztrátu každých 1000 epoch
    cfg.on_epoch = [](std::size_t epoch, Scalar loss) {  // callback: epoch:size_t, loss:double
        std::cout << "    epoch " << std::setw(5) << epoch  // vytiskni číslo epochy
                  << "  loss = " << std::scientific << std::setprecision(3)  // vědecký formát, 3 místa
                  << loss << std::defaultfloat << "\n";  // vytiskni ztrátu a vrať formát zpět
    };

    net.train(data.train_in, data.train_tg, cfg);   // spusť trénink JEN na trénovací části

    // Porovnej chybu na trénovacích datech a na neviděných validačních datech.
    const ErrStats tr = eval_set(net, data.train_in, data.train_tg);  // tr:ErrStats – chyba na tréninku
    const ErrStats va = eval_set(net, data.val_in, data.val_tg);      // va:ErrStats – chyba na validaci (neviděná data)
    std::cout << std::fixed << std::setprecision(5);
    std::cout << "  train:      mae = " << tr.mae << ",  max = " << tr.max_err
              << "   (" << data.train_in.size() << " bodu, videnych)\n";
    std::cout << "  validation: mae = " << va.mae << ",  max = " << va.max_err
              << "   (" << data.val_in.size() << " bodu, NEvidenych)\n";

    evaluate_1d(net, task);            // navíc: chyba proti skutečné křivce na husté mřížce + tabulka
}

// ---------------------------------------------------------------------------
//  Dvourozměrná úloha: vstup (x, y), výstup f(x, y), na oboru [lo, hi]^2
// ---------------------------------------------------------------------------
struct Task2D {                              // popis jedné 2D úlohy
    std::string name;                        // name:std::string – popis funkce ("sin(x)*cos(y)")
    std::function<Scalar(Scalar, Scalar)> fn;  // fn: (double,double) -> double – cílová funkce dvou proměnných
    Scalar lo;                               // lo:double – dolní mez (pro obě osy)
    Scalar hi;                               // hi:double – horní mez (pro obě osy)
};

// Postaví, natrénuje a vyhodnotí síť pro 2D úlohu.
void run_task_2d(const Task2D& task) {  // task:const Task2D& – zadání úlohy
    std::cout << "=== Approximating f(x, y) = " << task.name  // hlavička s názvem funkce
              << "  on [" << task.lo << ", " << task.hi << "]^2 ===\n";  // a oborem [lo,hi]^2

    constexpr std::size_t side = 24;    // side:size_t – počet bodů na jednu osu (mřížka side*side)
    std::vector<Vector> inputs, targets;  // celý dataset (vstupy dvouprvkové, cíle jednoprvkové)
    inputs.reserve(side * side);        // předalokuj kapacitu na side*side vzorků
    targets.reserve(side * side);       // totéž pro cíle
    for (std::size_t i = 0; i < side; ++i) {      // i:size_t – index podél osy x
        for (std::size_t j = 0; j < side; ++j) {  // j:size_t – index podél osy y
            const Scalar tx = static_cast<Scalar>(i) / static_cast<Scalar>(side - 1);  // tx:double – 0..1 podél x
            const Scalar ty = static_cast<Scalar>(j) / static_cast<Scalar>(side - 1);  // ty:double – 0..1 podél y
            const Scalar x = task.lo + tx * (task.hi - task.lo);  // x:double – souřadnice x v oboru
            const Scalar y = task.lo + ty * (task.hi - task.lo);  // y:double – souřadnice y v oboru
            inputs.push_back({x, y});   // vstup je dvouprvkový vektor {x, y}
            targets.push_back({task.fn(x, y)});  // cíl je {f(x, y)}
        }
    }
    const Split data = split_holdout(inputs, targets, 5);  // 20 % mřížky do validace (neviděné body)

    nn::NeuralNetwork net(             // net:NeuralNetwork – topologie 2->48->48->1
        /*input_size=*/2,             // rozměr vstupu = 2 (proměnné x a y)
        {
            {48, nn::activations::tanh()},      // skrytá vrstva: 48 neuronů, tanh
            {48, nn::activations::tanh()},      // skrytá vrstva: 48 neuronů, tanh
            {1, nn::activations::identity()},   // výstupní vrstva: 1 neuron, lineární
        },
        /*seed=*/2025);               // semínko RNG

    nn::TrainingConfig cfg;            // cfg:TrainingConfig – nastavení tréninku
    cfg.epochs = 3000;                 // epochs:size_t – počet epoch
    cfg.learning_rate = 0.02;          // learning_rate:double – krok gradientu
    cfg.batch_size = 32;               // batch_size:size_t – velikost dávky
    cfg.report_every = 500;            // report_every:size_t – hlásit každých 500 epoch
    cfg.on_epoch = [](std::size_t epoch, Scalar loss) {  // callback: epoch:size_t, loss:double
        std::cout << "    epoch " << std::setw(5) << epoch  // číslo epochy
                  << "  loss = " << std::scientific << std::setprecision(3)  // vědecký formát
                  << loss << std::defaultfloat << "\n";  // ztráta + reset formátu
    };

    net.train(data.train_in, data.train_tg, cfg);   // spusť trénink JEN na trénovací části

    // Chyba na trénovacích datech vs. na neviděných validačních datech.
    const ErrStats tr = eval_set(net, data.train_in, data.train_tg);  // tr:ErrStats – trénink (viděné body)
    const ErrStats va = eval_set(net, data.val_in, data.val_tg);      // va:ErrStats – validace (neviděné body)
    std::cout << std::fixed << std::setprecision(5);  // formát výpisu
    std::cout << "  train:      mae = " << tr.mae << ",  max = " << tr.max_err
              << "   (" << data.train_in.size() << " bodu, videnych)\n";
    std::cout << "  validation: mae = " << va.mae << ",  max = " << va.max_err
              << "   (" << data.val_in.size() << " bodu, NEvidenych)\n";
    std::cout << "        x         y      f(x,y)     net(x,y)\n";  // hlavička tabulky
    for (int k = 0; k <= 5; ++k) {     // k:int – 6 vzorových řádků (0..5) po diagonále
        const Scalar t = static_cast<Scalar>(k) / 5.0;  // t:double – parametr 0..1
        const Scalar x = task.lo + t * (task.hi - task.lo);        // x:double – roste od lo k hi
        const Scalar y = task.lo + (1 - t) * (task.hi - task.lo);  // y:double – klesá od hi k lo (protilehlá diagonála)
        const Scalar truth = task.fn(x, y);  // truth:double – skutečná hodnota
        const Scalar pred = net.predict(std::vector<Scalar>{x, y})[0];  // pred:double – predikce
        std::cout << "  " << std::setw(8) << x        // sloupec x
                  << "  " << std::setw(8) << y        // sloupec y
                  << "  " << std::setw(9) << truth    // sloupec f(x,y)
                  << "  " << std::setw(9) << pred << "\n";  // sloupec net(x,y)
    }
    std::cout << "\n";                  // prázdný řádek za tabulkou
}

}  // namespace

int main() {                            // vstupní bod programu
    using std::numbers::pi;             // pi:double – konstanta π (zkrácený přístup)

    // Seznam 1D úloh: název, funkce (lambda), dolní a horní mez oboru.
    const std::vector<Task1D> tasks_1d = {  // tasks_1d:vektor úloh – konstantní tabulka zadání
        {"sin(x)", [](Scalar x) { return std::sin(x); }, -pi, pi},  // sinus na [-π, π]
        {"x^2", [](Scalar x) { return x * x; }, -1.0, 1.0},        // parabola na [-1, 1]
        {"exp(-x^2)  (gaussian bump)",                             // gaussovská "hrbolek" funkce
         [](Scalar x) { return std::exp(-x * x); }, -3.0, 3.0},    // na [-3, 3]
        {"0.5*sin(3x) + 0.5",                                      // vyšší frekvence, posunutá do (0,1)
         [](Scalar x) { return 0.5 * std::sin(3.0 * x) + 0.5; }, -pi, pi},  // na [-π, π]
    };

    for (const auto& task : tasks_1d) {  // task:const Task1D& – projdi všechny 1D úlohy
        run_task_1d(task);              // natrénuj a vyhodnoť síť pro danou úlohu
    }

    // Jedna 2D úloha: součin sinu a kosinu.
    const Task2D task_2d{               // task_2d:Task2D – zadání 2D úlohy
        "sin(x) * cos(y)",             // název funkce
        [](Scalar x, Scalar y) { return std::sin(x) * std::cos(y); },  // fn: (x,y) -> sin(x)*cos(y)
        -pi, pi};                      // obor [-π, π]^2
    run_task_2d(task_2d);              // natrénuj a vyhodnoť 2D síť

    std::cout << "Done. Each network was trained from scratch on samples of "  // závěrečná hláška
                 "its target function.\n";
    return 0;                          // návratový kód 0 = úspěch
}
