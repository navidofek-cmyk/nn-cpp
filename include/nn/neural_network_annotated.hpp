#ifndef NN_NEURAL_NETWORK_ANNOTATED_HPP   // ochrana proti dvojímu vložení hlavičky (include guard)
#define NN_NEURAL_NETWORK_ANNOTATED_HPP   // definice makra – při druhém #include se obsah přeskočí

// =============================================================================
//  UČEBNÍ (KOMENTOVANÁ) VERZE knihovny neuronové sítě.
//
//  Chování je totožné s include/nn/neural_network.hpp – tato kopie navíc
//  vysvětluje u KAŽDÉHO řádku typ proměnné a jeho význam. Slouží ke studiu.
// =============================================================================

#include <algorithm>    // std::shuffle, std::fill, std::min, std::max
#include <cmath>        // std::exp, std::tanh, std::sqrt, std::abs
#include <concepts>     // koncepty C++20 (zde využito nepřímo přes šablony)
#include <cstddef>      // std::size_t – bezznaménkový typ pro velikosti a indexy
#include <functional>   // std::function – obal na libovolnou funkci/lambdu
#include <random>       // std::mt19937 (generátor), std::uniform_real_distribution
#include <span>         // std::span – "pohled" na souvislou paměť bez kopírování
#include <stdexcept>    // std::invalid_argument – výjimka pro neplatné argumenty
#include <string>       // std::string – textový řetězec (názvy aktivací)
#include <vector>       // std::vector – dynamické pole (nosič všech dat)

namespace nn {          // vše je ve jmenném prostoru `nn`, ať se to neplete s jinými knihovnami

// ---------------------------------------------------------------------------
//  Základní typové aliasy
// ---------------------------------------------------------------------------
using Scalar = double;            // Scalar = double: jedno reálné číslo (váha, vstup, výstup…)
using Vector = std::vector<Scalar>;  // Vector = std::vector<double>: jednorozměrné pole reálných čísel

// ---------------------------------------------------------------------------
//  Aktivační funkce – nelinearita aplikovaná na výstup neuronu
// ---------------------------------------------------------------------------
struct Activation {                                   // struct = pohromadě funkce, její derivace a název
    std::function<Scalar(Scalar)> f;                  // f: double -> double; samotná aktivační funkce f(x)
    std::function<Scalar(Scalar, Scalar)> df;         // df: (x, y) -> double; derivace f' (x=předaktivace, y=f(x))
    std::string name;                                 // name: std::string; lidsky čitelný název ("tanh"…)
};

namespace activations {           // "továrničky", které vracejí hotovou strukturu Activation

inline Activation sigmoid() {                         // vrací sigmoidu: hodnoty stlačí do (0, 1)
    return {                                          // agregátní inicializace struktury Activation
        [](Scalar x) { return Scalar{1} / (Scalar{1} + std::exp(-x)); },  // f(x)=1/(1+e^-x); x:double, výsledek:double
        [](Scalar /*x*/, Scalar y) { return y * (Scalar{1} - y); },       // f'(x)=y(1-y); y=sigmoid(x), typ double
        "sigmoid",                                    // name: řetězcová konstanta
    };
}

inline Activation tanh() {                            // hyperbolický tangens: hodnoty do (-1, 1)
    return {
        [](Scalar x) { return std::tanh(x); },                       // f(x)=tanh(x); x:double -> double
        [](Scalar /*x*/, Scalar y) { return Scalar{1} - y * y; },    // f'(x)=1-tanh^2(x)=1-y*y; y:double
        "tanh",                                       // name
    };
}

inline Activation relu() {                            // ReLU: záporné vstupy usekne na nulu
    return {
        [](Scalar x) { return x > Scalar{0} ? x : Scalar{0}; },              // f(x)=max(0,x); x:double -> double
        [](Scalar x, Scalar /*y*/) { return x > Scalar{0} ? Scalar{1} : Scalar{0}; },  // f'(x)=1 pro x>0, jinak 0
        "relu",                                       // name
    };
}

inline Activation leaky_relu(Scalar alpha = Scalar{0.01}) {  // alpha:double – sklon pro záporné x (výchozí 0.01)
    return {
        [alpha](Scalar x) { return x > Scalar{0} ? x : alpha * x; },              // f(x)=x pro x>0, jinak alpha*x
        [alpha](Scalar x, Scalar /*y*/) { return x > Scalar{0} ? Scalar{1} : alpha; },  // f'(x)=1, resp. alpha
        "leaky_relu",                                 // name
    };
}

inline Activation identity() {                        // identita: nic nemění – vhodná pro výstupní vrstvu regrese
    return {
        [](Scalar x) { return x; },                              // f(x)=x
        [](Scalar /*x*/, Scalar /*y*/) { return Scalar{1}; },    // f'(x)=1 (konstantní derivace)
        "identity",                                   // name
    };
}

}  // namespace activations

// ---------------------------------------------------------------------------
//  Jedna plně propojená vrstva
// ---------------------------------------------------------------------------
class Layer {                                         // třída reprezentující jednu vrstvu neuronů
public:
    Layer(std::size_t in_size, std::size_t out_size, Activation activation)  // konstruktor: rozměry + aktivace
        : in_size_(in_size),                          // in_size_:size_t – počet vstupů (neuronů předchozí vrstvy)
          out_size_(out_size),                        // out_size_:size_t – počet neuronů (výstupů) této vrstvy
          activation_(std::move(activation)),         // activation_:Activation – přesun aktivace do členu (bez kopie)
          weights_(out_size * in_size),               // weights_:Vector – matice vah, velikost out*in, řádkově
          biases_(out_size, Scalar{0}),               // biases_:Vector – prahy, jeden na neuron, init 0
          pre_activation_(out_size),                  // pre_activation_:Vector – z=W*x+b před aktivací (cache)
          output_(out_size),                          // output_:Vector – a=f(z) po aktivaci (cache)
          delta_(out_size) {}                         // delta_:Vector – chybový člen δ pro backprop (cache)

    template <class RNG>                               // RNG: libovolný generátor náhodných čísel (šablonový parametr)
    void initialize(RNG& rng) {                        // naplní váhy náhodně; rng se předává odkazem
        const Scalar limit =                           // limit:double – mez rovnoměrného rozdělení (Xavier/He)
            std::sqrt(Scalar{6} / static_cast<Scalar>(in_size_ + out_size_));  // = sqrt(6/(fan_in+fan_out))
        std::uniform_real_distribution<Scalar> dist(-limit, limit);  // dist – rovnoměrné rozdělení na <-limit, limit>
        for (auto& w : weights_) {                     // w:Scalar& – reference na každou váhu v poli
            w = dist(rng);                             // přiřadí náhodnou hodnotu z rozdělení
        }
        std::fill(biases_.begin(), biases_.end(), Scalar{0});  // všechny biasy vynuluje
    }

    const Vector& forward(std::span<const Scalar> input) {  // dopředný průchod; input:span (jen čtení, bez kopie)
        for (std::size_t o = 0; o < out_size_; ++o) {  // o:size_t – index výstupního neuronu
            Scalar sum = biases_[o];                   // sum:double – akumulátor, začíná na biasu neuronu o
            const std::size_t row = o * in_size_;      // row:size_t – začátek řádku vah neuronu o v poli weights_
            for (std::size_t i = 0; i < in_size_; ++i) {  // i:size_t – index vstupu
                sum += weights_[row + i] * input[i];   // váha[o,i] * vstup[i] přičti do sumy
            }
            pre_activation_[o] = sum;                  // ulož předaktivaci z (pro derivaci při backpropu)
            output_[o] = activation_.f(sum);           // ulož aktivovaný výstup a = f(z)
        }
        return output_;                                // vrať referenci na výstupní vektor (bez kopie)
    }

    std::size_t in_size() const noexcept { return in_size_; }    // getter: počet vstupů; noexcept = nevyhodí výjimku
    std::size_t out_size() const noexcept { return out_size_; }  // getter: počet výstupů (neuronů)

    const Vector& output() const noexcept { return output_; }              // jen pro čtení: poslední výstup a
    const Vector& pre_activation() const noexcept { return pre_activation_; }  // jen pro čtení: poslední z

    Vector& delta() noexcept { return delta_; }                  // zápis i čtení δ (mění se při backpropu)
    const Vector& delta() const noexcept { return delta_; }      // jen čtení δ (přetížení pro konstantní objekt)

    const Activation& activation() const noexcept { return activation_; }  // přístup k aktivaci (f a df)

    Vector& weights() noexcept { return weights_; }              // zápis/čtení vah (potřeba při update)
    const Vector& weights() const noexcept { return weights_; }  // jen čtení vah
    Vector& biases() noexcept { return biases_; }                // zápis/čtení biasů
    const Vector& biases() const noexcept { return biases_; }    // jen čtení biasů

private:
    std::size_t in_size_;      // in_size_:size_t – počet vstupů vrstvy (neměnné po konstrukci)
    std::size_t out_size_;     // out_size_:size_t – počet neuronů vrstvy
    Activation activation_;    // activation_:Activation – aktivační funkce této vrstvy

    Vector weights_;           // weights_:vector<double> – váhy, řádkově, tvar [out_size, in_size]
    Vector biases_;            // biases_:vector<double> – prahy, tvar [out_size]
    Vector pre_activation_;    // pre_activation_:vector<double> – z = W*x + b z posledního forwardu
    Vector output_;            // output_:vector<double> – a = f(z) z posledního forwardu
    Vector delta_;             // delta_:vector<double> – chybový člen δ pro zpětné šíření
};

// ---------------------------------------------------------------------------
//  Popis topologie a nastavení tréninku
// ---------------------------------------------------------------------------
struct LayerSpec {                 // recept na jednu vrstvu při stavbě sítě
    std::size_t neurons;           // neurons:size_t – kolik neuronů má vrstva mít
    Activation activation;         // activation:Activation – jaká aktivace se použije
};

struct TrainingConfig {                                  // nastavení učení, vše s rozumnými výchozími hodnotami
    std::size_t epochs = 2000;                           // epochs:size_t – počet průchodů celým datasetem
    Scalar learning_rate = Scalar{0.05};                 // learning_rate:double – velikost kroku gradientu
    std::size_t batch_size = 16;                         // batch_size:size_t – velikost mini-dávky (0 = celá data)
    bool shuffle = true;                                 // shuffle:bool – zamíchat pořadí vzorků v každé epoše?
    unsigned seed = 42;                                  // seed:unsigned – semínko pro reprodukovatelné míchání
    std::function<void(std::size_t, Scalar)> on_epoch = nullptr;  // callback (epocha, ztráta) – smí být prázdný
    std::size_t report_every = 100;                      // report_every:size_t – jak často volat on_epoch
};

// ---------------------------------------------------------------------------
//  Samotná síť
// ---------------------------------------------------------------------------
class NeuralNetwork {                                    // třída spojující vrstvy do celé sítě
public:
    NeuralNetwork(std::size_t input_size, std::vector<LayerSpec> specs, unsigned seed = 42)  // vstup, vrstvy, seed
        : input_size_(input_size), rng_(seed) {          // input_size_:size_t; rng_:mt19937 nastartován ze seedu
        if (specs.empty()) {                             // ověření: síť musí mít aspoň jednu vrstvu
            throw std::invalid_argument("network must have at least one layer");  // jinak výjimka
        }
        std::size_t prev = input_size;                   // prev:size_t – kolik vstupů má aktuální vrstva (mění se)
        layers_.reserve(specs.size());                   // předalokace kapacity vektoru vrstev (optimalizace)
        for (auto& spec : specs) {                        // spec:LayerSpec& – reference na recept vrstvy
            layers_.emplace_back(prev, spec.neurons, std::move(spec.activation));  // vytvoř vrstvu na místě
            prev = spec.neurons;                          // výstup této vrstvy = vstup té další
        }
        output_size_ = prev;                              // output_size_:size_t – šířka poslední vrstvy = výstup sítě
        for (auto& layer : layers_) {                     // layer:Layer& – projdi všechny vrstvy
            layer.initialize(rng_);                       // inicializuj váhy náhodně sdíleným generátorem
        }
    }

    std::size_t input_size() const noexcept { return input_size_; }    // getter: rozměr vstupu sítě
    std::size_t output_size() const noexcept { return output_size_; }  // getter: rozměr výstupu sítě

    const Vector& predict(std::span<const Scalar> input) {  // predikce: input:span jen pro čtení
        if (input.size() != input_size_) {                // kontrola shody rozměru vstupu
            throw std::invalid_argument("predict: input size mismatch");  // jinak výjimka
        }
        std::span<const Scalar> current = input;          // current:span – "proud" dat mezi vrstvami, na začátku vstup
        for (auto& layer : layers_) {                     // postupně přes všechny vrstvy
            current = layer.forward(current);             // výstup vrstvy se stává vstupem té další
        }
        return layers_.back().output();                   // vrať výstup poslední vrstvy (referenci)
    }

    Scalar loss(const std::vector<Vector>& inputs, const std::vector<Vector>& targets) {  // MSE přes dataset
        if (inputs.size() != targets.size()) {            // počet vstupů musí odpovídat počtu cílů
            throw std::invalid_argument("loss: inputs/targets size mismatch");  // jinak výjimka
        }
        Scalar total = 0;                                 // total:double – akumulátor sumy čtvercových chyb
        for (std::size_t s = 0; s < inputs.size(); ++s) { // s:size_t – index vzorku v datasetu
            const Vector& out = predict(inputs[s]);       // out:const Vector& – predikce sítě pro vzorek s
            for (std::size_t o = 0; o < out.size(); ++o) {  // o:size_t – index výstupní složky
                const Scalar diff = out[o] - targets[s][o];  // diff:double – odchylka predikce od cíle
                total += diff * diff;                     // přičti čtverec odchylky
            }
        }
        return total / static_cast<Scalar>(inputs.size());  // průměr = střední kvadratická chyba
    }

    void train(const std::vector<Vector>& inputs,         // trénink; inputs:vektor vstupních vektorů
               const std::vector<Vector>& targets,        // targets:vektor cílových vektorů
               const TrainingConfig& cfg) {               // cfg:const TrainingConfig& – nastavení učení
        if (inputs.size() != targets.size()) {            // kontrola shody počtu vstupů a cílů
            throw std::invalid_argument("train: inputs/targets size mismatch");
        }
        if (inputs.empty()) {                             // kontrola: dataset nesmí být prázdný
            throw std::invalid_argument("train: empty dataset");
        }

        const std::size_t n = inputs.size();              // n:size_t – celkový počet trénovacích vzorků
        std::size_t batch = cfg.batch_size == 0 ? n : std::min(cfg.batch_size, n);  // batch:size_t – reálná velikost dávky

        std::vector<std::size_t> order(n);                // order:vector<size_t> – pořadí indexů vzorků
        for (std::size_t i = 0; i < n; ++i) {             // i:size_t – index
            order[i] = i;                                 // naplň identitou 0,1,2,…,n-1
        }

        std::mt19937 rng(cfg.seed);                       // rng:mt19937 – generátor pro míchání (deterministický ze seedu)

        for (std::size_t epoch = 0; epoch < cfg.epochs; ++epoch) {  // epoch:size_t – číslo epochy
            if (cfg.shuffle) {                            // má-li se míchat…
                std::shuffle(order.begin(), order.end(), rng);  // náhodně přeházej pořadí vzorků
            }

            for (std::size_t start = 0; start < n; start += batch) {  // start:size_t – začátek aktuální dávky
                const std::size_t end = std::min(start + batch, n);   // end:size_t – konec dávky (ošetří zbytek)
                zero_gradients();                         // vynuluj akumulátory gradientů před dávkou
                for (std::size_t k = start; k < end; ++k) {  // k:size_t – pozice v zamíchaném pořadí
                    const std::size_t idx = order[k];     // idx:size_t – skutečný index vzorku v datech
                    accumulate_gradient(inputs[idx], targets[idx]);  // spočti a přičti gradient tohoto vzorku
                }
                apply_gradients(cfg.learning_rate, end - start);  // uprav váhy průměrem gradientu přes dávku
            }

            if (cfg.on_epoch &&                           // je nastaven callback a zároveň…
                (epoch % cfg.report_every == 0 || epoch + 1 == cfg.epochs)) {  // …je čas hlásit (nebo poslední epocha)
                cfg.on_epoch(epoch, loss(inputs, targets));  // zavolej callback s číslem epochy a aktuální ztrátou
            }
        }
    }

private:
    void zero_gradients() {                               // připraví/vynuluje akumulátory gradientů
        if (grad_weights_.empty()) {                      // jsou-li ještě nealokované (první volání)…
            grad_weights_.resize(layers_.size());         // …vytvoř jeden akumulátor vah na vrstvu
            grad_biases_.resize(layers_.size());          // …a jeden akumulátor biasů na vrstvu
            for (std::size_t l = 0; l < layers_.size(); ++l) {  // l:size_t – index vrstvy
                grad_weights_[l].assign(layers_[l].weights().size(), Scalar{0});  // nuly ve tvaru vah vrstvy
                grad_biases_[l].assign(layers_[l].biases().size(), Scalar{0});    // nuly ve tvaru biasů vrstvy
            }
            return;                                       // hotovo, poprvé alokováno
        }
        for (std::size_t l = 0; l < layers_.size(); ++l) {  // jinak jen přepiš nulami
            std::fill(grad_weights_[l].begin(), grad_weights_[l].end(), Scalar{0});  // vynuluj gradienty vah
            std::fill(grad_biases_[l].begin(), grad_biases_[l].end(), Scalar{0});    // vynuluj gradienty biasů
        }
    }

    void accumulate_gradient(const Vector& input, const Vector& target) {  // forward+backward pro jeden vzorek
        predict(input);                                   // dopředný průchod naplní cache (output_, pre_activation_)

        Layer& out_layer = layers_.back();                // out_layer:Layer& – reference na výstupní vrstvu
        const Vector& out = out_layer.output();           // out:const Vector& – predikce (a) výstupní vrstvy
        const Vector& out_pre = out_layer.pre_activation();  // out_pre:const Vector& – předaktivace (z) výstupu
        Vector& out_delta = out_layer.delta();            // out_delta:Vector& – sem uložíme δ výstupní vrstvy
        for (std::size_t o = 0; o < out.size(); ++o) {    // o:size_t – index výstupního neuronu
            const Scalar error = out[o] - target[o];      // error:double – odchylka predikce od cíle (a - t)
            out_delta[o] = error * out_layer.activation().df(out_pre[o], out[o]);  // δ = (a-t)*f'(z)
        }

        for (std::size_t l = layers_.size(); l-- > 1;) {  // l jde od poslední-1 dolů k 1 (zpětné šíření)
            Layer& next = layers_[l];                     // next:Layer& – vrstva blíž výstupu (l)
            Layer& cur = layers_[l - 1];                  // cur:Layer& – vrstva blíž vstupu (l-1), počítáme její δ
            const Vector& cur_out = cur.output();         // cur_out:const Vector& – výstup a vrstvy cur
            const Vector& cur_pre = cur.pre_activation();  // cur_pre:const Vector& – předaktivace z vrstvy cur
            Vector& cur_delta = cur.delta();              // cur_delta:Vector& – sem uložíme δ vrstvy cur
            const Vector& next_w = next.weights();        // next_w:const Vector& – váhy vrstvy next
            const Vector& next_delta = next.delta();      // next_delta:const Vector& – už spočítané δ vrstvy next

            for (std::size_t i = 0; i < cur.out_size(); ++i) {  // i:size_t – neuron ve vrstvě cur
                Scalar sum = 0;                           // sum:double – vážený součet δ z následující vrstvy
                for (std::size_t o = 0; o < next.out_size(); ++o) {  // o:size_t – neuron ve vrstvě next
                    sum += next_w[o * next.in_size() + i] * next_delta[o];  // váha(o,i)*δ_next(o)
                }
                cur_delta[i] = sum * cur.activation().df(cur_pre[i], cur_out[i]);  // δ_cur = sum * f'(z)
            }
        }

        for (std::size_t l = 0; l < layers_.size(); ++l) {  // l:size_t – projdi vrstvy zepředu a přičti gradienty
            Layer& layer = layers_[l];                    // layer:Layer& – aktuální vrstva
            const Vector& delta = layer.delta();          // delta:const Vector& – δ této vrstvy
            std::span<const Scalar> layer_input =         // layer_input:span – vstup do této vrstvy…
                (l == 0) ? std::span<const Scalar>(input)                       // …první vrstva: vstup vzorku
                         : std::span<const Scalar>(layers_[l - 1].output());    // …jinak výstup předchozí vrstvy
            Vector& gw = grad_weights_[l];                // gw:Vector& – akumulátor gradientu vah vrstvy l
            Vector& gb = grad_biases_[l];                 // gb:Vector& – akumulátor gradientu biasů vrstvy l
            const std::size_t in = layer.in_size();       // in:size_t – počet vstupů vrstvy
            for (std::size_t o = 0; o < layer.out_size(); ++o) {  // o:size_t – neuron vrstvy
                const std::size_t row = o * in;           // row:size_t – řádek neuronu o v poli vah
                for (std::size_t i = 0; i < in; ++i) {    // i:size_t – vstup
                    gw[row + i] += delta[o] * layer_input[i];  // ∂L/∂w = δ(o) * vstup(i)
                }
                gb[o] += delta[o];                        // ∂L/∂b = δ(o)
            }
        }
    }

    void apply_gradients(Scalar learning_rate, std::size_t batch_count) {  // krok SGD: uprav váhy
        const Scalar scale = learning_rate / static_cast<Scalar>(batch_count);  // scale:double – lr zprůměrovaný přes dávku
        for (std::size_t l = 0; l < layers_.size(); ++l) {  // l:size_t – vrstva
            Layer& layer = layers_[l];                    // layer:Layer& – aktuální vrstva
            Vector& w = layer.weights();                  // w:Vector& – váhy vrstvy (budeme upravovat)
            Vector& b = layer.biases();                   // b:Vector& – biasy vrstvy
            const Vector& gw = grad_weights_[l];          // gw:const Vector& – nasčítaný gradient vah
            const Vector& gb = grad_biases_[l];           // gb:const Vector& – nasčítaný gradient biasů
            for (std::size_t i = 0; i < w.size(); ++i) {  // i:size_t – index váhy
                w[i] -= scale * gw[i];                    // posun proti gradientu: w = w - lr*grad
            }
            for (std::size_t i = 0; i < b.size(); ++i) {  // i:size_t – index biasu
                b[i] -= scale * gb[i];                    // stejný krok pro biasy
            }
        }
    }

    std::size_t input_size_;                // input_size_:size_t – rozměr vstupu sítě
    std::size_t output_size_ = 0;           // output_size_:size_t – rozměr výstupu sítě (šířka poslední vrstvy)
    std::mt19937 rng_;                      // rng_:mt19937 – generátor pro inicializaci vah
    std::vector<Layer> layers_;             // layers_:vector<Layer> – uspořádaný seznam vrstev

    std::vector<Vector> grad_weights_;      // grad_weights_:vektor polí – akumulátor ∂L/∂w po vrstvách
    std::vector<Vector> grad_biases_;       // grad_biases_:vektor polí – akumulátor ∂L/∂b po vrstvách
};

}  // namespace nn

#endif  // NN_NEURAL_NETWORK_ANNOTATED_HPP   // konec include guardu
