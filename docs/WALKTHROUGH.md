# Průvodce kódem — proč je tam každý blok

Tenhle dokument bere celý program po malých blocích a u každého vysvětluje
**proč tam je** — jaké rozhodnutí za ním stojí, co by se pokazilo bez něj a jaké
byly alternativy. Doplňuje tak:

- `neural_network_annotated.hpp` … *co* každý řádek dělá (typ + význam),
- `docs/THEORY.md` … *jaká matematika* se implementuje,
- tento soubor … *proč* je kód napsaný právě takhle.

---

## Soubor `include/nn/neural_network.hpp`

### Include guard
```cpp
#ifndef NN_NEURAL_NETWORK_HPP
#define NN_NEURAL_NETWORK_HPP
...
#endif
```
**Proč:** hlavička se může do jednoho překladu dostat víckrát (přes různé
`#include`). Bez guardu by se definice tříd objevily dvakrát → chyba překladu
„redefinition". Guard zajistí, že se tělo vloží jen jednou. (Alternativa
`#pragma once` funguje taky, ale klasický guard je 100% přenositelný.)

### Hlavičky standardní knihovny
```cpp
#include <algorithm>  // std::shuffle, std::fill, std::min/max
#include <cmath>      // exp, tanh, sqrt
#include <random>     // mt19937, uniform_real_distribution
#include <span>       // std::span
...
```
**Proč každou zvlášť a s komentářem:** includuje se přesně to, co se používá —
ne „velký kombinovaný header". Drží to dobu překladu nízko a čtenáři je hned
jasné, odkud který nástroj je. `<span>` a `<numbers>` (v demu) jsou důvod, proč
projekt vyžaduje **C++20**.

### Typové aliasy
```cpp
using Scalar = double;
using Vector = std::vector<Scalar>;
```
**Proč:** jedno místo, kde se rozhoduje o přesnosti. Kdybys chtěl `float` (menší
paměť, rychlejší SIMD) nebo `long double`, změníš jeden řádek a celý kód se
přizpůsobí. Kód nikde nepíše `double` natvrdo právě proto, aby tahle záměna
zůstala triviální.

### Struktura `Activation`
```cpp
struct Activation {
    std::function<Scalar(Scalar)> f;
    std::function<Scalar(Scalar, Scalar)> df;
    std::string name;
};
```
**Proč drží `f` a `df` pohromadě:** aktivace a její derivace k sobě neoddělitelně
patří — kdyby byly zvlášť, dalo by se omylem spárovat `tanh` s derivací `relu`.
Tady je nespleteš.
**Proč `std::function` a ne šablona:** umožní to mít v jedné síti různé aktivace
na různých vrstvách a měnit je za běhu (uložené v `std::vector<Layer>`). Cena je
malé nepřímé volání navíc — pro učební/aproximační kód zanedbatelné; výhodou je
jednoduchost a flexibilita.
**Proč `df` bere dva argumenty `(x, y)`:** některé derivace jde spočítat levně
z už hotového výstupu `y = f(x)` (sigmoid: `y*(1-y)`, tanh: `1-y*y`), jiné
potřebují předaktivaci `x` (relu: podle znaménka). Předáním obou má každá
aktivace to, co potřebuje, bez zbytečného přepočítávání.

### Továrničky aktivací
```cpp
inline Activation tanh() { return { [](Scalar x){...}, [](Scalar,Scalar y){...}, "tanh" }; }
```
**Proč funkce vracející strukturu, a ne globální konstanty:** vrací se čerstvá
kopie → žádný sdílený globální stav, bezpečné ve vícevláknu, jasné vlastnictví.
**Proč `inline`:** funkce je definovaná v hlavičce; `inline` dovolí, aby ji
includovalo víc `.cpp` bez chyby „multiple definition" při linkování.
**Proč `leaky_relu(alpha = 0.01)`:** parametr se „zapamatuje" v lambdě přes
capture `[alpha]`, takže výsledná `Activation` je samostatná a nese si svůj sklon.

### Třída `Layer` — konstruktor a inicializační seznam
```cpp
Layer(std::size_t in, std::size_t out, Activation act)
    : in_size_(in), out_size_(out), activation_(std::move(act)),
      weights_(out*in), biases_(out, 0), pre_activation_(out),
      output_(out), delta_(out) {}
```
**Proč inicializační seznam a ne přiřazení v těle:** členy se konstruují rovnou
se správnou velikostí, bez zbytečné „prázdné" konstrukce a následného
přiřazení.
**Proč `std::move(act)`:** `Activation` obsahuje `std::function` a `std::string`
— přesun je levnější než kopie a volající strukturu už nepotřebuje.
**Proč se hned alokují `pre_activation_`, `output_`, `delta_`:** tyto buffery se
používají v každém forwardu/backwardu. Naalokovat je jednou v konstruktoru
znamená **nulové alokace v trénovací smyčce** — hlavní důvod, proč je trénink
svižný.
**Proč `weights_(out*in)` jako jeden plochý vektor a ne `vector<vector>`:** data
leží souvisle v paměti (lepší cache lokalita) a přístup `weights_[o*in + i]` je
rychlejší než dvojitá indirekce. Cena: musíme počítat index ručně.

### `Layer::initialize`
```cpp
const Scalar limit = std::sqrt(Scalar{6} / (in_size_ + out_size_));
std::uniform_real_distribution<Scalar> dist(-limit, limit);
for (auto& w : weights_) w = dist(rng);
std::fill(biases_.begin(), biases_.end(), Scalar{0});
```
**Proč se váhy losují a nejsou nulové:** kdyby všechny neurony vrstvy začínaly
stejně, počítaly by pořád totéž a učily se totéž (tzv. *symmetry breaking* by
nikdy nenastal). Náhoda tuto symetrii rozbije.
**Proč zrovna `sqrt(6/(in+out))` (Xavier):** udržuje rozptyl signálu i gradientů
podobný napříč vrstvami → zabraňuje explozi/zániku hodnot. Kdyby byl rozsah moc
velký, `tanh` se rychle nasytí (derivace ≈ 0, síť se neučí); moc malý → signál
zeslábne.
**Proč biasy na nule:** není důvod je rozbíjet — symetrii už rozbily váhy, a
nulový bias je neutrální start.
**Proč `RNG&` jako šablona:** funkce nepředpokládá konkrétní generátor; funguje
s `mt19937` i s čímkoli, co splní rozhraní. Předává se **odkazem**, aby všechny
vrstvy čerpaly z jednoho proudu náhody (a byly reprodukovatelné jedním seedem).

### `Layer::forward`
```cpp
Scalar sum = biases_[o];
const std::size_t row = o * in_size_;
for (std::size_t i = 0; i < in_size_; ++i)
    sum += weights_[row + i] * input[i];
pre_activation_[o] = sum;
output_[o] = activation_.f(sum);
```
**Proč `sum` začíná na biasu:** ušetří se zvláštní přičtení biasu po smyčce —
bias je „váha k jedničce", tak se rovnou použije jako počáteční hodnota.
**Proč `row` mimo vnitřní smyčku:** `o*in_size_` se spočítá jednou na neuron, ne
v každé iteraci — drobná, ale zadarmo získaná optimalizace.
**Proč se ukládá `pre_activation_[o]` i `output_[o]`:** obě hodnoty potřebuje
zpětný průchod (`df` může chtít `z` i `a`). Uložení teď ušetří druhý forward
během backpropu.
**Proč `std::span<const Scalar> input`:** funkce si vstup jen čte a nechce ho
vlastnit ani kopírovat. `span` je „ukazatel + délka" — funguje pro `vector`,
pole i výřez, bez alokace. `const` slibuje, že vstup nezměníme.
**Proč vrací `const Vector&`:** výstup se rovnou předává další vrstvě bez kopie.

### Gettery a `const` přetížení
```cpp
Vector& delta() noexcept { return delta_; }
const Vector& delta() const noexcept { return delta_; }
```
**Proč dvě verze:** na neкonstantní vrstvě chceš zápis (backprop mění `delta_`),
na konstantní jen čtení. Přetížení podle `const` to zařídí automaticky.
**Proč `noexcept`:** gettery nikdy nevyhodí výjimku; označení pomáhá překladači
optimalizovat a dokumentuje záruku.
**Proč vůbec gettery a `private` členy:** třída chrání svá data (nelze omylem
zvenčí rozhodit velikost `weights_`) a dává řízený přístup jen tam, kde je
potřeba (síť musí umět číst/měnit váhy při updatu).

### `LayerSpec` a `TrainingConfig`
```cpp
struct LayerSpec { std::size_t neurons; Activation activation; };
struct TrainingConfig { std::size_t epochs = 2000; Scalar learning_rate = 0.05; ... };
```
**Proč `LayerSpec`:** popisuje topologii deklarativně — síť postavíš seznamem
`{ {32, tanh()}, {1, identity()} }`, což se čte jako obrázek sítě.
**Proč `TrainingConfig` s výchozími hodnotami:** trénink má hodně parametrů;
sdružení do jedné struktury s rozumnými defaulty znamená, že měníš jen to, co
potřebuješ (`cfg.epochs = 8000;`), a signatura `train` zůstane krátká.
**Proč `on_epoch` jako `std::function` = nullptr:** volitelný háček pro logování
ztráty. Když ho nenastavíš, trénink o něj nezakopne (`if (cfg.on_epoch)`).
Oddělení „co se počítá" od „jak se to reportuje" drží knihovnu bez závislosti na
`iostream`.

### `NeuralNetwork` — konstruktor
```cpp
if (specs.empty()) throw std::invalid_argument("...at least one layer");
std::size_t prev = input_size;
for (auto& spec : specs) { layers_.emplace_back(prev, spec.neurons, ...); prev = spec.neurons; }
output_size_ = prev;
for (auto& layer : layers_) layer.initialize(rng_);
```
**Proč kontrola `specs.empty()`:** síť bez vrstev nedává smysl; lepší srozumitelná
výjimka hned než záhadný pád později.
**Proč proměnná `prev`:** vstup každé vrstvy = výstup té předchozí. `prev` tuhle
„zřetězenou" velikost nese, takže uživatel zadává jen počty neuronов, ne
rozměry matic — ty se dopočítají.
**Proč `emplace_back`:** vrstva se zkonstruuje přímo v vektoru, bez dočasné kopie.
**Proč se inicializuje až v druhé smyčce:** nejdřív se postaví celá topologie
(a zjistí se rozměry), pak se naplní váhy. Odděluje to „strukturu" od „obsahu".

### `NeuralNetwork::predict`
```cpp
if (input.size() != input_size_) throw std::invalid_argument("...size mismatch");
std::span<const Scalar> current = input;
for (auto& layer : layers_) current = layer.forward(current);
return layers_.back().output();
```
**Proč kontrola velikosti vstupu:** chytí nejčastější chybu volajícího (špatný
rozměr) s jasnou hláškou místo čtení za hranicí pole.
**Proč `current` typu `span`:** proud dat mezi vrstvami se předává bez kopírování
— výstup jedné vrstvy je `const Vector&`, ze kterého se udělá `span` pro další.
**Proč vrací referenci na výstup poslední vrstvy:** volající často jen čte jednu
hodnotu (`predict(x)[0]`) — netřeba kopírovat celý vektor.

### `NeuralNetwork::loss`
```cpp
const Vector& out = predict(inputs[s]);
const Scalar diff = out[o] - targets[s][o];
total += diff * diff;
return total / inputs.size();
```
**Proč samostatná metoda:** používá se ve dvou rolích — pro reporting v
`on_epoch` a v testech jako měřítko, že se síť učí. Jedna definice, žádná
duplicita.
**Proč MSE (čtverec):** hladká, všude diferencovatelná chybová funkce vhodná pro
regresi; velké chyby trestá víc. Derivace `(a - t)` je jednoduchá, což se hodí v
backpropu.

### `NeuralNetwork::train` — příprava
```cpp
const std::size_t n = inputs.size();
std::size_t batch = cfg.batch_size == 0 ? n : std::min(cfg.batch_size, n);
std::vector<std::size_t> order(n); for (...) order[i] = i;
std::mt19937 rng(cfg.seed);
```
**Proč `batch == 0 ? n`:** dává uživateli zkratku „chci full-batch" bez
zvláštního přepínače. `std::min(batch, n)` ošetří, že dávka nemůže být větší než
dataset.
**Proč pole indexů `order` a ne míchání dat samotných:** míchá se levné pole
`size_t`, ne velké vektory vstupů/cílů. Data zůstanou na místě, mění se jen
pořadí, ve kterém se procházejí.
**Proč vlastní `rng(cfg.seed)` uvnitř train:** míchání je reprodukovatelné a
nezávislé na generátoru vah — dva různé účely, dva různé proudy náhody.

### `train` — hlavní smyčka
```cpp
for (epoch ...) {
    if (cfg.shuffle) std::shuffle(order.begin(), order.end(), rng);
    for (start = 0; start < n; start += batch) {
        zero_gradients();
        for (k = start; k < end; ++k) accumulate_gradient(inputs[order[k]], ...);
        apply_gradients(cfg.learning_rate, end - start);
    }
    if (cfg.on_epoch && (epoch % report_every == 0 || last)) cfg.on_epoch(epoch, loss(...));
}
```
**Proč se míchá každou epochu:** brání síti „naučit se pořadí" a rozbíjí
korelace mezi po sobě jdoucími vzorky → stabilnější a lepší konvergence SGD.
**Proč `zero_gradients` před každou dávkou:** gradienty se přes dávku
*nasčítávají*; kdyby se nevynulovaly, míchaly by se s předchozí dávkou.
**Proč `end - start` a ne `batch`:** poslední dávka může být kratší (dataset se
nemusí dělit beze zbytku). Předává se skutečný počet vzorků, aby průměrování v
`apply_gradients` sedělo.
**Proč report jen občas a navíc v poslední epoše:** `loss()` projde celý dataset
— počítat ho každou epochu by zpomalovalo. `report_every` to ředí; podmínka
`|| last` zajistí, že vždycky uvidíš finální ztrátu.

### `zero_gradients` — líná alokace
```cpp
if (grad_weights_.empty()) { grad_weights_.resize(...); ...assign(size, 0)...; return; }
for (l ...) std::fill(grad_weights_[l].begin(), grad_weights_[l].end(), 0);
```
**Proč se buffery alokují až při prvním volání:** rozměry gradientů = rozměry
vah, které zná až hotová síť. První průchod je naalokuje na správnou velikost,
další průchody je jen **přepíšou nulami** (`std::fill`) bez další alokace — opět
princip „žádné alokace v horké smyčce".

### `accumulate_gradient` — tři bloky
```cpp
predict(input);                         // (1) forward naplní cache
... out_delta[o] = error * df(...);     // (2a) delta výstupní vrstvy
for (l = layers-1 ... 1) ... cur_delta[i] = sum * df(...);  // (2b) delta skrytých
... gw[...] += delta[o]*layer_input[i]; gb[o] += delta[o];  // (3) gradienty
```
**Proč nejdřív `predict`:** backprop potřebuje `z` a `a` z forwardu — musí tedy
proběhnout dopředný průchod, který je uloží do cache.
**Proč se dělí na výstupní a skryté vrstvy:** výstupní delta se počítá přímo z
chyby `(a - t)`, kdežto skrytá delta z delt *následující* vrstvy. Jsou to dva
různé vzorce (viz THEORY §4), proto dva bloky.
**Proč smyčka `l-- > 1` jde odzadu:** delta vrstvy závisí na deltě té za ní —
musí se počítat od výstupu ke vstupu. Odtud název *back*-propagation.
**Proč `layer_input` řeší `l == 0` zvlášť:** vstup první vrstvy je vzorek `input`,
vstup ostatních je výstup předchozí vrstvy. Ternární operátor to sjednotí do
jednoho `span`.
**Proč `+=` (nasčítávání):** jeden vzorek přispěje svým gradientem; přes dávku se
příspěvky sčítají, aby se pak zprůměrovaly.

### `apply_gradients`
```cpp
const Scalar scale = learning_rate / batch_count;
w[i] -= scale * gw[i];
b[i] -= scale * gb[i];
```
**Proč dělení `batch_count`:** `gw` drží *součet* gradientů přes dávku; dělením
vznikne gradient *průměrné* ztráty. Bez toho by velikost kroku závisela na
velikosti dávky (velká dávka = obří krok).
**Proč `-=`:** jdeme *proti* gradientu — to je celý princip minimalizace
(gradient ukazuje směr růstu ztráty, my chceme klesat).

### Členské proměnné sítě
```cpp
std::mt19937 rng_;
std::vector<Layer> layers_;
std::vector<Vector> grad_weights_, grad_biases_;
```
**Proč `grad_*` žijí v síti, ne ve vrstvě:** jsou to *dočasné* akumulátory
tréninku, ne stav modelu. Kdyby síť netrénovala (jen predikovala), nemusí
existovat — proto líná alokace v `zero_gradients`. Drží se pohromadě per-vrstvu,
aby index `l` odpovídal `layers_[l]`.

---

## Soubor `src/main.cpp`

### Anonymní namespace
```cpp
namespace { ... }
```
**Proč:** všechny pomocné funkce (`run_task_1d`, `evaluate_1d`, …) jsou interní
pro tento soubor — anonymní namespace jim dá *interní linkage*, takže se
nepletou s jinými překladovými jednotkami a nezaneřádí globální prostor.

### `Task1D` / `Task2D`
```cpp
struct Task1D { std::string name; std::function<Scalar(Scalar)> fn; Scalar lo, hi; };
```
**Proč strukturou popsat úlohu:** oddělí to *zadání* (jaká funkce, jaký obor) od
*mechaniky* (jak se trénuje). Přidat další funkci = přidat jeden řádek do
seznamu, ne kopírovat kód. To je celý smysl `tasks_1d` v `main`.
**Proč `std::function` pro `fn`:** úlohy jsou v jednom `std::vector`, každá s
jinou lambdou — potřebují jednotný typ, který libovolnou lambdu obalí.

### `make_dataset_1d` — parametrizace
```cpp
const Scalar t = static_cast<Scalar>(i) / (count - 1);
const Scalar x = task.lo + t * (task.hi - task.lo);
```
**Proč přes parametr `t ∈ [0,1]`:** lineární interpolace mezi `lo` a `hi` dá
rovnoměrné pokrytí oboru nezávisle na tom, jaké ty meze jsou. `i/(count-1)`
zajistí, že první bod je přesně `lo` a poslední přesně `hi`.
**Proč `inputs.reserve(count)`:** předem známe počet vzorků; rezervace zabrání
opakovaným realokacím vektoru při `push_back`.
**Proč vstup i cíl jako vektor (`{x}`, `{fn(x)}`):** rozhraní sítě pracuje s
vektory (obecně víc vstupů/výstupů). I pro 1D funkci je vstup vektor délky 1 —
konzistence s 2D případem.

### `split_holdout` a `eval_set` — trénink vs. validace
```cpp
Split split_holdout(in, tg, stride);   // každý stride-tý vzorek → validace
ErrStats eval_set(net, in, tg);        // mae + max chyba na dané množině
```
**Proč vůbec rozdělovat data:** kdyby se chyba měřila jen na datech, na kterých
se síť učila, nepoznali bychom rozdíl mezi „naučila se tvar funkce" a „zapamatovala
si trénovací body" (přeučení). Proto se `stride`-tý vzorek (zde každý pátý, tj.
20 %) dá stranou jako **validační** a síť ho během tréninku nikdy nevidí.
**Proč `ErrStats {mae, max_err}`:** vrací obě čísla najednou, aby se stejným
kódem daly změřit trénovací i validační data a výsledky se daly postavit vedle
sebe.
**Co dělá dobrý výsledek:** validační chyba ≈ trénovací chyba → síť generalizuje.
Kdyby byla validační výrazně vyšší, byl by to příznak přeučení.

### `evaluate_1d` — hustá mřížka vs. tabulka
```cpp
constexpr std::size_t grid = 200;   // měření chyby
... for (i=0; i<=8; ...)            // tisk tabulky
```
**Proč dvě rozlišení:** chybu (`mae`, `max_err`) měříme na *husté* mřížce (200
bodů), aby číslo bylo reprezentativní i mezi trénovacími body (test generalizace).
Tabulku tiskneme jen na 9 bodech, aby se vešla na obrazovku a šla přečíst.
**Proč `max_err` vedle `mae`:** průměr může skrýt lokální „ujetí" (typicky na
krajích oboru). Maximum ho odhalí — proto se hlásí obojí.
**Proč `std::setw`/`setprecision`:** zarovnané sloupce s pevným počtem desetin se
čtou mnohem líp než syrová čísla.

### `run_task_1d` — volba topologie
```cpp
nn::NeuralNetwork net(1, { {32, tanh()}, {32, tanh()}, {1, identity()} }, 1234);
cfg.epochs = 8000; cfg.learning_rate = 0.03; cfg.batch_size = 16;
```
**Proč dvě skryté vrstvy po 32 s `tanh`:** dost kapacity na hladké 1D funkce,
`tanh` má hladkou derivaci a nesytí se tak snadno jako sigmoid. Viz THEORY §8.
**Proč `identity` na výstupu:** regrese potřebuje neomezený obor hodnot; `tanh`
na výstupu by uměl jen `(-1,1)`.
**Proč zrovna 8000 epoch a lr 0.03:** empiricky — nižší-frekvenční funkce (sin,
x²) konvergují dřív, ale `0.5·sin(3x)+0.5` potřebuje víc kroků; hodnoty jsou zvolené
tak, aby *všechny* úlohy skončily s malou chybou. Seed `1234` dělá běh
reprodukovatelný.
**Proč `on_epoch` tiskne ve vědeckém formátu:** ztráta padá přes několik řádů
(z ~10⁻¹ na ~10⁻³); `std::scientific` to zobrazí čitelně.
**Proč 150 vzorků a `split_holdout(…, 5)`:** vygeneruje se 150 bodů, z nichž 20 %
(30) jde do validace a zbytek (120) do tréninku. Síť se učí jen z trénovací části
(`net.train(data.train_in, …)`) a chyba se pak hlásí zvlášť pro trénink a zvlášť
pro neviděnou validaci — tak je vidět, že se opravdu naučila tvar funkce.

### `run_task_2d` — mřížka 24×24
```cpp
constexpr std::size_t side = 24;   // 576 bodů celkem
{48, tanh()}, {48, tanh()}, {1, identity()}
const Split data = split_holdout(inputs, targets, 5);  // 20 % do validace
```
**Proč mřížka a ne náhodné body:** 2D funkci chceme pokrýt rovnoměrně; pravidelná
mřížka `side×side` to zaručí. 24×24 = 576 vzorků je kompromis mezi pokrytím a
rychlostí; z nich ~116 (každý pátý) padne do validace a ~460 zbude na trénink.
**Proč širší vrstvy (48 vs. 32):** 2D funkce má bohatší strukturu než 1D →
potřebuje víc neuronů, aby ji síť zachytila.
**Proč se hlásí trénink i validace zvlášť:** stejně jako u 1D — porovnání chyby na
viděných a neviděných bodech ukáže, jestli síť generalizuje, nebo se přeučila.
Tabulka pod tím pak projede jeden průřez 2D funkcí po *anti-diagonále* `(x, hi−…)`,
aby bylo vidět chování v obou proměnných najednou.

### `main` — tabulka úloh
```cpp
const std::vector<Task1D> tasks_1d = { {"sin(x)", ...}, {"x^2", ...}, ... };
for (const auto& task : tasks_1d) run_task_1d(task);
```
**Proč seznam a smyčka:** přidání další funkce k aproximaci = jeden řádek. Kód,
který trénuje a vyhodnocuje, se nemění — čistá separace „data vs. logika".
**Proč vybrané funkce (sin, x², gauss, 0.5·sin(3x)+0.5):** pokrývají různé režimy —
periodická, polynomiální, lokalizovaná „hrbol", vyšší frekvence. Ukazují, že
stejná architektura zvládne kvalitativně různé cíle.
**Proč `return 0`:** signalizuje operačnímu systému úspěch; nenulový kód by
znamenal chybu (využívá to i `ctest`).

---

## Soubor `tests/test_nn.cpp`

### Mini „framework"
```cpp
int g_failures = 0;
void check(bool cond, const std::string& msg) { if(!cond){++g_failures; ...} }
```
**Proč vlastní `check` a ne GoogleTest apod.:** projekt má být bez závislostí.
Pár řádků stačí — počítá selhání a na konci podle nich vrátí exit kód, což je
vše, co `ctest` potřebuje.

### `test_xor`
```cpp
inputs = {{0,0},{0,1},{1,0},{1,1}}; targets = {{0},{1},{1},{0}};
... {8, tanh()}, {1, sigmoid()} ...
check(|pred - truth| < 0.15, ...);
```
**Proč XOR:** klasický test, který **nejde** vyřešit bez skryté vrstvy (není
lineárně separovatelný). Když ho síť zvládne, prokázala, že skryté vrstvy a
backprop reálně fungují.
**Proč `sigmoid` na výstupu:** cíle jsou 0/1 — sigmoid je přirozeně mapuje do
`(0,1)`.
**Proč tolerance 0.15 a ne rovnost:** síť dává *spojité* skóre (např. 0.93 pro
cíl 1). Test ověřuje, že je *dostatečně blízko*, ne bitově přesné.

### `test_sine_regression`
```cpp
const double before = net.loss(...);
net.train(...);
const double after = net.loss(...);
check(after < before, ...); check(after < 0.01, ...);
```
**Proč měřit ztrátu před i po:** `after < before` dokazuje, že *učení něco
dělá* (gradient míří správným směrem). `after < 0.01` navíc žádá, aby výsledek
byl *dobrý*, ne jen o kousek lepší. Dvě různé záruky, dvě kontroly.

### `test_shapes`
```cpp
check(net.input_size() == 3); check(net.output_size() == 2);
check(net.predict({...}).size() == 2);
```
**Proč:** rychlá pojistka, že se rozměry propíšou celou sítí správně (3 vstupy →
… → 2 výstupy). Chytí hloupé chyby v topologii dřív, než se projeví v tréninku.

### `main` testů
```cpp
if (g_failures == 0) return EXIT_SUCCESS; else return EXIT_FAILURE;
```
**Proč exit kód:** `ctest`/CI poznají úspěch jen podle návratové hodnoty. Nula =
prošlo, nenula = spadlo — proto se selhání počítají a promítnou do kódu.

---

## Soubor `CMakeLists.txt`

```cmake
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
```
**Proč:** projekt používá `std::span`, `std::numbers`, koncepty — vyžaduje C++20.
`REQUIRED ON` zajistí, že překlad *selže* na starším kompilátoru místo tichého
downgradu. `EXTENSIONS OFF` vynutí přenositelný `-std=c++20` místo
`-std=gnu++20`.

```cmake
add_library(nn INTERFACE)
target_include_directories(nn INTERFACE ${...}/include)
```
**Proč INTERFACE knihovna:** kód je hlavičkový — nemá se co kompilovat do `.a`.
INTERFACE cíl jen předává „přidej si `include/` do cesty" každému, kdo na `nn`
záviší. Cíle `approximate` i `nn_tests` pak jen `target_link_libraries(... nn)`.

```cmake
if(NOT CMAKE_BUILD_TYPE) set(CMAKE_BUILD_TYPE Release) endif()
target_compile_options(... -Wall -Wextra -O2)  # /W4 na MSVC
```
**Proč default Release:** trénink je početně náročný; bez optimalizací (`-O2`)
by běžel násobně pomaleji. Default šetří uživateli překvapení „proč to trvá".
**Proč `-Wall -Wextra`:** zapne varování, která odhalí typické chyby (nepoužitá
proměnná, záměna znaménka). Kód je psaný tak, aby byl *bez varování*.

```cmake
enable_testing()
add_test(NAME nn_tests COMMAND nn_tests)
```
**Proč:** zaregistruje testy do CTest, takže `ctest` (a CI) je umí spustit a
vyhodnotit jednotně.

---

## Soubor `.github/workflows/ci.yml`

```yaml
strategy:
  fail-fast: false
  matrix:
    include: [ Linux GCC, Linux Clang, Windows MSVC, macOS Clang ]
```
**Proč matice tří OS a tří kompilátorů:** C++ se mezi GCC/Clang/MSVC v detailech
liší (přenositelnost, varování, chování knihovny). Matice ověří, že kód
překládá a prochází *všude*, ne jen na jednom stroji.
**Proč `fail-fast: false`:** kdyby default (true) zabil celou matici po prvním
selhání, neviděl bys, jestli problém je jen na jedné platformě. Takhle doběhnou
všechny a hned víš rozsah.

```yaml
- run: cmake -B build -DCMAKE_BUILD_TYPE=Release
- run: cmake --build build --config Release -j
- run: ctest --test-dir build --build-config Release --output-on-failure
```
**Proč `--config Release` i u buildu i u ctest:** MSVC je *multi-config*
generátor — typ buildu se volí až při kompilaci/testu, ne při konfiguraci. Flag
zajistí, že se na Windows testuje opravdu Release.
**Proč `--output-on-failure`:** když test spadne, CI rovnou ukáže jeho výstup —
nemusíš logy lovit ručně.
**Proč `-j`:** paralelní překlad využije všechna jádra runneru → rychlejší CI.
```
