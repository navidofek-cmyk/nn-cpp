# nn-cpp — aproximace funkcí neuronovou sítí (C++20)

![CI](https://github.com/navidofek-cmyk/nn-cpp/actions/workflows/ci.yml/badge.svg)

Malá, na ničem nezávislá dopředná neuronová síť (vícevrstvý perceptron)
s back-propagací, napsaná v čistém C++20 s využitím pouze standardní knihovny.
Demo natrénuje síť na aproximaci několika matematických funkcí.

## Co to umí

- Plně propojené vrstvy s volitelnou aktivační funkcí na každé vrstvě
  (`sigmoid`, `tanh`, `relu`, `leaky_relu`, `identity`).
- Trénink mini-batch stochastickým gradientním sestupem (SGD) s MSE ztrátou.
- He/Xavier inicializace vah, volitelný callback pro sledování ztráty.
- Celá knihovna je v jednom hlavičkovém souboru: `include/nn/neural_network.hpp`.

## Struktura

```
include/nn/neural_network.hpp            knihovna (Activation, Layer, NeuralNetwork)
include/nn/neural_network_annotated.hpp  učební kopie s komentářem u každého řádku
                                         (typ proměnné + význam); chová se identicky
include/nn/optimize.hpp                  minimalizace funkcí (konj. gradienty + multi-start)
src/main.cpp                    demo — aproximace několika funkcí
src/minimize.cpp                demo — minimalizace „ošklivých" funkcí (banán, mnoho minim)
src/learned_surface.cpp         demo — síť + optimalizátor: hledání minima naučené krajiny
tests/test_nn.cpp               testy sítě (XOR, regrese sinu, generalizace, tvary)
tests/test_optimize.cpp         testy optimalizátoru + integrační test síť+optimalizátor
docs/THEORY.md                  matematická teorie navázaná přesně na řádky kódu
docs/WALKTHROUGH.md             průvodce po blocích: proč tam každý kus kódu je
CMakeLists.txt                  build
```

## Dokumentace

Ke kódu jsou tři doplňující pohledy:

- [`docs/THEORY.md`](docs/THEORY.md) — matematické pozadí (dopředný průchod,
  zpětné šíření, gradientní sestup, inicializace) s odkazy na konkrétní vzorce,
  proměnné a řádky zdrojového kódu. *Jaká matematika* se implementuje.
- [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md) — průvodce celým programem po
  malých blocích s vysvětlením, *proč* je každý kus napsaný právě takhle
  (rozhodnutí, alternativy, co by se pokazilo bez něj).
- [`include/nn/neural_network_annotated.hpp`](include/nn/neural_network_annotated.hpp)
  — kopie knihovny s komentářem u každého řádku (*co* dělá + typ proměnné).
- [`docs/pohadka.html`](docs/pohadka.html) — **webová pohádka**: celý program
  vyprávěný jako příběh (věže neuronů, kouzelné brány, poslové omylu, sestup do
  údolí), kde každá kapitola ukazuje skutečný úryvek kódu. Otevři v prohlížeči.

### Publikace pohádky jako statického webu (GitHub Pages)

Pohádka se dá hostovat jako statická stránka. Skript `docs/build-site.sh` z ní
vyrobí úplný HTML dokument do složky `site/`; workflow
`.github/workflows/pages.yml` ho pak nasadí na GitHub Pages.

Lokální náhled:

```bash
./docs/build-site.sh          # vygeneruje site/index.html
python3 -m http.server -d site 8000
# otevři http://localhost:8000
```

Zapnutí na GitHubu (jednorázově): **Settings → Pages → Build and deployment →
Source: _GitHub Actions_**. Po dalším pushi na větev se web sám nasadí a URL se
objeví v běhu workflow (a v Settings → Pages).

### Kontrola konzistence dokumentace

Skript `docs/check-consistency.sh` (a job _Docs consistency_ v CI) hlídá, že
dokumentace nezaostane za kódem:

- `site/index.html` je přesně to, co vyrobí `docs/build-site.sh` z pohádky;
- čísla ve výsledkové tabulce v `docs/pohadka.html` odpovídají tomu, co skutečně
  vytiskne `./build/approximate`.

Když někdo změní demo nebo pohádku a zapomene srovnat to druhé, CI to zachytí.
Lokálně: `bash docs/check-consistency.sh`.

## Sestavení a spuštění

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

./build/approximate      # demo — aproximace funkcí sítí (tabulky chyb)
./build/minimize         # demo — minimalizace „ošklivých" funkcí
ctest --test-dir build   # všechny testy (nn_tests + test_optimize)
```

Vyžaduje kompilátor s podporou C++20 (GCC 10+, Clang 12+, MSVC 2019+).

## Aproximované funkce v demu

Jednorozměrné (vstup `x`, výstup `f(x)`):

| Funkce                | Definiční obor |
|-----------------------|----------------|
| `sin(x)`              | `[-π, π]`      |
| `x²`                  | `[-1, 1]`      |
| `exp(-x²)`            | `[-3, 3]`      |
| `0.5·sin(3x) + 0.5`   | `[-π, π]`      |

Dvourozměrná (vstup `x, y`):

| Funkce            | Definiční obor  |
|-------------------|-----------------|
| `sin(x)·cos(y)`   | `[-π, π]²`      |

Pro každou funkci se vytvoří nová síť, natrénuje se na vzorcích z definičního
oboru a vypíše se tabulka porovnávající predikci sítě se skutečnou hodnotou
včetně střední a maximální absolutní chyby.

## Minimalizace funkcí (`./build/minimize`)

Stejný princip jako trénink sítě — jdi po gradientu dolů — se dá použít i na
**hledání minima funkcí**. Modul [`include/nn/optimize.hpp`](include/nn/optimize.hpp)
nabízí nelineární konjugované gradienty s Armijo line-search (gradient se počítá
numericky, takže funguje na libovolnou funkci) a **multi-start** z náhodných
počátků pro globální hledání. Demo `src/minimize.cpp` to ukazuje na klasických
testovacích funkcích:

| Funkce | Charakter | Globální minimum |
|--------|-----------|------------------|
| Sphere | konvexní miska | `(0,0)`, f=0 |
| **Rosenbrock** („banán") | úzké zakřivené údolí | `(1,1)`, f=0 |
| **Rastrigin** | mřížka mnoha lokálních minim | `(0,0)`, f=0 |
| **Ackley** | spousta vln, hluboká jáma | `(0,0)`, f=0 |
| Himmelblau | čtyři rovnocenná minima | např. `(3,2)`, f=0 |

Pointa: **banánové údolí** (Rosenbrock) zvládne lokální metoda i z jednoho
počátku, ale funkce s **mnoha lokálními minimy** (Rastrigin, Ackley) jeden běh
uvězní v nejbližší jámě — teprve multi-start najde globální minimum. Demo tenhle
rozdíl vypisuje vedle sebe (jeden běh uvázne s `f ≈ 5–8`, multi-start dá `f ≈ 0`).

### Síť + optimalizátor dohromady (`./build/learned_surface`)

Obě části se dají propojit: síť se natrénuje na **kopcovité krajině** (2D funkce
se dvěma údolími) a pak optimalizátor hledá minimum té **naučené** krajiny —
sestupuje po gradientu výstupu sítě. Z jednoho počátku sklouzne do mělkého údolí
(lokální minimum), ale multi-start najde to hluboké — a jeho poloha je jen ~0.09
od skutečného minima. Ukazuje to, že se síť naučila tvar krajiny natolik věrně,
že se v ní dá „chodit". (Trénink sítě je ostatně sám minimalizace ztráty — tady
jen minimalizujeme, co se síť naučila.) Integrační test v `tests/test_optimize.cpp`
tohle spojení ověřuje automaticky.

```cpp
#include "nn/optimize.hpp"
// f(x,y) = (1-x)^2 + 100(y-x^2)^2  (Rosenbrock)
auto rosen = [](const nn::opt::Vec& p) {
    return (1 - p[0]) * (1 - p[0]) + 100 * (p[1] - p[0]*p[0]) * (p[1] - p[0]*p[0]);
};
nn::opt::Result r = nn::opt::minimize(rosen, {-1.2, 1.0});  // -> x ≈ (1, 1), f ≈ 0
```

## Použití knihovny

```cpp
#include "nn/neural_network.hpp"
using namespace nn;

// Síť 1 -> 32 (tanh) -> 32 (tanh) -> 1 (lineární výstup)
NeuralNetwork net(1, {
    {32, activations::tanh()},
    {32, activations::tanh()},
    {1,  activations::identity()},
});

std::vector<Vector> inputs  = {{-1.0}, {0.0}, {1.0}};
std::vector<Vector> targets = {{ 1.0}, {0.0}, {1.0}};

TrainingConfig cfg;
cfg.epochs = 3000;
cfg.learning_rate = 0.02;
net.train(inputs, targets, cfg);

Vector y = net.predict(std::vector<Scalar>{0.5});  // -> přibližně 0.25
```

## Jak to funguje

Síť je klasický MLP trénovaný gradientním sestupem:

1. **Dopředný průchod** — každá vrstva spočítá `a = f(W·x + b)` a uloží si
   mezivýsledky pro zpětný průchod.
2. **Zpětná propagace** — z výstupní vrstvy se spočítá chyba `δ = (a − t)·f'(z)`
   a řetězovým pravidlem se propaguje k dřívějším vrstvám.
3. **Aktualizace** — gradienty se přes mini-batch nasčítají a váhy se posunou
   proti gradientu s krokem `learning_rate`.

Pro hladké funkce se osvědčují skryté vrstvy s `tanh` a lineární výstupní
vrstva (`identity`), která umí reprezentovat libovolný rozsah hodnot.
