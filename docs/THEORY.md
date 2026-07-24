# Teorie navázaná přesně na kód

Tento dokument vysvětluje matematiku vícevrstvého perceptronu (MLP) tak, jak je
**doslova implementována** v `include/nn/neural_network.hpp`. U každého vzorce je
uvedena konkrétní proměnná, metoda a řádek ve zdrojovém kódu. Značení:

| Matematika | Kód | Význam |
|---|---|---|
| $x_i$ | `input[i]` | $i$-tá složka vstupu vrstvy |
| $W^{(l)}_{oi}$ | `weights_[o*in_size_ + i]` | váha z neuronu $i$ do neuronu $o$ ve vrstvě $l$ |
| $b^{(l)}_o$ | `biases_[o]` | práh (bias) neuronu $o$ |
| $z^{(l)}_o$ | `pre_activation_[o]` | předaktivace (vážený součet + bias) |
| $a^{(l)}_o$ | `output_[o]` | aktivace = výstup neuronu |
| $f, f'$ | `activation_.f`, `activation_.df` | aktivační funkce a její derivace |
| $\delta^{(l)}_o$ | `delta_[o]` | chybový člen neuronu (gradient vůči $z$) |
| $\eta$ | `learning_rate` | rychlost učení (krok) |

Uložení vah je **řádkové (row-major)**: matice vrstvy má tvar
`[out_size, in_size]` a prvek $W_{oi}$ leží na indexu `o*in_size_ + i`
(viz `weights_` a komentář na řádku 150).

---

## 1. Neuron a vrstva — dopředný průchod

Jeden neuron $o$ ve vrstvě $l$ počítá vážený součet svých vstupů, přičte bias a
prožene výsledek nelinearitou:

$$
z^{(l)}_o = \sum_{i=1}^{n_{in}} W^{(l)}_{oi}\, a^{(l-1)}_i + b^{(l)}_o
\qquad\qquad
a^{(l)}_o = f\big(z^{(l)}_o\big)
$$

Přesně toto dělá `Layer::forward` (řádky 116–125):

```cpp
Scalar sum = biases_[o];                     // sum = b_o
for (std::size_t i = 0; i < in_size_; ++i)
    sum += weights_[row + i] * input[i];     // sum += W_{oi} * a^{(l-1)}_i
pre_activation_[o] = sum;                     // z_o
output_[o] = activation_.f(sum);             // a_o = f(z_o)
```

Vektorově pro celou vrstvu: $\mathbf{z} = W\mathbf{a}^{(l-1)} + \mathbf{b}$,
$\;\mathbf{a} = f(\mathbf{z})$. Hodnoty $z$ a $a$ se **ukládají do cache**
(`pre_activation_`, `output_`), protože je později potřebuje zpětný průchod.

Celá síť je jen složení vrstev — `NeuralNetwork::predict` (řádky 202–212)
posílá výstup jedné vrstvy na vstup další:

$$
\hat{\mathbf y} = f^{(L)}\!\big(W^{(L)} f^{(L-1)}(\cdots f^{(1)}(W^{(1)}\mathbf x + \mathbf b^{(1)})\cdots)\big)
$$

```cpp
std::span<const Scalar> current = input;
for (auto& layer : layers_)
    current = layer.forward(current);        // výstup vrstvy = vstup další
```

### Proč nelinearita
Bez $f$ by složení vrstev bylo jen součin matic, tedy opět lineární zobrazení —
síť by neuměla nic víc než jednu lineární vrstvu. Nelinearita (`tanh`, `sigmoid`,
`relu`) je to, co dává MLP jeho aproximační sílu (univerzální aproximátor).

---

## 2. Aktivační funkce a jejich derivace

V kódu je aktivace dvojice `{f, df}` (struktura `Activation`, řádky 36–41).
Derivace `df(x, y)` dostává **předaktivaci** $x=z$ i **aktivaci** $y=f(z)$, aby
šla napsat co nejlevněji.

| Funkce | $f(z)$ | $f'(z)$ | zápis v kódu |
|---|---|---|---|
| `sigmoid` | $\sigma(z)=\dfrac{1}{1+e^{-z}}$ | $\sigma(z)\,(1-\sigma(z)) = y(1-y)$ | `y * (1 - y)` |
| `tanh` | $\tanh(z)$ | $1-\tanh^2(z) = 1-y^2$ | `1 - y*y` |
| `relu` | $\max(0,z)$ | $\begin{cases}1 & z>0\\0 & z\le 0\end{cases}$ | `x > 0 ? 1 : 0` |
| `leaky_relu` | $\begin{cases}z & z>0\\ \alpha z & z\le 0\end{cases}$ | $\begin{cases}1 & z>0\\ \alpha & z\le 0\end{cases}$ | `x > 0 ? 1 : alpha` |
| `identity` | $z$ | $1$ | `1` |

Všimni si, že `sigmoid` a `tanh` vyjadřují derivaci přes už spočítaný výstup $y$
(proto berou `y`), zatímco `relu` potřebuje znaménko předaktivace $x=z$. To je
přesně důvod, proč `df` bere oba argumenty.

---

## 3. Chybová (ztrátová) funkce

Trénink minimalizuje **střední kvadratickou chybu** (MSE) přes dataset o $N$
vzorcích s $m$-rozměrným výstupem:

$$
\mathcal L = \frac{1}{N}\sum_{s=1}^{N} \sum_{o=1}^{m} \big(a^{(L)}_{s,o} - t_{s,o}\big)^2
$$

To je doslova `NeuralNetwork::loss` (řádky 214–227):

```cpp
const Scalar diff = out[o] - targets[s][o];  // (a - t)
total += diff * diff;                        // suma čtverců
...
return total / static_cast<Scalar>(inputs.size());  // děleno N
```

> **Poznámka o konstantě $\tfrac12$.** Učebnice často píší $\tfrac12(a-t)^2$, aby
> se derivací vykrátila dvojka. Kód žádnou $\tfrac12$ nemá, takže „správný"
> gradient MSE by měl faktor $2$. Ten se tu jen schová do měřítka kroku — viz
> pozn. na konci sekce 5. Na výsledek učení to nemá vliv, jen efektivně přeškáluje
> `learning_rate`.

---

## 4. Zpětné šíření (back-propagation)

Cílem je spočítat $\dfrac{\partial \mathcal L}{\partial W^{(l)}_{oi}}$ a
$\dfrac{\partial \mathcal L}{\partial b^{(l)}_o}$ pro každou vrstvu. Klíčem je
**chybový člen** neuronu

$$
\delta^{(l)}_o \;=\; \frac{\partial \mathcal L}{\partial z^{(l)}_o},
$$

ze kterého se gradienty vah a biasů dopočítají triviálně. Odvození má tři kroky,
které přesně odpovídají třem blokům v `NeuralNetwork::accumulate_gradient`
(řádky 290–339).

### 4.1 Výstupní vrstva

Pro poslední vrstvu $L$ řetězové pravidlo dává (pro jeden vzorek, ztráta
$\sum_o (a_o - t_o)^2$):

$$
\delta^{(L)}_o
= \frac{\partial \mathcal L}{\partial a^{(L)}_o}\cdot\frac{\partial a^{(L)}_o}{\partial z^{(L)}_o}
= \underbrace{(a^{(L)}_o - t_o)}_{\text{chyba}} \cdot f'\!\big(z^{(L)}_o\big)
$$

Kód (řádky 298–300):

```cpp
const Scalar error = out[o] - target[o];                        // (a - t)
out_delta[o] = error * out_layer.activation().df(out_pre[o], out[o]);  // * f'(z)
```

### 4.2 Skryté vrstvy — propagace chyby zpět

Chyba neuronu ve skryté vrstvě $l$ je součet chyb všech neuronů následující
vrstvy $l{+}1$, vážený příslušnými vahami, opět krát lokální derivace:

$$
\delta^{(l)}_i \;=\; \left(\sum_{o} W^{(l+1)}_{oi}\,\delta^{(l+1)}_o\right) f'\!\big(z^{(l)}_i\big)
$$

Toto je jádro algoritmu — chyba „teče" z výstupu k vstupu. Kód (řádky 313–318):

```cpp
Scalar sum = 0;
for (std::size_t o = 0; o < next.out_size(); ++o)
    sum += next_w[o * next.in_size() + i] * next_delta[o];   // Σ W_{oi} · δ^{(l+1)}_o
cur_delta[i] = sum * cur.activation().df(cur_pre[i], cur_out[i]);  // × f'(z^{(l)}_i)
```

Vnější smyčka `for (std::size_t l = layers_.size(); l-- > 1;)` (řádek 304) jde
vrstvami **odzadu dopředu** — proto „back"-propagation. Index `o*next.in_size()+i`
čte tentýž prvek matice $W^{(l+1)}$, který se ve forwardu použil pro spojení
$i \to o$; jen se teď čte „přes sloupec".

### 4.3 Gradienty vah a biasů

Jakmile známe $\delta$, gradienty jsou:

$$
\frac{\partial \mathcal L}{\partial W^{(l)}_{oi}} = \delta^{(l)}_o \, a^{(l-1)}_i
\qquad\qquad
\frac{\partial \mathcal L}{\partial b^{(l)}_o} = \delta^{(l)}_o
$$

Slovně: gradient váhy = (chyba na výstupu spoje) × (vstup do spoje); gradient
biasu = chyba samotná (jeho „vstup" je konstantní 1). Kód (řádky 330–337) tyto
příspěvky **nasčítává** přes celou mini-dávku do bufferů `grad_weights_`,
`grad_biases_`:

```cpp
gw[row + i] += delta[o] * layer_input[i];    // ∂L/∂W_{oi} += δ_o · a^{(l-1)}_i
...
gb[o] += delta[o];                           // ∂L/∂b_o   += δ_o
```

kde `layer_input` je pro první vrstvu vstup vzorku a pro ostatní výstup
předchozí vrstvy (řádky 326–328) — tedy právě $a^{(l-1)}$.

---

## 5. Aktualizace vah — gradientní sestup

Váhy se posouvají proti gradientu. Protože buffery `grad_*` obsahují **součet**
gradientů přes dávku o velikosti $B$, měřítko kroku obsahuje dělení $B$ — tím
vzniká gradient **průměrné** ztráty přes dávku:

$$
W^{(l)}_{oi} \leftarrow W^{(l)}_{oi} - \frac{\eta}{B}\sum_{s\in \text{batch}} \delta^{(l)}_{s,o}\,a^{(l-1)}_{s,i}
\qquad
b^{(l)}_o \leftarrow b^{(l)}_o - \frac{\eta}{B}\sum_{s\in\text{batch}} \delta^{(l)}_{s,o}
$$

Kód `NeuralNetwork::apply_gradients` (řádky 342–354):

```cpp
const Scalar scale = learning_rate / static_cast<Scalar>(batch_count);  // η / B
...
w[i] -= scale * gw[i];   // W ← W − (η/B)·Σ ∂L/∂W
b[i] -= scale * gb[i];   // b ← b − (η/B)·Σ ∂L/∂b
```

Tomuto režimu (dávka $B$ menší než celý dataset, pořadí zamícháno každou epochu)
se říká **mini-batch stochastický gradientní sestup (SGD)**. Míchání zajišťuje
`std::shuffle(order.begin(), order.end(), rng)` v `train` (řádek 252).

> **Skrytý faktor 2.** Protože ztráta v kódu nemá $\tfrac12$, přesný gradient MSE
> by měl navíc faktor $2$ (z derivace $(a-t)^2$). Kód ho nepíše, takže reálně
> aktualizuje s krokem $\eta' = \eta/2$ „správného" MSE. Je to jen konvence —
> stačí o tom vědět při porovnávání s učebnicovými vzorci.

---

## 6. Inicializace vah (Xavier/Glorot)

Kdyby všechny váhy začínaly stejné (třeba nulové), všechny neurony ve vrstvě by
počítaly totéž a učily se totéž — síť by se „nerozbila do stran". Proto se váhy
losují z rovnoměrného rozdělení s rozsahem odvozeným z počtu vstupů a výstupů
vrstvy (Xavier/Glorot):

$$
W_{oi} \sim \mathcal U(-r, r), \qquad r = \sqrt{\dfrac{6}{n_{in} + n_{out}}}
$$

Kód `Layer::initialize` (řádky 106–113):

```cpp
const Scalar limit = std::sqrt(Scalar{6} / static_cast<Scalar>(in_size_ + out_size_));  // r
std::uniform_real_distribution<Scalar> dist(-limit, limit);
for (auto& w : weights_) w = dist(rng);   // W ~ U(-r, r)
```

Cílem je udržet rozptyl signálu i gradientů zhruba konstantní napříč vrstvami —
zabrání to explozi/zániku hodnot v hlubších sítích. Biasy začínají na nule
(řádek 112), což je běžná a bezpečná volba.

---

## 7. Celý cyklus učení pohromadě

`NeuralNetwork::train` (řádky 230–270) spojuje vše dohromady. Jedna **epocha** =
jeden průchod všemi vzorky; uvnitř se dataset zpracuje po dávkách:

```
pro každou epochu:
    (volitelně) zamíchej pořadí vzorků            ← std::shuffle, ř. 252
    pro každou dávku [start, end):
        zero_gradients()                          ← ř. 257,  vynuluj Σ∂L
        pro každý vzorek v dávce:
            accumulate_gradient(x, t)             ← ř. 260,  forward + backward
        apply_gradients(η, B)                     ← ř. 262,  krok SGD
    (občas) ohlas ztrátu callbackem on_epoch      ← ř. 265–267
```

Shrnutí toku dat jedním vzorkem:

$$
\mathbf x \xrightarrow[\text{forward}]{\;W,b\;} \mathbf z,\mathbf a
\xrightarrow{\;\text{loss}\;} \mathcal L
\xrightarrow[\text{backward}]{\;f'\;} \boldsymbol\delta
\xrightarrow{\;\times\, a^{(l-1)}\;} \nabla_{W,b}\mathcal L
\xrightarrow[\text{SGD}]{\;-\eta/B\;} W,b
$$

---

## 8. Proč právě `tanh` + lineární výstup pro aproximaci funkcí

V `src/main.cpp` mají 1D i 2D sítě topologii `… → tanh → tanh → identity`:

- **Skryté `tanh`** jsou hladké a mají hladkou derivaci $1-y^2$ — vhodné pro
  aproximaci spojitých funkcí a stabilní gradienty (na rozdíl od `relu`, jehož
  aproximace je po částech lineární / „lomená").
- **Lineární výstup (`identity`)** nemá omezený obor hodnot, takže síť umí
  trefit i cíle mimo interval $(-1,1)$ (např. $x^2$ na $[-1,1]$ dává hodnoty
  $[0,1]$, ale např. jiné funkce mohou jít nad rámec rozsahu `tanh`). Kdyby byl
  výstup `sigmoid`/`tanh`, uměl by síť reprodukovat jen hodnoty v $(0,1)$, resp.
  $(-1,1)$.

To je i důvod, proč XOR test v `tests/test_nn.cpp` používá na výstupu `sigmoid`
(cíle jsou 0/1), zatímco regrese sinu používá `identity`.

---

### Odkazy na zdrojový kód
Všechna čísla řádků odkazují na `include/nn/neural_network.hpp`. Kompletně
komentovanou variantu téhož kódu (typ a význam u každého řádku) najdeš v
`include/nn/neural_network_annotated.hpp`.
