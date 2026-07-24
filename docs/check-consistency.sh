#!/usr/bin/env bash
# Konzistenční kontrola: hlídá, že dokumentace nezaostane za kódem.
#
#  1) site/index.html musí být přesně to, co vyrobí docs/build-site.sh
#     z docs/pohadka.html (jinak je nasazený web zastaralý).
#  2) Čísla ve výsledkové tabulce v docs/pohadka.html musí odpovídat tomu,
#     co skutečně vytiskne demo (jinak jsou v pohádce stará čísla).
#
# Určeno hlavně pro CI (jedna platforma, Linux/GCC — čísla jsou deterministická
# díky pevným seedům). Spouštěj z kořene repozitáře nebo odkudkoli.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
fail=0

# Tolerance pro porovnání čísel (kryje drobný rozdíl zaokrouhlení tabulky na
# 4 místa + případný nepatrný FP šum knihovny libm mezi verzemi).
TOL=0.00015

# ---------------------------------------------------------------------------
# 1) site/index.html v synchronu s pohádkou
# ---------------------------------------------------------------------------
echo "== [1/2] site/index.html je v synchronu s docs/pohadka.html =="
./docs/build-site.sh >/dev/null
if git diff --quiet -- site/index.html; then
    echo "   OK: site/index.html odpovida pohadce"
else
    echo "   FAIL: site/index.html NEodpovida docs/pohadka.html."
    echo "         Spust ./docs/build-site.sh a commitni site/index.html."
    git --no-pager diff --stat -- site/index.html || true
    git checkout -- site/index.html 2>/dev/null || true   # nech pracovní strom čistý
    fail=1
fi

# ---------------------------------------------------------------------------
# 2) Čísla v tabulce pohádky == čísla z běhu dema
# ---------------------------------------------------------------------------
echo "== [2/2] cisla ve vysledkove tabulce == vystup dema =="
cmake -B build -DCMAKE_BUILD_TYPE=Release >/dev/null 2>&1
cmake --build build --target approximate -j >/dev/null 2>&1
OUT="$(./build/approximate)"

# Demo tiskne pro každou z 5 funkcí řádky "train: mae = X" a "validation: mae = Y".
mapfile -t demo_train < <(printf '%s\n' "$OUT" | awk '/train: +mae =/    {gsub(",","",$4); print $4}')
mapfile -t demo_val   < <(printf '%s\n' "$OUT" | awk '/validation: +mae =/{gsub(",","",$4); print $4}')

# Tabulka: buňky <td class="n">…</td> jdou v pořadí train,val,train,val,…
mapfile -t tab_nums < <(grep -oE '<td class="n">[0-9.]+</td>' docs/pohadka.html \
                        | grep -oE '[0-9.]+')

n_demo=${#demo_train[@]}
n_tab=$(( ${#tab_nums[@]} / 2 ))

if [ "$n_demo" -ne 5 ] || [ "$n_tab" -ne 5 ]; then
    echo "   FAIL: ceka se 5 funkci; demo=$n_demo, tabulka=$n_tab"
    fail=1
fi

# Porovnej pozičně train i validaci s tolerancí TOL.
rows=$(( n_demo < n_tab ? n_demo : n_tab ))
for i in $(seq 0 $((rows - 1))); do
    dt="${demo_train[$i]}"; dv="${demo_val[$i]}"
    tt="${tab_nums[$((2*i))]}"; tv="${tab_nums[$((2*i + 1))]}"
    if ! awk -v a="$dt" -v b="$tt" -v t="$TOL" 'BEGIN{d=a-b; if(d<0)d=-d; exit !(d<=t)}'; then
        echo "   FAIL: radek $((i+1)) train: demo=$dt  tabulka=$tt"
        fail=1
    fi
    if ! awk -v a="$dv" -v b="$tv" -v t="$TOL" 'BEGIN{d=a-b; if(d<0)d=-d; exit !(d<=t)}'; then
        echo "   FAIL: radek $((i+1)) validace: demo=$dv  tabulka=$tv"
        fail=1
    fi
done
[ "$fail" -eq 0 ] && echo "   OK: vsech 5 funkci sedi (train i validace, tolerance $TOL)"

# ---------------------------------------------------------------------------
if [ "$fail" -eq 0 ]; then
    echo "== KONZISTENCE OK =="
    exit 0
fi
echo "== KONZISTENCE SELHALA =="
exit 1
