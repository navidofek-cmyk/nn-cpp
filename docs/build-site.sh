#!/usr/bin/env bash
# Vygeneruje statický web z pohádky.
#
# docs/pohadka.html je psaná ve formátu pro Artifact (začíná <title> a <style>,
# bez <!doctype>/<html>/<head>/<body>). Tento skript ji zabalí do úplného,
# samostatného HTML dokumentu do složky site/, kterou pak nasadí GitHub Pages.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/docs/pohadka.html"
OUT_DIR="$ROOT/site"
OUT="$OUT_DIR/index.html"

mkdir -p "$OUT_DIR"
touch "$OUT_DIR/.nojekyll"   # ať GitHub Pages neignoruje soubory a nechá HTML být

{
  printf '%s\n' '<!doctype html>'
  printf '%s\n' '<html lang="cs">'
  printf '%s\n' '<head>'
  printf '%s\n' '<meta charset="utf-8">'
  printf '%s\n' '<meta name="viewport" content="width=device-width, initial-scale=1">'
  printf '%s\n' '<meta name="description" content="Pohádka o neuronové síti, která se učí kreslit funkce — každá kapitola navázaná na skutečný C++20 kód.">'
  # <title>, <style>, <main> a <script> z pohádky. Prohlížeč při <main>
  # automaticky uzavře <head> a otevře <body>, takže dokument je platný.
  cat "$SRC"
  printf '%s\n' '</html>'
} > "$OUT"

echo "Hotovo: $OUT"
