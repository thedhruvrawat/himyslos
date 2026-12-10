#!/usr/bin/env bash
# Builds report/final/main.tex in a clean temp dir holding only main.tex and figures/. acmart.cls is not installed
# system-wide on this laptop (Overleaf ships it), so the class alone is found through TEXINPUTS.
set -euo pipefail
F="$(cd "$(dirname "$0")/.." && pwd)"; T="$(mktemp -d)"
cp -r "$F/main.tex" "$F/figures" "$T/"
(cd "$T" && TEXINPUTS="$F/../:" latexmk -pdf -interaction=nonstopmode main.tex >/dev/null 2>&1) || true
grep -o "Output written.*" "$T/main.log"; grep -E "^!|undefined|Overfull" "$T/main.log" || true
cp "$T/main.pdf" "$F/main.pdf"; rm -rf "$T"
