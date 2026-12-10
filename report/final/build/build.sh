#!/usr/bin/env bash
# Renders every report figure to report/final/figures/*.pdf. Run from anywhere; needs TeX Live and Python 3.
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"   # report/
B="$R/final/build"; OUT="$R/final/figures"; TMP="$(mktemp -d)"
mkdir -p "$OUT"
python3 "$B/make_tail_data.py" "$R/../results/engine_e13/score/e13.json" "$B/figsrc/tail.dat"
render() { # name, source path relative to report/
  (cd "$R" && pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$TMP" -jobname="$1" \
     "\def\figfile{$2}\input{final/build/wrap.tex}" >"$TMP/$1.out" 2>&1) || { tail -30 "$TMP/$1.out"; exit 1; }
  cp "$TMP/$1.pdf" "$OUT/$1.pdf"; echo "ok $1"
}
render fig_pipeline  final/build/figsrc/fig_pipeline.tex
render fig_pair      final/build/figsrc/fig_pair.tex
render fig_buckets   final/build/figsrc/fig_buckets.tex
render fig_hol       figures/fig_queue.tex
render fig_utility   final/build/figsrc/fig_utility.tex
render fig_tiers     final/build/figsrc/fig_tiers.tex
render fig_system    final/build/figsrc/fig_system.tex
render fig_order_hw  figures/fig_e9.tex
render fig_deadwork  final/build/figsrc/fig_deadwork.tex
render fig_sim_utility final/build/figsrc/fig_simutil.tex
render fig_cap_tradeoff final/build/figsrc/fig_captrade.tex
render fig_tail_a30  final/build/figsrc/fig_tail.tex
rm -rf "$TMP"
