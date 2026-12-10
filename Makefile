# Build, test and reproduce the CPU part of the report. README.md says what each target does and how long it takes.
# The GPU part (engine runs) has its own steps in README.md, section "GPU reproduction".

PY      := .venv/bin/python
STAGE   := build/stage
SLICES  := results/engine_e5/v3/slices/v3

.PHONY: help setup test lint traces slices-check sim-small sim figures report check all clean

help:
	@echo "make setup | test | lint | traces | slices-check | sim-small | sim | figures | report | check | all | clean"

## Python environment with pinned dependencies (uv.lock; requirements.txt holds the same pins for pip).
setup:
	@if command -v uv >/dev/null 2>&1; then uv sync --locked; \
	else python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; fi
	@$(PY) --version

## Unit tests (no GPU, no network): the order modules, the patches, the simulator and the scorers.
test:
	$(PY) -m pytest -q -p no:cacheprovider

lint:
	$(PY) -m ruff check .

## Download the two Mooncake traces (pinned commit, SHA-256 checked) and normalize them to parquet.
traces:
	bash traces/fetch.sh
	$(PY) -I traces/prepare.py normalize mooncake_conversation mooncake_toolagent

## Re-cut the 10 conversation-trace windows from the downloaded trace and compare them byte for byte with the
## shipped slices (needs `make traces`).
slices-check:
	@mkdir -p build/slices
	@set -e; for w in 0 1 2 3 4 5 6 7 8 9; do \
	  st=$$($(PY) -c "import json; print(json.load(open('$(SLICES)/c0.1_w$$w.jsonl.meta.json'))['start_s'])"); \
	  $(PY) -I proto/deadline/make_slice.py --trace mooncake_conversation --start-s $$st --wall-s 660 \
	    --compress 0.1 --seed 0 --max-prompt 30000 --out build/slices/c0.1_w$$w.jsonl > /dev/null; \
	  cmp build/slices/c0.1_w$$w.jsonl $(SLICES)/c0.1_w$$w.jsonl && echo "same c0.1_w$$w"; done

## Simulator. sim-small: the heavier load only, nothing written (seconds). sim: both loads, writes
## results/report_sim/<UTC time>/cells.csv (well under a minute on 8 cores).
sim-small:
	$(PY) -I analysis/exploratory/hotfirst_screen.py configs/report_sim.yaml --smoke

sim:
	$(PY) -I analysis/exploratory/hotfirst_screen.py configs/report_sim.yaml

## Figure data from the shipped summaries, then every report figure as PDF from a staged copy of report/
## (the committed report/final stays untouched). Output: build/figures/*.pdf. Needs pdflatex (TeX Live).
figures:
	$(PY) -I analysis/report/fig_e9.py
	$(PY) -I analysis/report/fig_mech.py
	$(PY) -I analysis/report/fig_sendwait.py
	rm -rf $(STAGE)
	mkdir -p $(STAGE)/results/engine_e13/score build/figures
	cp -r report $(STAGE)/report
	cp results/engine_e13/score/e13.json $(STAGE)/results/engine_e13/score/
	bash $(STAGE)/report/final/build/build.sh
	cmp $(STAGE)/report/final/build/figsrc/tail.dat report/final/build/figsrc/tail.dat
	cp $(STAGE)/report/final/figures/*.pdf build/figures/
	git diff --exit-code -- report/figdata && echo "figure data regenerated unchanged"

## The report PDF from report/final/main.tex, with the figures of `make figures` when present, else the committed
## ones. Output: build/report/main.pdf. Needs latexmk and the acmart class (TeX Live or Overleaf).
report:
	rm -rf build/report
	mkdir -p build/report
	cp report/final/main.tex build/report/
	cp -r report/final/figures build/report/figures
	@if ls build/figures/*.pdf >/dev/null 2>&1; then cp build/figures/*.pdf build/report/figures/; \
	  echo "using the figures in build/figures"; fi
	cd build/report && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > latexmk.log 2>&1 \
	  || { tail -30 main.log; exit 1; }
	@grep -o "Output written.*" build/report/main.log

## Recompute the report's numbers and compare them with the text of report/final/main.tex.
check:
	$(PY) -I scripts/check_numbers.py

all: setup lint test sim-small figures report check

clean:
	rm -rf build
