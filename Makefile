# Build, test and reproduce the CPU part of the report. README.md says what each target does and how long it takes.
# The GPU part (engine runs) has its own steps in README.md, section "GPU reproduction".

PY      := .venv/bin/python
STAGE   := build/stage
SLICES  := results/engine_e5/v3/slices/v3

.PHONY: help setup test lint traces traces-azure slices-check sim-small sim figures check all clean

help:
	@echo "make setup | test | lint | traces | traces-azure | slices-check | sim-small | sim | figures | check | all | clean"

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

## Download the Azure 2023 conversation trace (pinned commit, SHA-256 checked) and normalize it to parquet. Needed only
## for the Azure class cut-offs (proto/engine_shed/e14_plan.py) and for cutting Azure slices.
traces-azure:
	bash traces/fetch.sh azure2023
	$(PY) -I traces/prepare.py normalize azure2023_conv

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

## Figure data from the shipped summaries, then the data figures as PDF from a staged copy of report/
## (the committed report/final stays untouched). These are the figure sources we kept; the submitted PDF's own
## figure source is not in this repository. Output: build/figures/*.pdf. Needs pdflatex (TeX Live).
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

## Recompute the report's numbers and compare them with the text of the submitted report (report/final/main.txt).
check:
	$(PY) -I scripts/check_numbers.py

all: setup lint test sim-small figures check

clean:
	rm -rf build
