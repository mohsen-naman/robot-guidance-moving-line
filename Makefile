# Robot Guidance on a Moving Line: setup, tests, reproduction of the step results, live demo.
# Every tool is called as `python -m ...` so the venv's script shebangs never matter.

# Python >= 3.12 is needed; if python3 is older: make setup PYTHON=python3.12
PYTHON ?= python3
VENV   := .venv
PY     := $(VENV)/bin/python
BUILD  := cpp/build
STEPS  := $(sort $(wildcard steps/*/make_results.py))

.PHONY: help setup setup-locked cpp test test-realtime reproduce demo clean

## help: list the targets
help:
	@grep -E '^## ' Makefile | sed 's/^## /  make /'

## setup: create .venv and install the package with all extras (dev, crosscheck, cpp)
setup:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev,crosscheck,cpp]"

## setup-locked: same, with the exact versions of requirements-lock.txt
setup-locked:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements-lock.txt
	$(PY) -m pip install --no-deps -e .

## cpp: build the C++ part (step 8)
cpp:
	$(PY) -m cmake -S cpp -B $(BUILD)
	$(PY) -m cmake --build $(BUILD) -j

## test: C++ unit tests + the stable Python tests (everything except `wallclock`; the same set as CI)
test: cpp
	$(BUILD)/rt_tests
	$(PY) -m pytest -q -rs -m "not wallclock"

## test-realtime: only the `wallclock` tests (real deadlines); needs an idle machine
test-realtime: cpp
	@echo "NOTE: real-time tests need an idle machine; under load they fail by design (deadline misses), not a bug."
	$(PY) -m pytest -q -m wallclock

## reproduce: rerun every step's make_results.py (rewrites steps/*/results/), then check the key numbers
reproduce: cpp
	@for s in $(STEPS); do echo "== $$s"; $(PY) $$s > /dev/null || exit 1; done
	$(PY) tools/check_results.py

## demo: the step-10 playground in the MuJoCo viewer (needs a display), e.g. make demo ARGS="--brand fanuc"
demo:
	bash steps/10_full_sim_demo/play.sh $(ARGS)

## clean: remove build trees and caches (keeps .venv)
clean:
	rm -rf $(BUILD) build .pytest_cache
