IMAGE  ?= yubi-bondengine:1.0.0
PY     ?= python3
VENV   := .venv
VPY    := $(VENV)/bin/python
export PYTHONPATH := src
export PYTHONHASHSEED := 0

.PHONY: run build test test-docker local venv bench stress replay serve lint coverage clean

## One command: build the container and run the full end-to-end demo (sample + stress + bench)
run: build
	docker run --rm $(IMAGE)

build:
	docker build -t $(IMAGE) .

## Run the automated test suite inside the container
test-docker: build
	docker run --rm --entrypoint python $(IMAGE) -m pytest

## ---- local (no Docker) -------------------------------------------------------
venv: $(VENV)/.ok
$(VENV)/.ok: requirements.txt
	$(PY) -m venv $(VENV)
	$(VPY) -m pip install -q -r requirements.txt
	touch $@

local: venv
	$(VPY) -m bondengine demo --out out

test: venv
	$(VPY) -m pytest

bench: venv
	$(VPY) -m bondengine bench --n 5000 --out out/bench.json

stress: venv
	$(VPY) -m bondengine generate --n 20000 --seed 42 --out out/stress20k_data
	$(VPY) -m bondengine run --data out/stress20k_data --out out/stress20k --workers 8 --no-cashflows

replay: venv
	$(VPY) -m bondengine generate --n 5000 --seed 7 --out out/stress_data
	$(VPY) -m bondengine replay --data out/stress_data --ticks 50000 --out out/replay.json

## Requires the dev tools: $(VPY) -m pip install -r requirements-dev.txt
lint: venv
	$(VPY) -m pyflakes src tests

coverage: venv
	$(VPY) -m coverage run --source=src/bondengine -m pytest
	$(VPY) -m coverage report --fail-under=90

serve: venv
	$(VPY) -m bondengine serve --port 8080 --calendars data/sample/calendars.json

clean:
	rm -rf out .pytest_cache .hypothesis .coverage
