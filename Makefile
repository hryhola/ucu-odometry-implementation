SEED       ?= 42
SEQS       ?= indoor_forward_5 indoor_forward_6 indoor_45_12
EXTRACTOR  ?= orb
MATCHER    ?= bf
STEP       ?= 3
MAX_PAIRS  ?= 200
ESTIMATORS ?= arun

MATCHES_RUN  ?= $(shell ls -1 data/matches 2>/dev/null | grep -E '^[0-9]{8}T[0-9]{6}Z$$' | sort | tail -1)

.PHONY: init install dirs features estimate synthetic list test lint clean

init: install dirs

install:
	uv sync

dirs:
	mkdir -p data/matches data/results notebooks

list:
	uv run vo list

features:
	uv run vo features --sequence $(SEQS) --extractor $(EXTRACTOR) --matcher $(MATCHER) --step $(STEP) --max-pairs $(MAX_PAIRS) --seed $(SEED)

estimate:
	@test -n "$(MATCHES_RUN)" || { echo "no matches in data/matches, run 'make features' first"; exit 1; }
	uv run vo estimate --matches data/matches/$(MATCHES_RUN) --estimator $(ESTIMATORS) --plot --seed $(SEED)

synthetic:
	uv run vo synthetic --estimator $(ESTIMATORS) --noise 0 0.5 1 2 --n-points 200 --trials 100 --seed $(SEED) --plot

test:
	uv run pytest

lint:
	uv run pylint src tests

clean:
	find . -name __pycache__ -not -path "./.venv/*" -exec rm -rf {} +
