SEED                ?= 42
SEQS                ?= outdoor_forward_1 outdoor_forward_3 indoor_forward_3 indoor_forward_7
ESTIMATORS          ?= arun weighted ransac ransac_weighted
EXTRACTOR           ?= xfeat
MATCHER             ?= lighterglue
TOP_K               ?= 4096
DEVICE              ?= mps
STEP                ?= 4
MAX_PAIRS           ?=
MAX_ERROR_PX        ?= 4
MAX_DEPTH           ?= 50
PIXEL_SIGMA         ?= 1.0
RANSAC_THRESHOLD    ?= 150
PLOTS               ?= 3
DATA_ROOT           ?= data/The UZH FPV Dataset

.PHONY: init install dirs estimate plot art synthetic list test lint clean

init: install dirs

install:
	uv sync

dirs:
	mkdir -p data/results notebooks

list:
	uv run vo list

estimate:
	uv run vo estimate --sequence $(SEQS) --data-root "$(DATA_ROOT)" --estimator $(ESTIMATORS) \
		--extractor $(EXTRACTOR) --matcher $(MATCHER) --top-k $(TOP_K) --device $(DEVICE) --step $(STEP) $(if $(MAX_PAIRS),--max-pairs $(MAX_PAIRS)) \
		--max-error-px $(MAX_ERROR_PX) --max-depth $(MAX_DEPTH) --pixel-sigma $(PIXEL_SIGMA) \
		--ransac-threshold $(RANSAC_THRESHOLD) --plots $(PLOTS) --seed $(SEED)

plot:
	uv run vo plot $(if $(RUN),--run data/results/$(RUN))

art:
	uv run vo art $(if $(RUN),--run data/results/$(RUN)) $(if $(GT),--gt)

synthetic:
	uv run vo synthetic --estimator $(ESTIMATORS) --noise 0 0.5 1 2 --n-points 200 --trials 100 --seed $(SEED) --plot

test:
	uv run pytest

lint:
	uv run pylint src tests

clean:
	find . -name __pycache__ -not -path "./.venv/*" -exec rm -rf {} +
