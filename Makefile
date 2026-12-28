SEED                ?= 42
SEQS_easy           ?= indoor_forward_3 indoor_forward_9 indoor_forward_10 indoor_45_2 indoor_45_4 indoor_45_12 outdoor_forward_1
SEQS_medium         ?= indoor_forward_5 indoor_forward_6 indoor_45_9 indoor_45_13 outdoor_forward_3 outdoor_45_1
SEQS_hard           ?= indoor_forward_7 indoor_45_14 outdoor_forward_5
DIFFICULTY          ?=
SEQS                ?= $(if $(DIFFICULTY),$(foreach d,$(DIFFICULTY),$(SEQS_$(d))),outdoor_forward_1 outdoor_forward_3 indoor_forward_3 indoor_forward_7)
ESTIMATORS          ?= ransac_pnp ransac_pnp_weighted arun weighted ransac ransac_weighted
EXTRACTOR           ?= xfeat
MATCHER             ?= $(if $(filter orb,$(EXTRACTOR)),hamming,lighterglue)
TOP_K               ?= 4096
DEVICE              ?= mps
STEP                ?= 4
MAX_PAIRS           ?=
MAX_ERROR_PX        ?= 4
MAX_DEPTH           ?= 20
PIXEL_SIGMA         ?= 1.0
RANSAC_THRESHOLD    ?= 150
PNP_THRESHOLD       ?= 4
PLOTS               ?= 3
UNDISTORT           ?=
FALLBACK            ?= previous
FAILURE_PLOTS       ?= 5
DATA_ROOT           ?= data/The UZH FPV Dataset
OUT                 ?=
RUN                 ?=
GT                  ?=
NOISE               ?=
TRIALS              ?=

.PHONY: init install dirs estimate plot art synthetic list test lint clean

init: install dirs

install:
	uv sync

dirs:
	mkdir -p data/results

list:
	uv run vo list

estimate:
	uv run vo estimate --sequence $(SEQS) --data-root "$(DATA_ROOT)" --estimator $(ESTIMATORS) \
		--extractor $(EXTRACTOR) --matcher $(MATCHER) --top-k $(TOP_K) --device $(DEVICE) --step $(STEP) $(if $(MAX_PAIRS),--max-pairs $(MAX_PAIRS)) \
		--max-error-px $(MAX_ERROR_PX) --max-depth $(MAX_DEPTH) --pixel-sigma $(PIXEL_SIGMA) \
		--ransac-threshold $(RANSAC_THRESHOLD) --pnp-threshold $(PNP_THRESHOLD) $(if $(UNDISTORT),--undistort) --fallback $(FALLBACK) --failure-plots $(FAILURE_PLOTS) --plots $(PLOTS) --seed $(SEED) $(if $(OUT),--out $(OUT))

plot:
	uv run vo plot $(if $(RUN),--run data/results/$(RUN)) $(if $(OUT),--out $(OUT))

art:
	uv run vo art $(if $(RUN),--run data/results/$(RUN)) $(if $(OUT),--out $(OUT)) --data-root "$(DATA_ROOT)" $(if $(GT),--gt)

synthetic:
	uv run vo synthetic --seed $(SEED) $(if $(NOISE),--noise $(NOISE)) $(if $(TRIALS),--trials $(TRIALS)) $(if $(OUT),--out $(OUT))

test:
	uv run pytest

lint:
	uv run pylint src tests scripts

clean:
	find . -name __pycache__ -not -path "./.venv/*" -exec rm -rf {} +
