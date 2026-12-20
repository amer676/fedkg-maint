PY ?= python
# Extra CLI flags, e.g.  make fedavg ARGS="--set fl.num_rounds=5 seed=1"
ARGS ?=

.PHONY: install data data-cmapss data-azure local central fedavg fedprox fedavg_dp azure explain test all results deliverables

install:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e . --no-deps

data:
	$(PY) scripts/download_data.py --dataset all

data-cmapss:
	$(PY) scripts/download_data.py --dataset cmapss

data-azure:
	$(PY) scripts/download_data.py --dataset azure

local:
	$(PY) -m fedkg.train_local --config configs/local.yaml $(ARGS)

central:
	$(PY) -m fedkg.train_centralized --config configs/centralized.yaml $(ARGS)

fedavg:
	$(PY) -m fedkg.fl.run_simulation --config configs/fedavg.yaml $(ARGS)

fedprox:
	$(PY) -m fedkg.fl.run_simulation --config configs/fedprox.yaml $(ARGS)

fedavg_dp:
	$(PY) -m fedkg.fl.run_simulation --config configs/fedavg_dp.yaml $(ARGS)

azure:
	$(PY) -m fedkg.fl.run_simulation --config configs/azure_fedavg.yaml $(ARGS)

explain:
	$(PY) -m fedkg.llm.explain --config configs/explain.yaml $(ARGS)

test:
	$(PY) -m pytest -q

all: local central fedavg fedprox fedavg_dp

# Every experiment x 3 seeds, then results/RESULTS.md + rounds.png (about 30 min on a laptop CPU)
results:
	PY=$(PY) bash scripts/run_all.sh

deliverables:  ## slides, report and discussion guide -> ../Deliverables (needs requirements-docs.txt)
	for s in figures build_slides build_report build_guide; do \
	  PYTHONPATH=scripts/deliverables $(PY) scripts/deliverables/$$s.py || exit 1; done
