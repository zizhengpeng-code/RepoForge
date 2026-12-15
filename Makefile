.PHONY: setup build-base doctor verify profiles demo-rlvr demo-bench export snapshot review

PYTHON   ?= python3
IMAGE    ?= repototask-base:v1
PLATFORM ?= linux/amd64

setup:
	$(PYTHON) -m pip install -e .
	docker build --platform $(PLATFORM) -t $(IMAGE) .
	@echo "Setup complete! Run 'repototask init --provider openai' and 'repototask doctor'."

build-base:
	docker build --platform $(PLATFORM) -t $(IMAGE) .

doctor:
	$(PYTHON) -m repototask doctor

verify:
	$(PYTHON) -m repototask verify

profiles:
	$(PYTHON) -m repototask profiles

demo-rlvr:
	$(PYTHON) -m repototask mine python-poetry/poetry --profile data_factory_tiered --skip-eval --max-tasks 2

demo-bench:
	$(PYTHON) -m repototask mine python-poetry/poetry --profile general_tiered --max-tasks 2 --workers 2

export:
	@test -n "$(RUN_DIR)" || (echo "Usage: make export RUN_DIR=cs_auto_pipeline/runs/<run_id> [OUT=./harbor_tasks] [FORMAT=harbor]" && exit 2)
	$(PYTHON) -m repototask export --format $(or $(FORMAT),harbor) --run-dir "$(RUN_DIR)" --out "$(or $(OUT),./harbor_tasks)" --randomize-workspace

snapshot:
	@test -n "$(REPO_DIR)" || (echo "Usage: make snapshot REPO_DIR=/path/to/local/repo [BASE_REF=HEAD] [QUERY='...']" && exit 2)
	$(PYTHON) -m repototask snapshot "$(REPO_DIR)" --base-ref "$(or $(BASE_REF),HEAD)" --query "$(QUERY)"

review:
	@test -n "$(TASK_DIR)" || (echo "Usage: make review TASK_DIR=cs_auto_pipeline/runs/<run_id>/tasks/<task_id>" && exit 2)
	$(PYTHON) -m repototask review --task-dir "$(TASK_DIR)" --run-mechanical-gate
