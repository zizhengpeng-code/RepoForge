.PHONY: setup build-base doctor verify profiles demo-rlvr demo-bench

PYTHON ?= python3
IMAGE  ?= repoforge-base:v1

setup:
	$(PYTHON) -m pip install -e . --no-build-isolation
	docker build -t $(IMAGE) .
	@echo "Setup complete! Run 'repoforge init --provider openai' and 'repoforge doctor'."

build-base:
	docker build -t $(IMAGE) .

doctor:
	$(PYTHON) -m repoforge doctor

verify:
	$(PYTHON) -m repoforge verify

profiles:
	$(PYTHON) -m repoforge profiles

demo-rlvr:
	$(PYTHON) -m repoforge mine python-poetry/poetry --profile data_factory_tiered --skip-eval --max-tasks 2

demo-bench:
	$(PYTHON) -m repoforge mine python-poetry/poetry --profile general_tiered --max-tasks 2 --workers 2
