VENV ?= .venv
PYTHON := $(abspath $(VENV))/bin/python

.PHONY: setup build test api dashboard deliverables

setup:
	python3 -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

build:
	$(PYTHON) scripts/build_all.py

deliverables:
	$(PYTHON) scripts/generate_figures_and_deliverables.py

test:
	$(PYTHON) -m pytest -v --cov=sentinel --cov=api --disable-warnings

api:
	$(PYTHON) -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000

dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py
