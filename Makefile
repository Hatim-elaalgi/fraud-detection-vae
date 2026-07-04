.PHONY: setup install install-dev format lint test clean data-kaggle data-paysim data-ieee data-all eda-all dashboard notebook

VENV := .venv
PYTHON := $(VENV)/Scripts/python.exe

setup:
	python -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip

install:
	$(PYTHON) -m pip install -r requirements.txt

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt

format:
	$(PYTHON) -m black src tests
	$(PYTHON) -m ruff check --fix src tests

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m mypy src

test:
	$(PYTHON) -m pytest

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage

data-kaggle:
	$(PYTHON) -m src.data.download_kaggle_ccf

data-ieee:
	$(PYTHON) -m src.data.download_ieee

data-paysim:
	$(PYTHON) -m src.data.download_paysim

data-all:
	$(PYTHON) -m src.data.download_all

eda-all:
	$(PYTHON) -m jupyter nbconvert --to notebook --execute notebooks/*.ipynb

dashboard:
	$(PYTHON) -m streamlit run src/dashboard/app.py

notebook:
	$(PYTHON) -m jupyter notebook notebooks/
