PYTHON = python3
VENV = venv
VENV_PYTHON = $(VENV)/bin/python
PIP = $(VENV_PYTHON) -m pip

MAIN = run_fractal_U_net_demo.py

all: run

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install -r requirements.txt

install:
	$(PIP) install -r requirements.txt

run:
	$(VENV_PYTHON) $(MAIN)
	open -a Preview outputs/*.png

clean:
	rm -rf outputs/*

reset: clean
	rm -rf $(VENV)
