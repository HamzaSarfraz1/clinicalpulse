# ClinicalPulse - Developer Makefile
#
# Assumes a POSIX-ish shell (Git Bash, WSL, macOS, Linux) since that's what
# provides `make` itself on Windows in the first place.

.PHONY: help setup run train stream test clean

PYTHON ?= python

# Detected from the venv's own layout rather than $(OS): some shells (e.g.
# MSYS2 make under Git Bash) don't reliably pass the Windows OS env var
# through to make, which would silently pick the wrong path.
ifneq ($(wildcard venv/Scripts/python.exe),)
VENV_BIN := venv/Scripts
else
VENV_BIN := venv/bin
endif

help:
	@echo "Targets:"
	@echo "  make setup  - create venv, install dependencies, seed .env"
	@echo "  make run    - start all Docker containers (docker compose up -d)"
	@echo "  make train  - run the ML training pipeline (python -m ml.train)"
	@echo "  make stream - start the Kafka producer and consumer"
	@echo "  make test   - run all tests (pytest tests/)"
	@echo "  make clean  - stop and remove all Docker containers"

setup:
	$(PYTHON) -m venv venv
	"$(VENV_BIN)/pip" install --upgrade pip
	"$(VENV_BIN)/pip" install -r requirements.txt
	@test -f .env || cp .env.example .env

run:
	docker compose up -d

train:
	"$(VENV_BIN)/python" -m ml.train

stream:
	"$(VENV_BIN)/python" -m streaming.producer & \
	"$(VENV_BIN)/python" -m streaming.consumer

test:
	"$(VENV_BIN)/python" -m pytest tests/ -v

clean:
	docker compose down
