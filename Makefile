ifeq ($(OS),Windows_NT)
PYTHON ?= $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,python)
else
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
endif

.PHONY: demo-web
demo-web:
	$(PYTHON) web/scripts/demo_web.py
