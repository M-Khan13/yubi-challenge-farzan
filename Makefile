PY ?= .venv/bin/python

.PHONY: install test clean

install:
	uv sync --frozen --python 3.12

test:
	$(PY) -m pytest

clean:
	rm -rf out .pytest_cache .hypothesis
