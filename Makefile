IMAGE  ?= voiceguard:1.0.0
PY     ?= .venv/bin/python
CALLS  ?= 2000
DOCKER_RUN = docker run --rm --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/out:/app/out"

.PHONY: run build test test-docker run-local test-local install lock sample calibrate audit-sample clean

## ---- one-command evaluation (Docker) ---------------------------------------
run: build                       ## build image, then generate -> audit -> score -> bench -> report
	@mkdir -p out
	$(DOCKER_RUN) $(IMAGE) demo --calls $(CALLS) --out /app/out
	@echo "Report: out/report.html"

build:
	docker build -t $(IMAGE) .

test-docker: build               ## full test suite inside the pinned image
	docker run --rm --entrypoint python $(IMAGE) -m pytest -p no:cacheprovider

audit-sample: build              ## audit the committed sample (or: make audit-sample INPUT=path/to/events.jsonl)
	@mkdir -p out
	$(DOCKER_RUN) -v "$(abspath $(or $(INPUT),data/sample/events.jsonl)):/app/in.jsonl:ro" $(IMAGE) \
		audit --input /app/in.jsonl $(if $(INPUT),,--labels data/sample/labels.json) --out /app/out/audit

## ---- local (no Docker) ------------------------------------------------------
install:
	uv sync --frozen --python 3.12

run-local:
	PYTHONPATH=src $(PY) -m voiceguard demo --calls $(CALLS) --out out

test-local test:
	$(PY) -m pytest

calibrate:
	PYTHONPATH=src $(PY) -m voiceguard calibrate

sample:
	PYTHONPATH=src $(PY) -m voiceguard generate --calls 50 --seed 1 --chaos --out data/sample

lock:                            ## re-resolve and re-export the hash-locked requirements
	uv lock --python 3.12
	uv export --frozen --no-emit-project --format requirements-txt > requirements.lock

clean:
	rm -rf out .pytest_cache .hypothesis
