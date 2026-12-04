PYTHON ?= python3
VARIANT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
REPO_ROOT := $(abspath $(VARIANT)/../..)
MODEL_DIR ?= $(REPO_ROOT)/models/qwen3-0.6b-bf16
CACHE_DIR ?= $(REPO_ROOT)/models/qwen3-0.6b-q8-t4
PROMPT ?= The history of the computer is a story of
MAX_NEW ?= 128

export QWEN06_MODEL_DIR := $(MODEL_DIR)
export QWEN06_CACHE_DIR := $(CACHE_DIR)

.PHONY: help test cubin run bench validate download clean

help:
	@echo "qwen3-0.6b-t4-ptx (silicon-llm variant)"
	@echo "  make download   - download Qwen/Qwen3-0.6B into $(MODEL_DIR)"
	@echo "  make test       - run PTX kernel unit tests (needs the GPU)"
	@echo "  make run        - generate with PROMPT=\"...\" MAX_NEW=128"
	@echo "  make bench      - batched prefill vs token loop"
	@echo "  make validate   - compare logits with HF"
	@echo "  make cubin      - rebuild qwen06_sm75.cubin (needs ptxas)"
	@echo "  make clean      - remove generated files"

test:
	cd $(VARIANT) && $(PYTHON) test_t4ptx.py

cubin:
	cd $(VARIANT) && ./build_cubin.sh

run:
	cd $(VARIANT) && $(PYTHON) t4_qwen06.py --prompt "$(PROMPT)" --max-new $(MAX_NEW)

bench:
	cd $(VARIANT) && $(PYTHON) bench_prefill.py

validate:
	cd $(VARIANT) && $(PYTHON) t4_qwen06.py --prompt "The capital of France is" --max-new 1 --validate

download:
	$(REPO_ROOT)/scripts/download_qwen3_0.6b.sh "$(MODEL_DIR)"

clean:
	rm -rf $(VARIANT)/__pycache__ $(VARIANT)/qwen06.ptx
