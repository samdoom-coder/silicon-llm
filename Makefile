PYTHON ?= python3
MODEL_DIR ?= models/qwen3-0.6b-bf16
CACHE_DIR ?= models/qwen3-0.6b-q8-t4
PROMPT ?= The history of the computer is a story of
MAX_NEW ?= 128

export QWEN06_MODEL_DIR := $(MODEL_DIR)
export QWEN06_CACHE_DIR := $(CACHE_DIR)

.PHONY: help test cubin run bench validate download clean

help:
	@echo "qwen3-t4-ptx"
	@echo "  make download   - download Qwen/Qwen3-0.6B into $(MODEL_DIR)"
	@echo "  make test       - run PTX kernel unit tests (needs the GPU)"
	@echo "  make run        - generate with PROMPT=\"...\" MAX_NEW=128"
	@echo "  make bench      - batched prefill vs token loop"
	@echo "  make validate   - compare logits with HF"
	@echo "  make cubin      - rebuild qwen06_sm75.cubin (needs ptxas)"
	@echo "  make clean      - remove generated files"

test:
	$(PYTHON) test_t4ptx.py

cubin:
	./build_cubin.sh

run:
	$(PYTHON) t4_qwen06.py --prompt "$(PROMPT)" --max-new $(MAX_NEW)

bench:
	$(PYTHON) bench_prefill.py

validate:
	$(PYTHON) t4_qwen06.py --prompt "The capital of France is" --max-new 1 --validate

download:
	./scripts/download_model.sh "$(MODEL_DIR)"

clean:
	rm -rf __pycache__ qwen06.ptx
