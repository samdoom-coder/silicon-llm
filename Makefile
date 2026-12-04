QWEN3 := variants/qwen3-0.6b-t4-ptx
QWEN35 := variants/qwen3.5-4b-t4-ptx
MODEL35_DIR ?= $(CURDIR)/models/qwen3.5-4b
CACHE35_DIR ?= $(CURDIR)/models/qwen3.5-4b-q8-t4
PROMPT ?= The history of the computer is a story of
MAX_NEW ?= 128

.PHONY: help qwen3-t4-test qwen3-t4-run qwen3-t4-bench qwen3-t4-validate qwen3-t4-cubin qwen35-test qwen35-run qwen35-cubin download-qwen35 clean

help:
	@echo "silicon-llm"
	@echo "  make qwen3-t4-test       - kernel unit tests (needs GPU)"
	@echo "  make qwen3-t4-run        - generate with PROMPT=\"...\" MAX_NEW=128"
	@echo "  make qwen3-t4-bench      - batched prefill vs token loop"
	@echo "  make qwen3-t4-validate   - compare logits with HF"
	@echo "  make qwen3-t4-cubin      - rebuild qwen06_sm75.cubin"
	@echo "  make qwen35-test         - Qwen3.5-4B PTX kernel tests"
	@echo "  make qwen35-run          - Qwen3.5-4B text-only generation"
	@echo "  make qwen35-cubin        - rebuild qwen35_sm75.cubin"
	@echo "  make download-qwen35     - download Qwen/Qwen3.5-4B"
	@echo "  make download-qwen3      - download Qwen/Qwen3-0.6B"
	@echo "  make clean               - remove generated files"

qwen3-t4-test:
	$(MAKE) -C $(QWEN3) test

qwen3-t4-run:
	$(MAKE) -C $(QWEN3) run PROMPT="$(PROMPT)" MAX_NEW=$(MAX_NEW)

qwen3-t4-bench:
	$(MAKE) -C $(QWEN3) bench

qwen3-t4-validate:
	$(MAKE) -C $(QWEN3) validate

qwen3-t4-cubin:
	$(MAKE) -C $(QWEN3) cubin

qwen35-test:
	cd $(QWEN35) && python3 test_qwen35_ptx.py

qwen35-run:
	cd $(QWEN35) && QWEN35_MODEL_DIR="$(MODEL35_DIR)" QWEN35_CACHE_DIR="$(CACHE35_DIR)" \
		python3 run_qwen35.py --prompt "$(PROMPT)" --max-new $(MAX_NEW)

qwen35-cubin:
	cd $(QWEN35) && ./build_cubin.sh

download-qwen35:
	$(QWEN35)/scripts/download_model.sh "$(MODEL35_DIR)"

download-qwen3:
	./scripts/download_qwen3_0.6b.sh

clean:
	rm -rf __pycache__ $(QWEN3)/__pycache__ $(QWEN3)/qwen06.ptx
	rm -rf $(QWEN35)/__pycache__ $(QWEN35)/qwen35.ptx
