QWEN3 := variants/qwen3-0.6b-t4-ptx
PROMPT ?= The history of the computer is a story of
MAX_NEW ?= 128

.PHONY: help qwen3-t4-test qwen3-t4-run qwen3-t4-bench qwen3-t4-validate qwen3-t4-cubin download-qwen3 clean

help:
	@echo "silicon-llm"
	@echo "  make qwen3-t4-test       - kernel unit tests (needs GPU)"
	@echo "  make qwen3-t4-run        - generate with PROMPT=\"...\" MAX_NEW=128"
	@echo "  make qwen3-t4-bench      - batched prefill vs token loop"
	@echo "  make qwen3-t4-validate   - compare logits with HF"
	@echo "  make qwen3-t4-cubin      - rebuild qwen06_sm75.cubin"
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

download-qwen3:
	./scripts/download_qwen3_0.6b.sh

clean:
	rm -rf __pycache__ $(QWEN3)/__pycache__ $(QWEN3)/qwen06.ptx
