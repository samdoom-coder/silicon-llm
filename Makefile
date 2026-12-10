QWEN3 := variants/qwen3-0.6b-t4-ptx
QWEN17 := variants/qwen3-1.7b-t4-ptx
QWEN34 := variants/qwen3-4b-instruct-t4-ptx
QWEN38 := variants/qwen3-8b-gguf-t4-ptx
QWEN35 := variants/qwen3.5-4b-t4-ptx
SMOL := variants/smollm3-3b-t4-ptx
MISTRAL := variants/mistral-7b-t4-ptx
MODEL17_DIR ?= $(CURDIR)/models/qwen3-1.7b
CACHE17_DIR ?= $(CURDIR)/models/qwen3-1.7b-q8-t4
MODEL34_DIR ?= $(CURDIR)/models/qwen3-4b-instruct-2507
CACHE34_DIR ?= $(CURDIR)/models/qwen3-4b-q8-t4
MODEL38_DIR ?= $(CURDIR)/models/qwen3-8b-gguf
CACHE38_DIR ?= $(CURDIR)/models/qwen3-8b-q8-t4
MODEL35_DIR ?= $(CURDIR)/models/qwen3.5-4b
CACHE35_DIR ?= $(CURDIR)/models/qwen3.5-4b-q8-t4
MODEL_SMOL_DIR ?= $(CURDIR)/models/smollm3-3b
CACHE_SMOL_DIR ?= $(CURDIR)/models/smollm3-3b-q8-t4
MODEL_MISTRAL_DIR ?= $(CURDIR)/models/mistral-7b-instruct-v0.3
CACHE_MISTRAL_DIR ?= $(CURDIR)/models/mistral-7b-q8-t4
PROMPT ?= The history of the computer is a story of
MAX_NEW ?= 128

.PHONY: help qwen3-t4-test qwen3-t4-run qwen3-t4-bench qwen3-t4-validate qwen3-t4-cubin qwen17-test qwen17-run qwen17-cubin download-qwen17 qwen34-test qwen34-run qwen34-cubin download-qwen34 qwen38-test qwen38-run qwen38-cubin download-qwen38 qwen35-test qwen35-run qwen35-cubin download-qwen35 smollm3-test smollm3-run smollm3-cubin download-smollm3 mistral-test mistral-run mistral-cubin download-mistral clean

help:
	@echo "silicon-llm"
	@echo "  make qwen3-t4-test       - kernel unit tests (needs GPU)"
	@echo "  make qwen3-t4-run        - generate with PROMPT=\"...\" MAX_NEW=128"
	@echo "  make qwen3-t4-bench      - batched prefill vs token loop"
	@echo "  make qwen3-t4-validate   - compare logits with HF"
	@echo "  make qwen3-t4-cubin      - rebuild qwen06_sm75.cubin"
	@echo "  make qwen17-test         - Qwen3-1.7B PTX kernel tests"
	@echo "  make qwen17-run          - Qwen3-1.7B chat"
	@echo "  make qwen17-cubin        - rebuild qwen17_sm75.cubin"
	@echo "  make download-qwen17     - download Qwen/Qwen3-1.7B"
	@echo "  make qwen34-test         - Qwen3-4B PTX kernel tests"
	@echo "  make qwen34-run          - Qwen3-4B instruct chat"
	@echo "  make qwen34-cubin        - rebuild qwen34_sm75.cubin"
	@echo "  make download-qwen34     - download Qwen/Qwen3-4B-Instruct-2507"
	@echo "  make qwen38-test         - Qwen3-8B GGUF PTX kernel tests"
	@echo "  make qwen38-run          - Qwen3-8B GGUF chat"
	@echo "  make qwen38-cubin        - rebuild qwen38_sm75.cubin"
	@echo "  make download-qwen38     - download Qwen3-8B Q8_0 GGUF"
	@echo "  make qwen35-test         - Qwen3.5-4B PTX kernel tests"
	@echo "  make qwen35-run          - Qwen3.5-4B text-only generation"
	@echo "  make qwen35-cubin        - rebuild qwen35_sm75.cubin"
	@echo "  make download-qwen35     - download Qwen/Qwen3.5-4B"
	@echo "  make smollm3-test        - SmolLM3-3B PTX kernel tests"
	@echo "  make smollm3-run         - SmolLM3-3B generation"
	@echo "  make smollm3-cubin       - rebuild smollm3_sm75.cubin"
	@echo "  make download-smollm3    - download HuggingFaceTB/SmolLM3-3B"
	@echo "  make mistral-test        - Mistral-7B PTX kernel tests"
	@echo "  make mistral-run         - Mistral-7B instruct chat"
	@echo "  make mistral-cubin       - rebuild mistral_sm75.cubin"
	@echo "  make download-mistral    - download mistralai/Mistral-7B-Instruct-v0.3"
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

qwen17-test:
	cd $(QWEN17) && python3 test_qwen17_ptx.py

qwen17-run:
	cd $(QWEN17) && QWEN17_MODEL_DIR="$(MODEL17_DIR)" QWEN17_CACHE_DIR="$(CACHE17_DIR)" \
		python3 run_qwen17.py --prompt "$(PROMPT)" --max-new $(MAX_NEW) --no-think

qwen17-cubin:
	cd $(QWEN17) && ./build_cubin.sh

download-qwen17:
	$(QWEN17)/scripts/download_model.sh "$(MODEL17_DIR)"

qwen34-test:
	cd $(QWEN34) && python3 test_qwen34_ptx.py

qwen34-run:
	cd $(QWEN34) && QWEN34_MODEL_DIR="$(MODEL34_DIR)" QWEN34_CACHE_DIR="$(CACHE34_DIR)" \
		python3 run_qwen34.py --prompt "$(PROMPT)" --max-new $(MAX_NEW)

qwen34-cubin:
	cd $(QWEN34) && ./build_cubin.sh

download-qwen34:
	$(QWEN34)/scripts/download_model.sh "$(MODEL34_DIR)"

qwen38-test:
	cd $(QWEN38) && python3 test_qwen38_ptx.py

qwen38-run:
	cd $(QWEN38) && QWEN38_MODEL_DIR="$(MODEL38_DIR)" QWEN38_CACHE_DIR="$(CACHE38_DIR)" \
		python3 run_qwen38.py --prompt "$(PROMPT)" --max-new $(MAX_NEW) --no-think

qwen38-cubin:
	cd $(QWEN38) && ./build_cubin.sh

download-qwen38:
	$(QWEN38)/scripts/download_model.sh "$(MODEL38_DIR)"

qwen35-test:
	cd $(QWEN35) && python3 test_qwen35_ptx.py

qwen35-run:
	cd $(QWEN35) && QWEN35_MODEL_DIR="$(MODEL35_DIR)" QWEN35_CACHE_DIR="$(CACHE35_DIR)" \
		python3 run_qwen35.py --prompt "$(PROMPT)" --max-new $(MAX_NEW)

qwen35-cubin:
	cd $(QWEN35) && ./build_cubin.sh

download-qwen35:
	$(QWEN35)/scripts/download_model.sh "$(MODEL35_DIR)"

smollm3-test:
	cd $(SMOL) && python3 test_smollm3_ptx.py

smollm3-run:
	cd $(SMOL) && SMOLLM3_MODEL_DIR="$(MODEL_SMOL_DIR)" SMOLLM3_CACHE_DIR="$(CACHE_SMOL_DIR)" \
		python3 run_smollm3.py --prompt "$(PROMPT)" --max-new $(MAX_NEW)

smollm3-cubin:
	cd $(SMOL) && ./build_cubin.sh

download-smollm3:
	$(SMOL)/scripts/download_model.sh "$(MODEL_SMOL_DIR)"

mistral-test:
	cd $(MISTRAL) && python3 test_mistral_ptx.py

mistral-run:
	cd $(MISTRAL) && MISTRAL_MODEL_DIR="$(MODEL_MISTRAL_DIR)" MISTRAL_CACHE_DIR="$(CACHE_MISTRAL_DIR)" \
		python3 run_mistral.py --prompt "$(PROMPT)" --max-new $(MAX_NEW)

mistral-cubin:
	cd $(MISTRAL) && ./build_cubin.sh

download-mistral:
	$(MISTRAL)/scripts/download_model.sh "$(MODEL_MISTRAL_DIR)"

download-qwen3:
	./scripts/download_qwen3_0.6b.sh

clean:
	rm -rf __pycache__ $(QWEN3)/__pycache__ $(QWEN3)/qwen06.ptx
	rm -rf $(QWEN17)/__pycache__ $(QWEN17)/qwen17.ptx
	rm -rf $(QWEN34)/__pycache__ $(QWEN34)/qwen34.ptx
	rm -rf $(QWEN38)/__pycache__ $(QWEN38)/qwen38.ptx
	rm -rf $(QWEN35)/__pycache__ $(QWEN35)/qwen35.ptx
	rm -rf $(SMOL)/__pycache__ $(SMOL)/smollm3.ptx
	rm -rf $(MISTRAL)/__pycache__ $(MISTRAL)/mistral.ptx
