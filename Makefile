# Author: Sandeep Belgavi
PY ?= python3
VENV ?= .venv

.PHONY: setup setup-cpu setup-gpu test test-java test-python lint probe l01-cpu l02-cpu l03-cpu l04-cpu

setup:
	$(PY) -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -e "python[dev,l01,l02]"

# Episode 4: a venv for LoRA on the CPU. Never installs CUDA wheels (torch comes from the CPU-only index).
setup-cpu:
	$(PY) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
	$(VENV)/bin/pip install -e "python[dev,l01,l02,l04]"

# Episode 4: a venv for QLoRA on an NVIDIA GPU. The default PyTorch wheels ship CUDA.
setup-gpu:
	$(PY) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install torch==2.14.1
	$(VENV)/bin/pip install -e "python[dev,l01,l02,l04,l04-gpu]"

test: test-java test-python

test-java:
	mvn -B -ntp -f java/pom.xml test

test-python:
	pytest -q python

lint:
	ruff check python

probe:
	mvn -B -ntp -q -f java/pom.xml compile exec:java -Dexec.mainClass=dev.belgavi.llm.HardwareProbe
	$(PY) -m belgavi_llm.hardware

# Episode 1 (tokens): the whole CPU path, Python then Java. Needs network once, for `fetch`.
l01-cpu:
	PYTHONPATH=python/src $(PY) -m belgavi_llm.l01_tokens.fetch
	PYTHONPATH=python/src $(PY) -m belgavi_llm.l01_tokens.compare
	mvn -B -ntp -q -f java/pom.xml compile exec:java -Dexec.mainClass=dev.belgavi.llm.l01.TokenCli -Dexec.args="compare data/cache/l01/tokenizers"

# Episode 2 (transformer): the toy model and the PyTorch check, Python then Java. CPU only.
l02-cpu:
	PYTHONPATH=python/src $(PY) -m belgavi_llm.l02_transformer.demo
	mvn -B -ntp -q -f java/pom.xml compile
	java -cp java/target/classes dev.belgavi.llm.l02.Lesson02Demo

# Episode 3 (data): build, clean, dedup and split the synthetic dataset, measure the leak, then the same in Java. CPU only.
l03-cpu:
	PYTHONPATH=python/src $(PY) -m belgavi_llm.l03_data.demo --out data/cache/l03
	mvn -B -ntp -q -f java/pom.xml compile exec:java -Dexec.mainClass=dev.belgavi.llm.l03.DatasetBuilder -Dexec.args="data/cache/l03/raw.jsonl data/cache/l03/java"

# Episode 4 (LoRA): lesson 3's raw cases, Java builds the training files, then LoRA on the offline tiny model. CPU only, no download.
l04-cpu:
	PYTHONPATH=python/src $(PY) -m belgavi_llm.l03_data.demo --out data/cache/l03
	mvn -B -ntp -q -f java/pom.xml compile exec:java -Dexec.mainClass=dev.belgavi.llm.l04.TrainingExport -Dexec.args="data/cache/l03/raw.jsonl data/cache/l04"
	PYTHONPATH=python/src $(PY) -m belgavi_llm.l04_lora.train_cpu --data-dir data/cache/l04 --out runs/l04-cpu
