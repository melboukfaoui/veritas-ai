PY ?= .venv/bin/python
export HF_HOME := $(CURDIR)/data/hf

.PHONY: install data train benchmark api test demo

install:
	python3 -m venv .venv && .venv/bin/pip install -e '.[ml,dev]'

data:  ## SciFact (~20 MB); SNLI/MultiNLI are pulled from the HF Hub on first use
	mkdir -p data/raw/scifact
	curl -sL https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz \
	  | tar -xz -C data/raw/scifact

train:  ## ~1 h on an Apple M-series GPU
	$(PY) -m veritas.models.train --tfidf --out models/tfidf.pkl
	$(PY) -m veritas.models.train --stage 1 --out models/nli-stage1
	$(PY) -m veritas.models.train --stage 2 --init models/nli-stage1 --out models/nli-stage2 \
	  --epochs 3 --lr 2e-5

benchmark:
	$(PY) benchmarks/run_retrieval.py
	$(PY) benchmarks/run_scifact.py --models tfidf=models/tfidf.pkl \
	  stage1=models/nli-stage1 stage2=models/nli-stage2
	$(PY) benchmarks/tune_agent.py --split val
	$(PY) benchmarks/tune_agent.py --split test
	$(PY) benchmarks/run_numeric.py --nli models/nli-stage2
	$(PY) benchmarks/make_report.py

api:
	$(PY) -m uvicorn veritas.api.main:app --port 8000

demo:
	$(PY) -m streamlit run demo/app.py

test:
	$(PY) -m pytest -q
