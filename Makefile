.PHONY: install test lint serve eval example clean

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests

serve:
	uvicorn hybrid_rag.api:app --reload

eval:
	hybrid-rag eval --corpus data/sample_corpus.jsonl --dataset data/eval_dataset.json --out report.json

example:
	python examples/quickstart.py

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache report.json
	find . -type d -name __pycache__ -exec rm -rf {} +
