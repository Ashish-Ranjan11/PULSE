.PHONY: run test benchmark

run:
	python pulse.py

test:
	python -m unittest discover -s tests -v

benchmark:
	python scripts/run_benchmarks.py
