PY ?= python3

.PHONY: setup generate disaggregate evaluate report test clean

setup:
	$(PY) -m pip install -r requirements.txt

generate:
	$(PY) src/generate_data.py

disaggregate:
	$(PY) src/disaggregate.py

evaluate:
	$(PY) src/evaluate.py

report:
	$(PY) examples/energy_report.py

test:
	$(PY) -m pytest tests/ -q

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
