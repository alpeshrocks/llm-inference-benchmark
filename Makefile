.PHONY: setup lint format typecheck test check demo results report

UV ?= uv
OMP_ENV := OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4

setup:
	$(UV) sync

lint:
	$(UV) run ruff check .

format:
	$(UV) run ruff format --check .

typecheck:
	$(UV) run mypy src/

test:
	$(OMP_ENV) $(UV) run pytest

check: lint format typecheck test

demo:
	$(OMP_ENV) $(UV) run llm-bench demo

results:
	$(OMP_ENV) $(UV) run llm-bench results

report:
	$(OMP_ENV) $(UV) run llm-bench report
