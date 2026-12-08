.PHONY: install dev chat test lint format evals docker

install:
	pip install -e ".[dev,sheets]"

dev:
	uvicorn receptionist.web.app:create_app --factory --reload --port 8000

chat:
	python -m receptionist.cli

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

format:
	ruff check --fix . && ruff format .

evals:
	python evals/run_evals.py

docker:
	docker compose up --build
