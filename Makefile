.PHONY: setup lint test run docker-build docker-run clean

IMAGE_NAME ?= yubi-voice-guard

setup:
	uv sync --frozen

lint: setup
	uv run --no-sync ruff check src tests

test: setup
	uv run --no-sync pytest -v

run: setup
	uv run --no-sync pytest -v
	uv run --no-sync python -m voice_guard.cli

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build
	docker run --rm --network=none $(IMAGE_NAME)

clean:
	rm -rf .pytest_cache .ruff_cache .hypothesis artifacts/
	find src tests -type d -name __pycache__ -exec rm -rf {} +
