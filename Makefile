.PHONY: help build run train predict download test clean lint docker-build docker-run docker-train docker-predict

IMAGE_NAME := text-classification-sklearn
IMAGE_TAG := latest
DATA_DIR := data

help:
	@echo "Available targets:"
	@echo "  build          - Build Docker image"
	@echo "  download       - Download training data (Docker)"
	@echo "  train          - Run training in Docker"
	@echo "  predict        - Run interactive prediction in Docker"
	@echo "  test           - Run smoke tests"
	@echo "  lint           - Run Python linting"
	@echo "  clean          - Remove generated files and containers"
	@echo "  docker-build   - Alias for build"
	@echo "  docker-run     - Run default training in container"

build:
	docker build -t $(IMAGE_NAME):$(IMAGE_TAG) .

docker-build: build

docker-run:
	docker run --rm \
		-v $(PWD)/$(DATA_DIR):/app/$(DATA_DIR) \
		-v $(PWD)/model.pkl:/app/model.pkl \
		$(IMAGE_NAME):$(IMAGE_TAG)

download:
	docker run --rm \
		-v $(PWD)/$(DATA_DIR):/app/$(DATA_DIR) \
		-v $(PWD)/iso-639-1.csv:/app/iso-639-1.csv:ro \
		$(IMAGE_NAME):$(IMAGE_TAG) \
		python lib/data.py --out $(DATA_DIR) --file iso-639-1.csv --samples 50

train:
	docker run --rm \
		-v $(PWD)/$(DATA_DIR):/app/$(DATA_DIR) \
		-v $(PWD)/model.pkl:/app/model.pkl \
		$(IMAGE_NAME):$(IMAGE_TAG) \
		python lib/train.py --data $(DATA_DIR)

docker-train: train

predict:
	docker run --rm -it \
		-v $(PWD)/model.pkl:/app/model.pkl:ro \
		$(IMAGE_NAME):$(IMAGE_TAG) \
		python lib/predict.py

docker-predict: predict

test:
	@echo "Running smoke tests..."
	@mkdir -p $(DATA_DIR)/en $(DATA_DIR)/de
	@echo "Sample English text for testing." > $(DATA_DIR)/en/test.txt
	@echo "Beispiel deutscher Text zum Testen." > $(DATA_DIR)/de/test.txt
	@docker run --rm \
		-v $(PWD)/$(DATA_DIR):/app/$(DATA_DIR) \
		-v $(PWD)/model.pkl:/app/model.pkl \
		$(IMAGE_NAME):$(IMAGE_TAG) \
		python lib/train.py --data $(DATA_DIR)
	@if [ -f model.pkl ]; then \
		echo "✓ Smoke test passed - model.pkl created"; \
	else \
		echo "✗ Smoke test failed"; \
		exit 1; \
	fi

lint:
	@which flake8 > /dev/null || pip install flake8
	flake8 lib/ --count --select=E9,F63,F7,F82 --show-source --statistics
	flake8 lib/ --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics

clean:
	@echo "Cleaning up..."
	@docker rmi $(IMAGE_NAME):$(IMAGE_TAG) 2>/dev/null || true
	@docker container prune -f 2>/dev/null || true
	@rm -f model.pkl
	@echo "✓ Cleanup complete"

clean-data:
	@echo "Removing training data..."
	@rm -rf $(DATA_DIR)/*
	@echo "✓ Data cleaned"
