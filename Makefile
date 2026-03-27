.PHONY: help build run download train predict test clean

IMAGE_NAME := text-classification-sklearn

help:
	@echo "Text Classification - Makefile Commands"
	@echo ""
	@echo "Docker Commands:"
	@echo "  make build        Build Docker image"
	@echo "  make run          Run container with help"
	@echo "  make download     Download training data (samples=100)"
	@echo "  make train        Train the model"
	@echo "  make predict      Run prediction (interactive)"
	@echo "  make test         Run smoke test"
	@echo "  make clean        Remove containers and images"
	@echo ""
	@echo "Local Commands:"
	@echo "  make local-install   Install dependencies locally"
	@echo "  make local-train     Train model locally"
	@echo "  make local-test      Run local smoke test"

build:
	docker build -t $(IMAGE_NAME):latest .

run:
	docker run --rm $(IMAGE_NAME):latest --help

download:
	docker run --rm -v $(PWD)/data:/app/data $(IMAGE_NAME):latest download --out /app/data --samples 100

train:
	docker run --rm -v $(PWD)/data:/app/data -v $(PWD)/model.pkl:/app/model.pkl $(IMAGE_NAME):latest train --data /app/data

predict:
	docker run -it --rm -v $(PWD)/model.pkl:/app/model.pkl $(IMAGE_NAME):latest predict

test:
	docker run --rm $(IMAGE_NAME):latest test

clean:
	docker rmi $(IMAGE_NAME):latest 2>/dev/null || true
	rm -f model.pkl 2>/dev/null || true

local-install:
	pip install -r requirements.txt

local-train:
	python lib/train.py --data data

local-test:
	python -c "from lib.data import download, get_languages_from_file; print('Import test passed')"
	python -c "from lib.train import prepare, create_model; print('Train import test passed')"
