.PHONY: install train run test docker

install:
	pip install -r requirements-dev.txt

train:
	python train.py

run:
	uvicorn app.main:app --reload

test:
	pytest -q

docker:
	docker build -t airline-ticket-intelligence .
	docker run -p 8000:8000 airline-ticket-intelligence
