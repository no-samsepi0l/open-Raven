.PHONY: install-backend install-frontend install dev backend frontend test-cli test

PYTHON ?= backend/.venv/bin/python
UVICORN ?= backend/.venv/bin/uvicorn

install-backend:
	python3 -m venv backend/.venv
	backend/.venv/bin/pip install --upgrade pip
	backend/.venv/bin/pip install -r backend/requirements.txt

install-frontend:
	cd frontend && npm install

install: install-backend install-frontend

backend:
	$(UVICORN) backend.main:app --host 127.0.0.1 --port 8000 --reload

frontend:
	cd frontend && npm run dev

dev:
	./dev.sh

test:
	$(PYTHON) -m pytest backend/tests -v

test-cli:
	@if [ -z "$(IMG)" ]; then echo "Usage: make test-cli IMG=/chemin/vers/image.jpg"; exit 1; fi
	$(PYTHON) backend/cli_test.py "$(IMG)"
