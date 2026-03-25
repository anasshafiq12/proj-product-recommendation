# ============================================================
#  Makefile — Developer shortcuts
# ============================================================
.PHONY: help build up down logs test lint migrate shell

COMPOSE=docker compose
PYTHON=python

help:
	@echo ""
	@echo "  Vector-Based Product Recommendation Service"
	@echo "  ──────────────────────────────────────────────"
	@echo "  make build       Build Docker images"
	@echo "  make up          Start all services"
	@echo "  make down        Stop and remove containers"
	@echo "  make logs        Tail all service logs"
	@echo "  make logs-api    Tail FastAPI logs"
	@echo "  make logs-worker Tail Celery worker logs"
	@echo "  make test        Run pytest suite"
	@echo "  make lint        Run ruff linter"
	@echo "  make migrate     Run Alembic migrations (head)"
	@echo "  make shell       Open bash inside api container"
	@echo "  make ingest-demo POST demo products to batch endpoint"
	@echo ""

build:
	$(COMPOSE) build

up:
	cp -n .env.example .env 2>/dev/null || true
	$(COMPOSE) up -d
	@echo ""
	@echo "  ✅  Services started:"
	@echo "      API:     http://localhost:8000/docs"
	@echo "      Metrics: http://localhost:8000/api/v1/metrics"
	@echo "      Flower:  http://localhost:5555"
	@echo "      Qdrant:  http://localhost:6333/dashboard"
	@echo ""

down:
	$(COMPOSE) down -v

logs:
	$(COMPOSE) logs -f

logs-api:
	$(COMPOSE) logs -f api

logs-worker:
	$(COMPOSE) logs -f celery_worker

test:
	$(PYTHON) -m pytest tests/ -v --tb=short

lint:
	ruff check app/ tests/
	ruff format --check app/ tests/

migrate:
	alembic upgrade head

shell:
	$(COMPOSE) exec api bash

ingest-demo:
	@echo "Posting demo product batch..."
	curl -s -X POST http://localhost:8000/api/v1/products/batch \
	  -H "Content-Type: application/json" \
	  -d '{ \
	    "products": [ \
	      {"sku":"DEMO-001","name":"Wireless Noise-Cancelling Headphones","description":"Premium over-ear headphones with active noise cancellation, 40-hour battery, and custom EQ via companion app.","category":"Audio","price":349.99,"profit_margin":0.35,"in_stock":true}, \
	      {"sku":"DEMO-002","name":"Mechanical Gaming Keyboard","description":"TKL layout mechanical keyboard with Cherry MX Red switches, RGB backlighting, and detachable USB-C cable.","category":"Peripherals","price":129.99,"profit_margin":0.28,"in_stock":true}, \
	      {"sku":"DEMO-003","name":"Ergonomic Office Chair","description":"Fully adjustable mesh office chair with lumbar support, 4D armrests, and breathable back panel for all-day comfort.","category":"Furniture","price":599.00,"profit_margin":0.42,"in_stock":false} \
	    ], \
	    "overwrite_existing": true \
	  }' | python -m json.tool
