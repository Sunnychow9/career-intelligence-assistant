.PHONY: dev-backend dev-frontend test lint docker

dev-backend:      ## FastAPI on :8000 with auto-reload
	cd backend && uvicorn app.main:app --reload --port 8000

dev-frontend:     ## Vite on :5173, proxies /api to :8000
	cd frontend && npm run dev

test:
	cd backend && pytest
	cd frontend && npm test

lint:
	cd backend && ruff check . && ruff format --check .
	cd frontend && npx tsc -b

docker:
	docker compose up --build
