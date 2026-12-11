# Backend API

Minimal TypeScript and Express backend scaffold organized by feature module. Each module keeps its routes, controllers, services, and models in separate folders.

## Structure

- `src/modules/<module>/routes` — endpoint definitions
- `src/modules/<module>/controllers` — HTTP request and response handling
- `src/modules/<module>/services` — application and business logic
- `src/modules/<module>/models` — persistence models and data access
- `src/integrations`, `src/jobs`, `src/queues`, and `src/workers` — reserved infrastructure folders

The only active endpoint is `GET /api/health`. Feature modules are intentionally empty scaffolding.

## Run locally

From this directory, run `npm install` and then `npm run dev`. The API listens on port 3000 by default; set `PORT` to override it.
