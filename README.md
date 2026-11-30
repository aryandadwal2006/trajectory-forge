# TrajectoryForge

A small pipeline for storing agent trajectories, validating and deduplicating them, and publishing versioned training datasets.

## Stack

Python, FastAPI, PyTorch, Pandas, PostgreSQL, Ray, Docker.

## Run

```bash
docker compose up --build
```

The API is available at `http://localhost:8000`. Open `/docs` for the endpoint schema.

Set `DATABASE_URL` to a PostgreSQL connection string when running outside Docker.

## API

- `POST /trajectories` stores a trajectory and its discounted returns.
- `POST /datasets` curates stored trajectories into a versioned dataset.
- `GET /datasets/{version}` returns the dataset records and metadata.
- `GET /health` checks the service and database connection.
