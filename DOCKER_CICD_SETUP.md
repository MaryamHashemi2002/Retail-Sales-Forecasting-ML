# Docker and CI/CD setup

## Important: model file

The API expects `models/sales_model.joblib`. The model is deliberately not copied into the Docker image and should not normally be committed to GitHub. The Compose file mounts your local `models/` folder into the container.

Train the model first:

```bash
python src/train.py
```

Confirm that `models/sales_model.joblib` exists.

## Run locally with Docker Compose

Install Docker Desktop, start it, then run these commands from the repository root:

```bash
docker compose up --build
```

Open:

- http://localhost:8000/
- http://localhost:8000/health
- http://localhost:8000/docs

Stop the container with Ctrl+C, then:

```bash
docker compose down
```

## CI/CD setup

1. Add `.github/workflows/ci-cd.yml` to your repository.
2. Add `pytest>=8.0` to `requirements.txt` (already included in the supplied updated file).
3. Commit and push to the `main` branch.
4. Open GitHub → repository → Actions.
5. The workflow runs tests and builds the Docker image.
6. On pushes to `main`, it publishes the image to GitHub Container Registry (GHCR), provided the workflow has package-write permission.

The image tags are `latest` and the commit SHA.

## What this pipeline does not do

This is CI plus container-image delivery. It does not automatically deploy the API to a public cloud server. A deployment target and a secure way to provide the trained model file are needed for that next step.

## Security and repository hygiene

- Do not commit `.venv/`, raw data, processed data, API keys, or credentials.
- Keep `models/sales_model.joblib` out of Git unless you deliberately decide to version a small model artifact.
- The API container needs the trained model mounted at `/app/models/sales_model.joblib`.
