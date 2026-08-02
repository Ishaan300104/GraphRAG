# syntax=docker/dockerfile:1

# --- Base image -------------------------------------------------------------
# Debian "slim" with Python 3.12 AND the uv package manager preinstalled,
# published by uv's authors (Astral). Saves us installing uv ourselves.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# --- Working directory ------------------------------------------------------
# Every command below runs here; our code will live at /app inside the container.
WORKDIR /app

# --- Install dependencies (cached layer) ------------------------------------
# Copy ONLY the dependency manifests first. Docker caches each build step as a
# "layer"; by copying these before the source code, the slow dependency install
# is re-run only when the manifests change, not on every code edit.
COPY pyproject.toml uv.lock* ./

# Create the virtualenv and install deps exactly as locked, skipping dev tools.
# --frozen uses uv.lock as-is (reproducible) -> run `uv sync` locally first to
# generate and commit uv.lock before building this image.
RUN uv sync --frozen --no-dev

# --- Copy the application code ----------------------------------------------
COPY . .

# --- Runtime configuration --------------------------------------------------
# Put the venv's executables first on PATH so `uvicorn`/`python` use our venv.
ENV PATH="/app/.venv/bin:$PATH"

# Document that the app listens on port 8000 (informational only).
EXPOSE 8000

# --- Start command ----------------------------------------------------------
# 0.0.0.0 = listen on all interfaces (required so the port is reachable from
# outside the container). "main:app" = the FastAPI app object in main.py.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
