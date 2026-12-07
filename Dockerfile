# syntax=docker/dockerfile:1
#
# SAD-Lite service image.
#
# Adapted from deploy-kit/Dockerfile. Same design (two stages, dependencies
# before source, non-root user, exec-form CMD). Changed to fit YOUR repository:
# flat scripts instead of a sadlite/ package, your real pipeline commands,
# Python 3.13 (the version your README says the pinned packages were tested
# on), and the ground-truth labels deleted from the image.
#
#   docker build -t sad-lite .
#   docker run --rm -p 8080:8080 sad-lite
#   curl localhost:8080/readyz

# ---------------------------------------------------------------------------
# STAGE 1: build. Has pip; none of its leftovers reach the final image.
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS builder

WORKDIR /build

# Dependency manifest first, alone. Docker reuses a cached layer until an
# input changes, and invalidates every layer after it. With this order, an
# edit to a .py file does not reinstall pandas; only a change to
# requirements.txt does.
COPY requirements.txt .

RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
 && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# STAGE 2: runtime. A clean base plus the finished virtualenv and your code.
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS runtime

# An unprivileged user. If the process is ever compromised, it is not root.
RUN useradd --create-home --uid 10001 appuser

WORKDIR /app
RUN chown appuser:appuser /app

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# PYTHONUNBUFFERED=1: without it Python holds stdout in a buffer, so log
# lines reach the platform late, or never if the process is killed.

# Source last: it changes on every commit.
COPY --chown=appuser:appuser *.py ./
COPY --chown=appuser:appuser config/ ./config/
COPY --chown=appuser:appuser service/ ./service/

USER appuser

# Run the pipeline at build time so the image starts fast and needs nothing
# from outside. In a real system the scores would come from a database or
# object store at runtime; baking data into an image is a demo shortcut, and
# saying so is part of the answer.
#
# Truth labels are removed: only evaluate.py may read them, and evaluation is
# not part of the service.
RUN python generate_users.py --seed 42 \
 && python features.py \
 && python score_rules.py \
 && python score_model.py --seed 42 \
 && rm -rf data/truth

# EXPOSE documents the port; it does not publish it. The real port comes from
# the PORT environment variable, which Render sets (default 10000).
EXPOSE 8080
ENV PORT=8080

# Lets `docker ps` show healthy/unhealthy locally. Render uses its own check.
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request,os,sys; sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/readyz').status==200 else 1)"

# Exec form: python is PID 1 and receives SIGTERM directly. Shell form would
# put /bin/sh in front, which does not forward the signal.
CMD ["python", "service/api.py"]
