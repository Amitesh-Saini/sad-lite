[![CI](https://github.com/Amitesh-Saini/sad-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/Amitesh-Saini/sad-lite/actions/workflows/ci.yml)

# SAD-Lite

Suspicious-activity detection and triage for a simulated cloud-gaming service. It covers rule and Isolation Forest scoring with provenance-checked stages, account investigation, evidence-backed enforcement, game-level anomaly monitoring, and a deterministic agent workflow that prepares reviewable configuration changes on local Git branches.

All data is synthetic, produced by `generate_users.py`. No real users, games, or services are involved, and nothing here acts on a real system.

## Requirements

- Python 3.11 or newer (tested on 3.13)
- Git

## Installation

```bash
git clone https://github.com/Amitesh-Saini/sad-lite.git
cd sad-lite
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run `source .venv/bin/activate` in each new terminal.

## Running

Run the whole pipeline:

```bash
./run_all.sh                    # generate, score, evaluate, investigate, preview, monitor, agent preview
./run_all.sh --proposal-demo    # also create a real disarm branch in a disposable Git workspace
./run_all.sh --test             # run the test suite first
./run_all.sh --replace          # needed when results from a previous run exist
./run_all.sh --help
```

Or run each stage yourself, in this order:

```bash
python generate_users.py --seed 42
python features.py
python score_rules.py
python score_model.py --seed 42
python evaluate.py
python investigate.py --user-id <user_id>
python enforce.py ban --report reports/cases/<case>.json --user-id <user_id> \
    --reason <CODE> --reviewer "<name>" --notes "<why>"          # dry run unless --apply
python disarm_watch.py scan
python disarm_watch.py propose --report reports/disarm/<scan>/alerts.json --alert-id <alert>
python agent_sim.py run --dry-run
python agent_sim.py injection-demo
```

## Tests

```bash
python -m pytest tests/ -q
```

## Outputs

Generated stages go to `data/`, reports to `reports/`, and enforcement records to `enforcement/`. All three are ignored by Git.

## Deployment

Live demo: <https://sad-lite.onrender.com> (Render free tier: the first request after about 15 idle minutes can take up to a minute while the service starts).

`service/api.py` is a small standard-library HTTP service over the pipeline's verified outputs:

| Endpoint | Try it | Purpose |
|---|---|---|
| `GET /api/users/<user_id>` | [user_00777](https://sad-lite.onrender.com/api/users/user_00777) | One account: both scores, rule evidence and caveats, selected features |
| `GET /api/users/top?n=10&by=rules` | [top 10 by rules](https://sad-lite.onrender.com/api/users/top?n=10&by=rules) | Top accounts by rule score |
| `GET /api/users/top?n=10&by=model` | [top 10 by model](https://sad-lite.onrender.com/api/users/top?n=10&by=model) | Top accounts by Isolation Forest anomaly score |
| `GET /readyz` | [readyz](https://sad-lite.onrender.com/readyz) | Readiness: the `rules`, `model` and `features` stages loaded and every file matched its manifest hash |
| `GET /healthz` | [healthz](https://sad-lite.onrender.com/healthz) | Liveness: the process is up |
| `GET /` | [index](https://sad-lite.onrender.com/) | Lists the endpoints |

The service is a JSON API, so a browser shows raw JSON. `user_00777` is the top-ranked account by rules (rank 45 by the model), which shows how the two methods differ.

Every response carries an `X-Request-ID` header (reused if the caller sent one), and every request is logged with it.

Run it locally:

```bash
docker build -t sad-lite .
docker run --rm -p 8080:8080 sad-lite
curl localhost:8080/readyz
```

How a change reaches production:

1. A pull request triggers CI: the full test suite, a pipeline smoke test, an image build, and a check that the container becomes ready.
2. Merging to `main` triggers Render to build the `Dockerfile` (two stages, non-root user, pipeline run at build time, ground-truth labels removed from the image).
3. Render starts the new container alongside the old one and switches traffic only after `/readyz` returns 200, so deploys have no downtime. Rollback redeploys a previous image.

This is a demonstration deployment of a small service with synthetic data baked into the image at build time. It is not a production system: in production the scores would be read at runtime from a database or object store, so data and code could change independently.

