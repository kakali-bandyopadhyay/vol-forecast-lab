# Hugging Face Space specification — Forecast Lab demo

**Status:** Proposed · **Scope:** v1 portfolio demo
**Owner:** Kakali Bandyopadhyay
**Decision dependency:** [ADR 0013](adr/0013-synthetic-demo-publication.md) was accepted on 2026-12-14. The release checks below still gate publication.

## 1. Summary and deliverables

Create a public Gradio Space for an interactive, read-only demonstration of the forecasting study using forecasts freshly derived from the checked-in synthetic fixture. The demo shows one 30-calendar-day cumulative variance forecast at a time, plus model-vs-realised comparisons over the fixture's synthetic test window. It does not run the headline study or use live/licensed market data.

There are two separately owned deliverables:

- **In this repository:** additive synthetic artifact builder, committed and hash-approved demo artifact, Gradio app, publication checks, tests, and a gated GitHub Actions sync workflow.
- **In the portfolio repository:** update `W:\Projects\kakali-bandyopadhyay.github.io\index.html` to add a demo link and embed preview for the Space. The screenshot mockup is a visual handoff; this repository does not own that page.

The forecast study's existing evaluation scripts and outputs remain the research record. Hugging Face hosts the demo app and its expressly synthetic artifact; it does not replace FastAPI, MLflow, Airflow, or the research dashboard.

## 1.1 Portfolio layout and styling reference

![Current portfolio mockup showing the forecasting demo and its simulator caveat](mockups/huggingface-portfolio-mockup-v4.png)

This is a layout reference, not a pixel-perfect contract. It extends the portfolio page shown in the original screenshot and is implemented in the separate portfolio repository.

- Keep the portfolio's centered content column, author header, research banner, filter pills, and featured-build card.
- Add a dark blue **Try interactive demo** button and a Hugging Face label inside the featured build card. Link to the live Space and, where possible, jump to the embedded panel.
- Add the **Forecast Lab — interactive demo** panel beneath the featured card and before **More builds**. Embed the public Space; keep a direct link visible at all times as the fallback.
- Match the portfolio's pale blue-gray background, white cards, thin blue borders, dark blue headings/actions, muted controls, and restrained shadows. Use an amber synthetic-data notice with AA contrast.
- The embed must reflow at 360 px: stack controls, allow the chart to scroll or resize without page overflow, and put its legend below the chart. Include a `noscript` fallback link and microcopy that a sleeping Space may take a moment to wake.
- Show the notice above the controls and results, including the embedded view. The Space app itself must keep the notice visible in every tab/result state.

The mockup's chart and loss values are visual placeholders, not measured results. It specifies the date-axis comparison chart, complete-origin count, outcome-neutral table, metric calculation footnote, and fixture DGP disclosure. The implementation must use the generated synthetic artifact and display the full 40-character builder source commit SHA (or link to that commit).

## 2. Goals and v1 boundary

- Let a reviewer inspect model forecasts, realised 30-day targets, per-date losses, and descriptive window means in a browser.
- Reuse the existing M0–M4 model implementations and loss definitions without changing the research protocol or registered outputs. The only permitted research-path change is the behavior-preserving `select_config` extraction specified in §5.0.
- Demonstrate the forecast pipeline's horizon, floor rule, missing-date handling, and provenance on synthetic data only.
- Make the serving app small, offline at runtime, read-only, CPU-only, and straightforward to remove.

**V1 scope:** one forecast origin selected from the generated fixture; one fixed complete synthetic test window for the model comparison; no uploads, arbitrary user-defined date ranges, model fitting in the Space, user-provided inputs, or custom inference. The origin and comparison-window dates are derived from complete targets and recorded in the artifact manifest rather than hard-coded in the UI.

## 3. Non-goals

- Reproducing headline results from the licensed real-data snapshot or claiming the synthetic results validate the models.
- Publishing any vendor-provided SPY/VIX row, return, realised-variance, real forecast, loss, HAR input, or real-data-derived scalar.
- Running the study's full significance-testing suite or using the synthetic demo to revise hypotheses or results.
- Hugging Face Inference Providers, pretrained language models, agent answers, trading signals, or investment advice.
- Replacing the existing research dashboard or the existing FastAPI endpoints.

## 4. User experience and chart contract

Persistent notice: **“SYNTHETIC — not market data. Research demonstration only; not investment advice or a trading system.”** It appears above the tabs, controls, chart, and result tables in both the Space and portfolio embed. Directly beneath it, show this simulator caveat in every view: **“Generator: GARCH(1,1). VIX is a noisy, scaled observation of latent variance. Rankings reflect this simulator, not market evidence.”**

### Forecast lookup

- Controls: one valid `as_of` date from the generated set and a model (`M0`–`M4`). The app exposes only origins whose forward 30-day target is complete.
- Result: the selected model's `raw_30d`, `floored_30d`, floor flag, `realised_30d`, and model label. State that all values are **30-day cumulative variance in decimal units**.
- Show a point comparison or compact table for all models at that single origin, plus the realised value. A single origin is a point; do not draw a time-series line from it.
- For M4, show the three seed forecasts or their min–max spread alongside the three-seed mean. The published M4 forecast is the mean across seeds on the forecast level scale, consistent with `mlp.forecast_fold`.
- A missing model/date selection returns an explicit empty state. Never interpolate, extrapolate, or derive a forecast in the UI.

### Model comparison

- Use the complete synthetic test-window origins included in the artifact. The fixture has sessions from 2010-01-04 through 2020-12-31; expected origins begin 2020-01-02 and end around 2020-11-27 (approximately 230 origins). The builder computes and records the exact endpoints and count; a target is included only when all sessions in `(t, t + 30 calendar days]` are available.
- Chart `realised_30d` and each model's `floored_30d` against **forecast origin date**. Chart title: **Forecast and realised 30-day variance by origin date**. Y-axis: **30-day cumulative variance (decimal)**. Do not plot horizon-day term structures: only one cumulative 30-day total is persisted for each origin.
- Use distinct colors plus marker shapes or dash patterns; provide chart alt text describing the series and date range. The legend identifies realised and M0–M4. No series is highlighted as “best.”
- Under the chart, state: **“Each point compares the forecast made at date t with variance realised over the next 30 calendar days.”** This distinguishes a forecast made at t from the later target window `(t, t + 30 days]`.
- Show a comparison table for mean QLIKE and mean squared error across this fixed complete window. State once: **“n = {count} complete origins, all models.”** Caption it **“Window means — descriptive only”** and say lower is the metric's numerical direction, not evidence of statistical significance or superiority.
- QLIKE is computed against `floored_30d`; squared error is computed against `raw_30d`, matching the study. Display three significant figures and avoid silently changing units.
- Repeat in the comparison caption: **“QLIKE uses floored forecasts; squared error uses raw forecasts.”** The two displayed metrics use different forecast series.

## 5. Artifact derivation and schema

### 5.0 How the artifact is built

The checked-in fixture contains input SPY/VIX-shaped CSVs and manifests, but no forecasts or losses. Do not claim those output tables already exist in `fixtures/synthetic/`, and do not invoke `scripts/run_eval.py` on the fixture: that research runner intentionally checks the real panel hash and frozen real-study counts.

The fixture's data-generating process (DGP) answers part of the featured research question by construction. `scripts/make_synthetic_fixture.py` simulates returns from a GARCH(1,1) volatility process with parameters `omega=2e-6`, `alpha=0.08`, and `beta=0.90`. Its synthetic VIX close is `max(9, 100 * sqrt(252 * sigma2_t) * 1.15 + Normal(0, 0.5))`: a noisy, scaled observation of latent variance with an imposed 15% multiplier, not a realistic options-implied variance measure. This DGP structurally favors M3's model class and supplies M2 with a proxy for the latent state; any model ranking or implied/realised spread shown by the demo reflects those simulator choices, not evidence about real markets. Keep this explanation visible in the UI. The fixture manifest must carry the generator version, seed, parameters, formulas, and interpretation so this disclosure is sourced from committed metadata.

The root `fixtures/synthetic/data/snapshot_manifest.json` is authoritative for generator version, seed, DGP and classification metadata. The nested snapshot manifest records source files and the package versions used when the fixture was generated. Any change to the generator's output requires a `GENERATOR_VERSION` bump and re-hashing the fixture. The artifact builder consumes and copies the committed fixture; it does not regenerate or mutate it.

Add `scripts/build_hf_artifact.py` as a separate, additive entry point. It loads the synthetic fixture in an isolated temporary repo/panel context (following the temp-copy pattern in `scripts/smoke_run.py`) and uses the shared low-level research functions directly: `volab.models.har`, `volab.models.garch`, `volab.models.mlp`, `volab.models.apply_floor`, `volab.models.to_total`, `volab.models.baselines`, `volab.splits`, `volab.losses`, and the existing panel-building/target code. It must not call the real-data-bound `run_eval.py`.

- Recompute the panel from the fixture. Derive the test folds, forecast counts, and complete-origin list from the panel and splitter output; do not copy `EXPECTED_FOLDS` or `EXPECTED_FORECASTS` into the new builder.
- Recompute `F_min` from the synthetic panel's training window using the existing 1st-percentile floor rule. Never read or reuse the real panel's `F_min`, selected MLP configuration, or another scalar fitted/selected from the real snapshot.
- Produce M0–M3 with the same fold rules and primitive model functions as the research path. M0–M2 use the existing expanding walk-forward schedule; M3 uses the same refit schedule and GARCH forecast routine.
- Produce M4 with the existing MLP primitives and three-seed level-scale average. Run the frozen 18-configuration selection procedure on synthetic validation folds from 2016-01-01 through 2019-11-29; select only from those validation results. Do not import the selected configuration from the real-data manifest or inspect synthetic test results during selection. Preserve per-seed forecasts in a sidecar so the UI can show the three-seed spread.
- Keep validation score aggregation and its deterministic tie-break in `volab.models.mlp.select_config(scores, configs)`. `scripts/run_mlp.py` calls that helper so synthetic and research selection cannot drift. This is the one permitted behavior-preserving extraction in the research path; output values and manifests must remain unchanged.
- Compute every per-date loss with `volab.losses` from the published forecast table. M4 is generated separately from `results/losses.parquet`; it must not be assumed to exist there.
- Provide `--verify-real-parity` as a local-only check. Compare M0–M3 mean QLIKE to `results/losses.parquet` at absolute tolerance `1e-12`. For M4, compare the shared selection helper's result on real validation scores with `results/mlp_select_manifest.json`'s `config_id` and score, then use that selected config for a small fixed spot-check against `results/mlp_forecasts.parquet`. Do not rerun the 18-config selection and full M4 test fit for this parity check. Skip when private ignored files are absent; never copy real results into `hf_space/`.

The only supported artifact-generation environment is the pinned `linux/amd64` container below. Step 1 must create `requirements-hf-build.lock` with fully pinned package versions and hashes; do not run the container build until that lock file exists. The lock file itself must contain `--index-url https://download.pytorch.org/whl/cpu` and `--extra-index-url https://pypi.org/simple`; pin `torch==2.15.0+cpu` and include the hash for the CPython 3.12 Linux x86_64 CPU wheel, not a default CUDA wheel hash. The builder requires `SOURCE_COMMIT`, rejects a missing or non-40-character lowercase hexadecimal value, and never falls back to `unknown`. The host command derives the value from `git rev-parse HEAD` and checks its format before starting Docker; the container does not need Git and must not install it.

Set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `PYTHONHASHSEED=0` inside the container. The artifact builder also calls `torch.set_num_threads(1)` before fitting. These fixed settings reduce cross-machine numerical variation. Before local artifact generation, both command forms require the lock file and fail if `src/`, `scripts/`, `fixtures/synthetic/`, `data/events/`, `requirements-hf-build.lock`, `.gitattributes`, or `docker/hf-artifact.Dockerfile` have staged, unstaged, or untracked changes. They create a fresh source archive from an explicit path allowlist: `src/`, `scripts/`, `fixtures/synthetic/`, the public `data/events/` calendar CSVs, the build lock, `.gitattributes`, and the artifact Dockerfile. They do not archive the whole repository: licensed `data/snapshots/`, other `data/` paths, `results/`, `.env`, and `mlruns/` stay outside the build context. The event calendars are included only because the shared snapshot audit reads them; they are not model-panel or forecast inputs. The same path allowlist is used by CI, so local generation uses the same committed inputs. Retain the dirty-input check for a clear failure before creating the archive. Use either command form from the repository root.

Step 1 adds `docker/hf-artifact.Dockerfile`. It uses the pinned base image digest, copies only `requirements-hf-build.lock`, creates `/opt/hf-build-venv`, and installs the lock with `--require-hashes`. It does not copy source files or other repository paths into the image. Building this derived image is the only network-enabled stage; the later container run uses `--network none` and mounts the path-limited source archive.

PowerShell (for Docker Desktop on Windows):

```powershell
$sourceCommit = "$(git rev-parse HEAD 2>$null)".Trim()
if ($LASTEXITCODE -ne 0 -or $sourceCommit -notmatch '^[0-9a-f]{40}$') { throw 'Could not resolve a full HEAD commit SHA' }
if (-not (Test-Path -LiteralPath 'requirements-hf-build.lock')) { throw 'Missing requirements-hf-build.lock; create the pinned build lock first' }
$dirtyInputs = git status --porcelain -- src scripts fixtures/synthetic data/events requirements-hf-build.lock .gitattributes docker/hf-artifact.Dockerfile
if ($LASTEXITCODE -ne 0 -or -not [string]::IsNullOrWhiteSpace(($dirtyInputs -join "`n"))) { throw 'Uncommitted builder inputs; commit or discard them before generation' }
$tempRoot = Join-Path $env:TEMP "volab-hf-$([guid]::NewGuid().ToString('N'))"
try {
New-Item -ItemType Directory -Path $tempRoot | Out-Null
$buildTree = Join-Path $tempRoot 'source'
New-Item -ItemType Directory -Path $buildTree -Force | Out-Null
$archivePath = Join-Path $tempRoot 'source.tar'
git archive --format=tar --output="$archivePath" $sourceCommit src scripts fixtures/synthetic data/events requirements-hf-build.lock .gitattributes docker/hf-artifact.Dockerfile
if ($LASTEXITCODE -ne 0) { throw 'Could not archive committed builder inputs' }
tar -xf $archivePath -C $buildTree
if ($LASTEXITCODE -ne 0) { throw 'Could not extract committed builder inputs' }
docker build --platform linux/amd64 `
  --file "$buildTree/docker/hf-artifact.Dockerfile" `
  --tag "volab-hf-artifact:$sourceCommit" `
  $buildTree
if ($LASTEXITCODE -ne 0) { throw 'Could not build the hash-locked artifact image' }
docker run --rm --network none --platform linux/amd64 `
  --mount "type=bind,source=$buildTree,target=/workspace" `
  --workdir /workspace `
  -e "SOURCE_COMMIT=$sourceCommit" `
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONHASHSEED=0 `
  "volab-hf-artifact:$sourceCommit" `
  sh -lc "/opt/hf-build-venv/bin/python scripts/build_hf_artifact.py --output-dir hf_space/data && sha256sum hf_space/data/forecasts.parquet hf_space/data/m4_seeds.parquet hf_space/data/losses.parquet hf_space/data/manifest.json > hf_space/approved.sha256"
if ($LASTEXITCODE -ne 0) { throw 'Offline artifact build failed' }
New-Item -ItemType Directory -Path 'hf_space/data' -Force | Out-Null
Copy-Item -Path "$buildTree/hf_space/data/*" -Destination 'hf_space/data' -Recurse -Force
Copy-Item -LiteralPath "$buildTree/hf_space/approved.sha256" -Destination 'hf_space/approved.sha256' -Force
}
finally {
  if (Test-Path -LiteralPath $tempRoot) { Remove-Item -LiteralPath $tempRoot -Recurse -Force }
}
```

Bash (for Linux CI):

```bash
set -o pipefail
source_commit="$(git rev-parse HEAD)" || exit 1
[[ "$source_commit" =~ ^[0-9a-f]{40}$ ]] || { echo "Could not resolve a full HEAD commit SHA" >&2; exit 1; }
[[ -f requirements-hf-build.lock ]] || { echo "Missing requirements-hf-build.lock; create the pinned build lock first" >&2; exit 1; }
dirty_inputs="$(git status --porcelain -- src scripts fixtures/synthetic data/events requirements-hf-build.lock .gitattributes docker/hf-artifact.Dockerfile)" || exit 1
[[ -z "$dirty_inputs" ]] || { echo "Uncommitted builder inputs; commit or discard them before generation" >&2; exit 1; }
build_root="$(mktemp -d)" || exit 1
trap 'rm -rf -- "$build_root"' EXIT
build_tree="$build_root/source"
mkdir -p "$build_tree" || exit 1
git archive "$source_commit" src scripts fixtures/synthetic data/events requirements-hf-build.lock .gitattributes docker/hf-artifact.Dockerfile | tar -x -C "$build_tree" || { echo "Could not materialize committed builder inputs" >&2; exit 1; }
docker build --platform linux/amd64 \
  --file "$build_tree/docker/hf-artifact.Dockerfile" \
  --tag "volab-hf-artifact:$source_commit" \
  "$build_tree" || exit 1
docker run --rm --network none --platform linux/amd64 \
  --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$build_tree,target=/workspace" \
  --workdir /workspace \
  -e "SOURCE_COMMIT=$source_commit" \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONHASHSEED=0 \
  "volab-hf-artifact:$source_commit" \
  sh -lc '/opt/hf-build-venv/bin/python scripts/build_hf_artifact.py --output-dir hf_space/data && sha256sum hf_space/data/forecasts.parquet hf_space/data/m4_seeds.parquet hf_space/data/losses.parquet hf_space/data/manifest.json > hf_space/approved.sha256' || exit 1
mkdir -p hf_space/data || exit 1
cp -a "$build_tree/hf_space/data/." hf_space/data/ || exit 1
cp "$build_tree/hf_space/approved.sha256" hf_space/approved.sha256 || exit 1
rm -rf -- "$build_root"
```

The Docker build installs hash-locked dependencies into `/opt/hf-build-venv` in a derived image. The actual artifact-generation container runs with `--network none`, uses only the clean archive mount, and writes outputs as the Linux caller's UID/GID; it cannot read `.env`, licensed `data/`, private `results/`, or `mlruns/`. The artifact builder itself makes no network requests and needs no credentials. Network access is limited to pulling the pinned base image and installing the hash-locked dependencies; the build step runs offline. The artifact manifest's `package_versions` records the versions inside this container. After the isolated run, the command copies candidate files to the two ignored paths, `hf_space/data/` and `hf_space/approved.sha256`, for review; neither is committed before ADR acceptance. The local real-parity check is a separate host-side, read-only validation and is not run inside the artifact-generation container. A non-container artifact build may be used only as a diagnostic; compare numeric values within `1e-9` and never use those files as the reviewed or published artifact.

### 5.1 Published artifact files

After ADR 0013 is accepted, commit generated artifacts under `hf_space/data/` and their repo-side hash approval file so the exact payload is reviewable in a PR. Until acceptance, `.gitignore` must ignore both `hf_space/data/` and `hf_space/approved.sha256` so a broad `git add hf_space` cannot stage artifact material prematurely.

- `forecasts.parquet`: projection of the study forecast schema: `date`, `model`, `realised_30d`, `raw_30d`, `floored_30d`, `floored`; add `model_label` for display. Do not include `snapshot_id`. The 30-day horizon is a manifest-level constant, not a row field.
- `m4_seeds.parquet`: `date`, `seed_0`, `seed_1`, `seed_2`, and `seed_mean`, all at the same scale/units as M4's forecast table. The sidecar avoids null seed columns on M0–M3 rows. The UI computes and displays the per-date seed min–max spread.
- `losses.parquet`: `model`, `date`, `qlike`, `squared_error`, and `model_label`; no `snapshot_id`. Compute both losses with `volab.losses` from `forecasts.parquet`: QLIKE against `floored_30d`, squared error against `raw_30d`.
- `manifest.json`: integer `schema_version: 1`; decoded Unicode `data_classification` copied exactly from the authoritative fixture root manifest; fixture ID; fixture input hashes; generator name/version/seed and DGP summary copied from that manifest; full `source_commit` SHA of the already committed builder/model code; model/fold configuration; `horizon_days: 30`; synthetic training-window `F_min` rule; exact forecast-origin range/count; Python and dependency versions from the pinned container; and a list of hashes for all three data tables. No real snapshot ID or real-data-derived model selection/configuration is permitted. Generate the artifact only after the builder code is committed, so the source commit is a real, reviewable commit and is not self-referential.
- `hf_space/approved.sha256`: repo-side reviewed SHA-256 hashes for each data table and `manifest.json`, in standard `sha256sum` format with paths relative to the repository root. Keep this checksum file out of the Space payload; the Space cannot verify it. Generate and review it with the artifact PR. The explicit path order used by the build command is intentional; preserve it to keep the file byte-stable and diffs reviewable.

Set `schema_version` to integer 1. The app accepts schema 1 only and fails closed for any other value. Sort rows by model then date, normalize timestamps/float serialization, use the pinned builder environment, and write Parquet with a fixed engine/options so artifact hashes are reproducible. The generator/DGP fields are required UI content, not optional metadata.

### 5.2 Publication boundary and allowlist

Pattern checks on timestamp-shaped snapshot IDs are insufficient: the synthetic and real IDs have the same shape. The publisher uses an explicit, committed allowlist and exact hashes instead.

- The release allowlist names every file permitted in the Space payload: Space metadata/README, `app.py`, pinned runtime requirements, license, the three Parquet files, and `manifest.json`. `approved.sha256` and the release allowlist themselves remain repo-side. Fail if the staging payload has a missing or extra file. The workflow syncs only that validated staging directory.
- Validate every artifact data-file and manifest hash against repo-side `hf_space/approved.sha256` before staging and again before publishing. A mismatch or unapproved new file fails the release.
- Build the real-data deny-list from committed truth at publish time: all keys in `data/snapshot_manifest.json`; every non-synthetic URL in that manifest, including Tiingo, Cboe, and FRED sources; and protected paths/patterns `data/snapshots/`, `.env`, `mlruns/`, `results/forecasts.parquet`, `results/mlp_forecasts.parquet`, `results/losses.parquet`, and `results/har_inputs.parquet`.
- Compare the JSON-decoded output classification string exactly with the JSON-decoded fixture classification string; the UI's separately authored notice uses its own typographic dash and is not part of this equality check. Require the synthetic fixture ID and every actual fixture CSV hash to match its committed fixture manifest; this catches changes caused by the AST-derived date constants in `make_synthetic_fixture.py`.
- The existing `build_dashboard.assert_no_market_series` is not the Space guard: it rejects series longer than 50 values and would reject the explicitly approved synthetic forecast history. Keep that checker unchanged for its dashboard contract. Add a stronger Space-specific validator that enforces the exact artifact allowlist/hashes, synthetic provenance, allowed schema, finite numeric values, and no forbidden path/metadata.

## 6. Architecture and ownership

```mermaid
flowchart LR
  A[Committed synthetic input fixture] --> B[Additive artifact builder]
  B --> C[Local ignored artifact + local parity evidence]
  C --> D[Accept ADR 0013]
  D --> E[Commit reviewed Parquet + manifest + hashes]
  E --> F[Rebuild-and-hash verification in pinned CI]
  F --> G[Allowlisted staging payload]
  G --> H[Manual GitHub Actions publish]
  H --> I[HF Space: read-only Gradio app]
  I --> J[External portfolio embed + always-visible fallback link]
```

- **Builder:** `scripts/build_hf_artifact.py`, offline synthetic mode plus local-only real-parity mode. Synthetic mode copies the checked-in fixture into its isolated working context and never calls `make_synthetic_fixture.py`.
- **Space source:** `hf_space/README.md`, `hf_space/app.py`, `hf_space/requirements.txt`, `hf_space/LICENSE`, `hf_space/data/*`, and explicit repo-side release allowlist. Checksums stay in `hf_space/approved.sha256`, outside the Space payload. Do not install repository-wide `requirements.txt` in the Space.
- **CI:** add artifact rebuild/hash verification and unit tests to `.github/workflows/ci.yml`, extending its synthetic fixture/temp-copy approach. Since the artifact commit B follows the builder commit A, CI must rebuild from A, not current `HEAD` B: check out full Git history; first verify the committed artifact files against `hf_space/approved.sha256`; read `source_commit` from that verified manifest; require a 40-character lowercase hex SHA; verify it is an ancestor of `HEAD`; verify `scripts/build_hf_artifact.py`, `requirements-hf-build.lock`, `docker/hf-artifact.Dockerfile`, and each of `data/events/cpi.csv`, `data/events/fomc.csv`, and `data/events/unscheduled.csv` exist at that commit with `git cat-file -e`; then materialize only the explicit build paths (`src/`, `scripts/`, `fixtures/synthetic/`, `data/events/`, the lock, `.gitattributes`, and the Dockerfile) with `git archive`. Build the dependency image from that clean context and run the builder with `--network none` and `SOURCE_COMMIT=$recorded`. Keep the approved checksum file from `HEAD` B outside the archive, compare it byte-for-byte with the generated checksum file, and run `sha256sum -c` against the rebuilt tables and manifest. This path-limited archive is the CI equivalent of the local build context; it excludes licensed market data, private results, secrets, and unrelated project files. Fail on any missing commit/object or hash mismatch. Publication is a separate manually dispatched workflow and is blocked unless tests, hash validation, payload file-set validation, and ADR 0013 acceptance have passed.
- **Portfolio integration:** update the external portfolio repo's root `index.html` to embed the Space and show its direct URL. The direct link is always visible, so it remains usable while the iframe is loading, sleeping, or unavailable. Add a `noscript` link and a short cold-start note.

GitHub is source of truth for the in-repo builder, committed artifact, app, and workflow. The portfolio site's own repository is source of truth for the portfolio card/embed. The Space is a deployment target, not the sole copy of any source or artifact.

## 7. Space packaging and deployment values

Created Space ID: `KakaliBuilds/vol-forecast-lab-demo` (public Gradio Space, MIT license).

Use this initial config in the Space `README.md` YAML front matter:

```yaml
title: Volatility Forecast Lab
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "6.33.0"
python_version: "3.12"
app_file: app.py
license: mit
pinned: true
startup_duration_timeout: 10m
short_description: Synthetic 30-day volatility demo.
```

Pin runtime dependencies in `hf_space/requirements.txt` to the repo-reviewed compatible versions: `gradio==6.33.0`, `pandas==3.1.1`, `pyarrow==26.0.1`, and `matplotlib==3.11.2`. Use `app_file: app.py`; launch on `0.0.0.0:7860`. Do not install `torch`, `arch`, `mlflow`, FastAPI, or the full project requirements in the Space. Its app only reads and charts committed Parquet artifacts; all fitting happens in the build environment.

The selected runtime hardware is ZeroGPU (`zero-a10g`) because CPU Basic requires a PRO subscription for Gradio Spaces on this account. The runtime app decorates every Gradio event handler with `@spaces.GPU(duration=10)`; callbacks only read and chart precomputed artifacts, so they use ZeroGPU allocation without performing GPU model computation. Each interaction can consume ZeroGPU quota and add allocation latency. Anonymous visitors have a smaller ZeroGPU quota and may need to sign in; this makes ZeroGPU less reliable for a public portfolio embed. The README omits `suggested_hardware` because that field does not assign runtime hardware. Public Spaces expose source and app; the selected public Space and its data are intentionally synthetic. Configure a fine-grained write token scoped only to the proposed Space as a GitHub secret. Pin the reviewed `huggingface/hub-sync` action by commit SHA; sync the validated staging directory (not the whole source repo). Initial deployment is manual via `workflow_dispatch`, after CI passes and the approved artifact is committed.

The artifact build environment must use `python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64` on `linux/amd64`, plus the hash-locked dependencies in `requirements-hf-build.lock`. It is the only environment that may generate an artifact for review or publication. CPU dispatch can still vary between hosts running this image, so CI compares forecast and M4 seed values within absolute tolerance `1e-9`; it requires exact schemas, dates, labels, model selection, and provenance. Each payload's QLIKE and squared-error values must match `volab.losses` recomputed from that payload's own forecast rows within `1e-12`, because QLIKE magnifies tiny forecast differences across hosts. The committed payload remains byte-pinned by `approved.sha256`. The Space itself is runtime-only and never rebuilds the forecast artifact.

For Gradio, enable a bounded queue with per-handler concurrency 1 and maximum queue size 16, `debug=False`, and no file upload components. Inputs are enums/date selections from the committed dataset only. Review Gradio/Hugging Face analytics defaults before launch and disable any optional telemetry not needed for the demo.

## 8. Security, licensing, and research controls

- Publication of per-date forecast and loss values is a narrow synthetic-only exception to ADR 0003, not permission to publish equivalent real-data-derived series. ADR 0013 is accepted; every release check remains mandatory.
- `F_min` and M4 configuration are derived from the synthetic training/validation portions only. The app must not expose the real training-window floor, real selected configuration, real snapshot ID, or real outputs.
- Use the Space-specific allowlist/hash/provenance guard in §5.2. Keep the existing dashboard guard unchanged. The only research-path edit permitted is the behavior-preserving extraction of MLP selection into `volab.models.mlp.select_config`; registered research outputs and protocol must remain unchanged.
- Public Space source, files, and app are public. No credentials, private inputs, user uploads, real outputs, or outbound data-fetch features are allowed.
- The demo's M0–M4 outputs are illustrative synthetic-sample results and must not be described as reproducing the headline study, proving model superiority, or validating a trading use.
- A takedown runbook is required before publish. **Owner:** Kakali Bandyopadhyay. On suspected exposure: disable deployment and make the Space private; revoke/rotate the Space-scoped token; inspect Space branches/history and the published artifact; recreate the Space or force-push a clean history if removal from history is needed; verify the public URL and embeds no longer reveal the old payload; document the incident and resolution. A sync deletion alone is not considered a history purge.

## 9. Acceptance criteria

### 9A. In this repository

1. The artifact builder reads only the checked-in synthetic fixture, audit-only public event calendars, and pinned code, makes no network requests, and requires no credentials. Network access is limited to pulling the pinned base image and installing hash-locked dependencies; artifact generation runs with network access disabled. The artifact includes generator version, seed, DGP parameters/formulas, and the simulator caveat.
2. Local artifact generation refuses staged, unstaged, or untracked changes under `src/`, `scripts/`, `fixtures/synthetic/`, `data/events/`, the builder lock, `.gitattributes`, or the artifact Dockerfile. The local and CI containers receive only the same path-limited source archive, never the repository root. CI rebuilds from the manifest's recorded `source_commit`, after verifying it is a 40-character lowercase hex ancestor of `HEAD` and that it contains the builder, build lock, Dockerfile, and required public event calendars. The builder runs with network access disabled. CI compares forecasts, M4 seed values, and generated scalar values to the approved payload within absolute tolerance `1e-9`, while requiring exact schemas, dates, labels, model selection, and provenance. In both the approved and rebuilt payload, QLIKE and squared-error rows must recompute from that payload's own forecasts within `1e-12`; cross-build QLIKE is not compared directly because tiny forecast differences can be magnified by the ratio loss. `approved.sha256` verifies the committed payload byte-for-byte. Git attributes preserve fixture and artifact bytes across checkout.
3. A local-only parity check compares M0–M3 mean QLIKE to real `results/losses.parquet` at `1e-12`. For M4 it compares shared selection helper config ID/score to the real selection manifest and spot-checks fixed dates against real MLP forecasts. Skip without local private files; never write real data to the Space directory.
4. `volab.models.mlp.select_config` reproduces the committed local MLP selection ID and score. The extraction leaves research output values and every field in `results/mlp_select_manifest.json` unchanged except `code_commit`.
5. The artifact schema preserves `realised_30d`, `raw_30d`, `floored_30d`, and `floored`; M4 seed mean/spread are in a sidecar; horizon and exact synthetic classification are in the manifest.
6. Publication fails on any non-allowlisted payload file, hash mismatch, real snapshot ID/source URL, protected path, credential, or real-derived metadata/value. `approved.sha256` remains repo-side.
7. Incomplete target origins are absent. The manifest records the exact date range and count; the UI shows no origin beyond that range and states the complete-origin count.
8. The app starts from bundled artifacts with no external API/model download or fitting; invalid schema or bad files fail closed.
9. Forecast lookup shows one origin as values/points, with model, realised target, floor result/flag, units, date and provenance. Missing combinations yield an empty state. M4 exposes the mean and three-seed spread.
10. The comparison chart title and axes match §4, compares forecast origins to subsequent realised windows, includes realised plus M0–M4, and distinguishes series by more than color. Caption states metric inputs; table says “Window means — descriptive only”; no model is marked as winner.
11. The synthetic notice and GARCH/VIX simulator caveat appear above controls/results in every app state. UI tests cover empty state, metric behavior, notice visibility in every view, and no incomplete origin.
12. The app displays full builder source commit SHA or a link to it and the synthetic fixture ID. It makes no live-data/trading claims.

### 9B. External portfolio repository

1. The portfolio page at 360 px embeds the Space when reachable and always shows a direct fallback link when it is sleeping or unreachable; it does not overflow horizontally and retains a `noscript` fallback.
2. The portfolio change is made and reviewed in `W:\Projects\kakali-bandyopadhyay.github.io`, separately from this repository's Space implementation.

## 10. Test plan

Add these tests as part of implementation; they are proposed test targets, not yet present:

- `tests/test_mlp.py`: selection helper tie-break and, when local ignored result files exist, reproduction of the committed selected config ID and score.
- `tests/test_synthetic_fixture.py`: fixture generator version, seed, DGP metadata and disclosure.
- `tests/test_hf_artifact.py`: schema version, correct columns and floor flag, complete target dates, fixture classification/hash, deterministic build, M4 mean and seed-spread construction, fixed artifact hashes, Git attributes and `.gitignore` gate, and cross-environment numerical tolerance where practical.
- `tests/test_hf_artifact_rebuild.py`: exact schema/provenance and nonnumeric values, approved payload self-hashes, `1e-9` forecast/seed tolerance, and per-payload metric recomputation at `1e-12`.
- Rebuild verification test/job: recorded source SHA format, ancestry, required source-tree objects including the public event calendar CSVs, path-limited archive materialization, no-network builder invocation, temporary-tree cleanup on success/failure, exact approval hashes for committed payload files, and numerical forecast/seed comparison at `1e-9`.
- `tests/test_hf_app.py`: single-origin lookup, unsupported date/model empty state, QLIKE uses floored forecasts, squared error uses raw forecasts, M4 seed spread, no incomplete target, fixed comparison-window labels, metric direction/caption, disclaimer present in every tab and result view, chart labels/alt text, and no winner highlight.
- `tests/test_hf_publication.py`: exact file-set allowlist, approved SHA validation, real IDs and source URLs parsed from `data/snapshot_manifest.json`, forbidden paths/files/credentials/columns, exact fixture classification and input hashes, and rejection of a mutated/extra payload file.
- `tests/test_hf_real_parity.py`: local-only, skip when ignored real panel/results are missing; otherwise compare M0–M3 mean QLIKE to `results/losses.parquet` at `1e-12`, compare M4's selected config ID/score to `results/mlp_select_manifest.json`, and spot-check fixed dates against `results/mlp_forecasts.parquet`.
- Portfolio repository check/manual QA: 360 px layout, successful iframe, sleeping/unreachable fallback, keyboard focus, notice visibility, and `noscript` link.

CI extends the existing two-version Python test job and `smoke_run.py` fixture isolation pattern. The rebuild job uses `fetch-depth: 0`, extracts the manifest's recorded builder commit A from artifact commit B, validates ancestry and required tree objects, and archives only the allowlisted source paths (including `data/events/`) from A into a fresh temporary build tree. It builds the hash-locked dependency image from that tree, then runs the builder with `--network none` and `SOURCE_COMMIT=A`. It validates B's committed payload byte-for-byte against `approved.sha256`, then compares rebuilt forecasts, M4 seed values, and generated scalars within `1e-9`, requiring exact schema, dates, labels, model selection, and provenance. It also verifies that each payload's QLIKE and squared-error rows recompute from its own forecasts within `1e-12`, and checks each manifest's table hashes against its files. Heavy synthetic MLP artifact generation runs in this dedicated pinned builder container job. The separate publish workflow depends on successful CI and runs artifact/hash/payload verification before upload. Do not put real local parity data into CI artifacts or logs.

## 11. Rollout and approval gates

1. Implement the behavior-preserving MLP selection helper extraction, fixture DGP metadata, builder, hash-locked build requirements, packaging, and tests. Keep both `hf_space/data/` and `hf_space/approved.sha256` ignored in `.gitignore`.
2. From the repository root, run either equivalent PowerShell or Bash `docker run` command in §5.0 after the builder code and lock file are committed. The local preflight must pass with a clean builder-input tree. The pinned container is the only artifact-generating environment; verify fixture hashes, schema, dates/count, DGP disclosure, M0–M3 real parity, M4 config ID/score and fixed-date spot checks, the passed host `HEAD` SHA, and the complete staging file set. Do not add the generated files to Git.
3. Review the local artifact and evidence, then accept ADR 0013. The artifact review is the acceptance evidence; the ADR must be accepted before the first public Git commit of forecast series.
4. After acceptance, remove both temporary `.gitignore` rules, update the two-state ignore-or-approved-hashes gate test, and commit `hf_space/data/` and repo-side `approved.sha256` in a separately reviewed artifact change B. The publish/verification workflow reads the artifact manifest's recorded builder commit A, verifies A is an ancestor of B and contains the builder, lock, Dockerfile, and public event calendars, materializes only the allowlisted source paths from A with `git archive`, builds the dependency image, and runs the builder with `--network none` and `SOURCE_COMMIT=A`. It then compares the generated approval file with B's committed `hf_space/approved.sha256` and verifies the rebuilt tables. It never substitutes current `HEAD` B for recorded source A or publishes a newly generated, unreviewed artifact.
5. Run CI and review the staged Space file list, pinned runtime values, release allowlist, and takedown runbook.
6. Create the public Space, set the reviewed config/dependencies, choose available CPU hardware, and configure the fine-grained token secret.
7. Manually dispatch sync. Verify the Space repository/history and live app, including the disclaimer, simulator caveat, exact synthetic provenance, and absence of real values.
8. Record the Space URL and demo status in this repository's `README.md` and `EVIDENCE.md`.
9. Update `W:\Projects\kakali-bandyopadhyay.github.io\index.html` in its own change with the **Try interactive demo** link, embedded Space, direct fallback link, cold-start microcopy, responsive behavior, and `noscript` link. Review at 360 px and record the external acceptance result.
10. Consider automatic main-branch publishing only after manual releases are stable.

## 12. Risks and open questions

- **Scientific parity on synthetic data:** sharing model primitives does not imply the synthetic performance reproduces the real study. Keep the disclaimer and local real-parity check; do not publish synthetic metrics as research findings.
- **Public artifact and Git history:** exact-hash allowlisting prevents accidental extras but does not erase prior public history. Follow the takedown runbook; never rely on delete-style sync to purge history.
- **Runtime drift:** Gradio/Python compatibility, HF config fields (`license`, `sdk_version`, `python_version`, `suggested_hardware`, `startup_duration_timeout`, and `short_description` length), and hardware plans change. Recheck those exact values against the current Space config reference and account plan before launch; pin and record any reviewed update.
- **External portfolio ownership:** its HTML is outside this repository. The portfolio link/embed must land in a separate change to the actual site repo; it cannot be claimed complete by the Space repository alone.
- **MLP cost/reproducibility:** selecting a synthetic M4 config adds an offline fitting step. Measure build time in CI; if it exceeds the CI budget, narrow the synthetic validation design in a documented proposal without using the real selected config or test period.
- **Analytics:** inspect the Space/Gradio defaults at implementation and document whether any platform-level request metadata is collected.
- **Space availability:** confirm that the proposed namespace is available, the account can create a public Gradio Space, and the selected CPU hardware fits the account's plan before the deployment step.

## 13. Hugging Face references

- [Spaces overview](https://huggingface.co/docs/hub/spaces-overview)
- [Spaces configuration reference](https://huggingface.co/docs/hub/spaces-config-reference)
- [Gradio Spaces dependencies](https://huggingface.co/docs/hub/spaces-dependencies)
- [Gradio 6.33.0 release metadata](https://pypi.org/project/gradio/6.33.0/)
- [Embed a Space in another website](https://huggingface.co/docs/hub/spaces-embed)
- [Managing Spaces with GitHub Actions](https://huggingface.co/docs/hub/spaces-github-actions)
- [Python 3.12.16 slim Bookworm image tags](https://hub.docker.com/_/python/tags?name=3.12.16-slim-bookworm)
