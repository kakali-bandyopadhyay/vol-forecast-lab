"""Read-only Gradio viewer for the approved synthetic Forecast Lab artifact."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
CLASSIFICATION = "SYNTHETIC – not market data"
NOTICE = "SYNTHETIC — not market data. Research demonstration only; not investment advice or a trading system."
CAVEAT = (
    "Generator: GARCH(1,1). VIX is a noisy, scaled observation of latent variance. "
    "Rankings reflect this simulator, not market evidence."
)
MODEL_ORDER = ("M0", "M1", "M2", "M3", "M4")
MODEL_LABELS = {
    "M0": "21-session persistence", "M1": "HAR", "M2": "HAR-X (VIX proxy)",
    "M3": "GARCH(1,1)", "M4": "MLP challenger (3-seed mean)",
}
MODEL_COLORS = {"M0": "#174f8a", "M1": "#b45309", "M2": "#16836b", "M3": "#7042a6", "M4": "#bd3564"}
MODEL_MARKERS = {"M0": "o", "M1": "s", "M2": "^", "M3": "D", "M4": "X"}
MODEL_DASHES = {"M0": "-", "M1": "--", "M2": ":", "M3": "-.", "M4": (0, (4, 1, 1, 1))}


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_artifact(data_dir: Path = DATA_DIR) -> dict:
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("Unsupported artifact schema; this app accepts schema_version 1 only")
    if manifest.get("data_classification") != CLASSIFICATION:
        raise ValueError("Artifact is not classified as the approved synthetic fixture")
    required_files = {"forecasts.parquet", "m4_seeds.parquet", "losses.parquet"}
    if set(manifest.get("files", {})) != required_files:
        raise ValueError("Artifact manifest has an unexpected table set")
    for filename, expected in manifest["files"].items():
        path = data_dir / filename
        if not path.is_file() or _hash(path) != expected:
            raise ValueError(f"Artifact hash mismatch: {filename}")
    forecasts = pd.read_parquet(data_dir / "forecasts.parquet").sort_values(["model", "date"]).reset_index(drop=True)
    seeds = pd.read_parquet(data_dir / "m4_seeds.parquet").sort_values("date").reset_index(drop=True)
    losses = pd.read_parquet(data_dir / "losses.parquet").sort_values(["model", "date"]).reset_index(drop=True)
    required_forecasts = {"date", "model", "model_label", "realised_30d", "raw_30d", "floored_30d", "floored"}
    required_seeds = {"date", "seed_0", "seed_1", "seed_2", "seed_mean"}
    required_losses = {"model", "date", "qlike", "squared_error", "model_label"}
    if set(forecasts.columns) != required_forecasts or set(seeds.columns) != required_seeds or set(losses.columns) != required_losses:
        raise ValueError("Artifact table schema does not match app requirements")
    forecasts["date"] = pd.to_datetime(forecasts["date"], errors="raise")
    seeds["date"] = pd.to_datetime(seeds["date"], errors="raise")
    losses["date"] = pd.to_datetime(losses["date"], errors="raise")
    if set(forecasts["model"].unique()) != set(MODEL_ORDER):
        raise ValueError("Artifact must contain exactly M0–M4")
    if any((group["model_label"] != MODEL_LABELS[model]).any()
           for model, group in forecasts.groupby("model")):
        raise ValueError("Forecast model labels do not match the approved display mapping")
    if any((group["model_label"] != MODEL_LABELS[model]).any()
           for model, group in losses.groupby("model")):
        raise ValueError("Loss model labels do not match the approved display mapping")
    if forecasts.duplicated(["model", "date"]).any() or losses.duplicated(["model", "date"]).any():
        raise ValueError("Artifact contains duplicate model/date rows")
    if forecasts.empty or losses.empty:
        raise ValueError("Artifact contains no forecasts")
    common_origins = set(forecasts.loc[forecasts["model"] == MODEL_ORDER[0], "date"])
    for model_name in MODEL_ORDER[1:]:
        if set(forecasts.loc[forecasts["model"] == model_name, "date"]) != common_origins:
            raise ValueError("Every model must cover the same complete forecast origins")
    if set(zip(forecasts["model"], forecasts["date"])) != set(zip(losses["model"], losses["date"])):
        raise ValueError("Loss rows do not align with forecast model/date pairs")
    if not np.isfinite(forecasts[["realised_30d", "raw_30d", "floored_30d"]].to_numpy(dtype=float)).all():
        raise ValueError("Artifact contains non-finite forecast values")
    if not np.isfinite(losses[["qlike", "squared_error"]].to_numpy(dtype=float)).all():
        raise ValueError("Artifact contains non-finite loss values")
    if (forecasts["realised_30d"] <= 0).any() or (forecasts["floored_30d"] <= 0).any():
        raise ValueError("Realised and floored variance values must be positive")
    floor_value = float(manifest["f_min"])
    if not np.array_equal(forecasts["floored"].to_numpy(dtype=bool), forecasts["raw_30d"].to_numpy(dtype=float) < floor_value):
        raise ValueError("Floor flags do not match the synthetic F_min rule")
    if not np.allclose(forecasts["floored_30d"], np.maximum(forecasts["raw_30d"], floor_value), rtol=0.0, atol=0.0):
        raise ValueError("Floored values do not match raw forecasts and F_min")
    realised_by_date = forecasts.groupby("date")["realised_30d"].nunique()
    if (realised_by_date != 1).any():
        raise ValueError("Realised targets differ across models on the same origin")
    origins = sorted(forecasts["date"].unique())
    if len(origins) != int(manifest["forecast_origins"]["test_origins"]):
        raise ValueError("Manifest origin count does not match forecast table")
    if origins[0].date().isoformat() != manifest["forecast_origins"]["first_origin"] or origins[-1].date().isoformat() != manifest["forecast_origins"]["last_origin"]:
        raise ValueError("Manifest origin range does not match forecast table")
    m4 = forecasts[forecasts["model"] == "M4"].set_index("date")
    seed_index = seeds.set_index("date")
    if not m4.index.equals(seed_index.index) or not np.allclose(
        m4["raw_30d"].to_numpy(), seed_index["seed_mean"].to_numpy(), rtol=1e-12, atol=1e-15
    ):
        raise ValueError("M4 seed sidecar does not match the published seed-mean forecast")
    if not np.allclose(seed_index["seed_mean"], seed_index[["seed_0", "seed_1", "seed_2"]].mean(axis=1), rtol=1e-12, atol=1e-15):
        raise ValueError("M4 seed mean is inconsistent with its three seed forecasts")
    if not np.isfinite(seed_index[["seed_0", "seed_1", "seed_2", "seed_mean"]].to_numpy(dtype=float)).all() or (seed_index[["seed_0", "seed_1", "seed_2", "seed_mean"]] <= 0).any().any():
        raise ValueError("M4 seed forecasts must be finite and positive")
    return {"manifest": manifest, "forecasts": forecasts, "seeds": seeds, "losses": losses}


def _metric(value: float) -> str:
    return f"{value:.3g}"


def _notice_html() -> str:
    return (
        '<div class="synthetic-notice" role="note">'
        f'<strong>{html.escape(NOTICE)}</strong><br>'
        f'<span>{html.escape(CAVEAT)}</span></div>'
    )


def _svg_chart(table: pd.DataFrame, series: list[tuple[str, str, str]], title: str, ylabel: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from io import StringIO

    fig, ax = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
    for name, column, style in series:
        ax.plot(
            table["date"], table[column], label=name, color=MODEL_COLORS.get(column, "#34495e"),
            linestyle=MODEL_DASHES.get(column, "-"), marker=MODEL_MARKERS.get(column, "o"),
            markevery=max(1, len(table) // 12), markersize=3.4, linewidth=1.7,
        )
    ax.set_title(title, loc="left", fontsize=12, weight="bold")
    ax.set_xlabel("Forecast origin date")
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#dce4ef", linewidth=0.65, alpha=0.85)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, frameon=False)
    fig.autofmt_xdate()
    image = StringIO()
    fig.savefig(image, format="svg", metadata={"Date": None})
    plt.close(fig)
    svg = image.getvalue()
    accessible = html.escape(f"{title}. {len(table)} origins from {table.date.min():%Y-%m-%d} to {table.date.max():%Y-%m-%d}. Series: {', '.join(x[0] for x in series)}.", quote=True)
    svg = svg.replace("<svg ", f'<svg role="img" aria-label="{accessible}" ', 1)
    return f'<div class="chart-wrap">{svg}</div>'


def lookup_view(data: dict, as_of: str | None, model: str | None) -> tuple[str, str, pd.DataFrame]:
    forecasts = data["forecasts"]
    if not as_of or not model:
        return _notice_html(), "Choose an origin and model to see the saved forecast.", pd.DataFrame()
    date = pd.Timestamp(as_of)
    chosen = forecasts[(forecasts["date"] == date) & (forecasts["model"] == model)]
    if chosen.empty:
        return _notice_html(), "No forecast exists for that selection.", pd.DataFrame()
    all_models = forecasts[forecasts["date"] == date].copy().sort_values("model")
    if model == "M4":
        seeds = data["seeds"].loc[data["seeds"]["date"] == date].iloc[0]
        spread = f"Seed forecasts: {_metric(seeds.seed_0)}, {_metric(seeds.seed_1)}, {_metric(seeds.seed_2)}; range {_metric(min(seeds.seed_0, seeds.seed_1, seeds.seed_2))}–{_metric(max(seeds.seed_0, seeds.seed_1, seeds.seed_2))}."
    else:
        spread = ""
    row = chosen.iloc[0]
    summary = (
        f"**{row.model_label} · {date:%Y-%m-%d}**  \n"
        f"Values are 30-day cumulative variance in decimal units. Raw: **{_metric(row.raw_30d)}** · "
        f"floored: **{_metric(row.floored_30d)}** · floor applied: **{'yes' if row.floored else 'no'}** · "
        f"realised: **{_metric(row.realised_30d)}**  \n{spread}"
    )
    all_models["Forecast"] = all_models["floored_30d"].map(_metric)
    all_models["Realised"] = all_models["realised_30d"].map(_metric)
    return _notice_html(), summary, all_models[["model_label", "Forecast", "Realised"]]


def comparison_view(data: dict) -> tuple[str, str]:
    forecasts = data["forecasts"]
    table = forecasts[forecasts["model"] == "M0"][["date"]].drop_duplicates().sort_values("date")
    merged = table.merge(forecasts[["date", "model", "floored_30d", "realised_30d"]], on="date", how="left")
    wide = merged.pivot(index="date", columns="model", values="floored_30d").reset_index()
    realised = merged.drop_duplicates("date")["realised_30d"].to_numpy()
    wide["realised_30d"] = realised
    series = [("Realised", "realised_30d", "-")]
    series.extend((model, model, "-") for model in MODEL_ORDER)
    chart = _svg_chart(wide, series, "Forecast and realised 30-day variance by origin date", "30-day cumulative variance (decimal)")
    means = data["losses"].groupby(["model", "model_label"], sort=False)[["qlike", "squared_error"]].mean().reset_index()
    means["QLIKE"] = means["qlike"].map(_metric)
    means["Mean squared error"] = means["squared_error"].map(_metric)
    rows = means.set_index("model").reindex(MODEL_ORDER).reset_index()
    count = len(table)
    detail = rows[["model_label", "QLIKE", "Mean squared error"]].to_html(index=False, escape=True, classes="comparison-table", border=0)
    caption = (
        f'<p><strong>Window means — descriptive only.</strong> n = {count} complete origins, all models. '
        'Lower is the metric’s numerical direction; this table is not evidence of statistical significance or superiority. '
        'QLIKE uses floored forecasts; squared error uses raw forecasts.</p>'
        '<p>Each point compares the forecast made at date t with variance realised over the next 30 calendar days.</p>'
    )
    html_block = _notice_html() + chart + caption + detail
    return _notice_html(), html_block


def build_app(data_dir: Path = DATA_DIR):
    import gradio as gr
    import spaces

    data = load_artifact(data_dir)
    origins = sorted(data["forecasts"]["date"].dt.strftime("%Y-%m-%d").unique().tolist())
    labels = {row.model: row.model_label for row in data["forecasts"].drop_duplicates("model").itertuples()}
    css = """
    .synthetic-notice{background:#fff3cd;color:#573b00;border:1px solid #8a5b00;border-left:5px solid #8a5b00;padding:12px 15px;border-radius:8px;margin:8px 0 14px;line-height:1.5}
    .chart-wrap{overflow-x:auto;background:white;border:1px solid #d5dfeb;border-radius:8px;padding:8px;margin:10px 0}
    .chart-wrap svg{min-width:680px;max-width:100%;height:auto}
    .comparison-table{border-collapse:collapse;width:100%;font-size:.94rem}
    .comparison-table th,.comparison-table td{border-bottom:1px solid #dbe3ee;text-align:left;padding:8px}
    """
    @spaces.GPU(duration=10)
    def lookup_from_controls(date: str | None, model_name: str | None):
        return lookup_view(data, date, model_name)

    @spaces.GPU(duration=10)
    def comparison_on_load():
        return comparison_view(data)

    with gr.Blocks(title="Forecast Lab — synthetic demo", css=css, analytics_enabled=False) as demo:
        gr.Markdown("# Forecast Lab — interactive demo")
        notice = gr.HTML(_notice_html(), elem_id="persistent-synthetic-notice")
        gr.Markdown(CAVEAT)
        with gr.Tabs():
            with gr.Tab("Forecast lookup"):
                gr.Markdown("Select a saved forecast origin. The interface does not fit models or accept uploaded data.")
                with gr.Row():
                    as_of = gr.Dropdown(choices=origins, value=origins[0] if origins else None, label="Forecast origin")
                    model = gr.Dropdown(choices=[(labels[key], key) for key in MODEL_ORDER], value="M0", label="Model")
                detail = gr.Markdown()
                single = gr.Dataframe(headers=["model_label", "Forecast", "Realised"], interactive=False, label="All models at selected origin")
                as_of.change(lookup_from_controls, [as_of, model], [notice, detail, single])
                model.change(lookup_from_controls, [as_of, model], [notice, detail, single])
                demo.load(lookup_from_controls, [as_of, model], [notice, detail, single])
            with gr.Tab("Model comparison") as comparison_tab:
                compare_notice = gr.HTML(_notice_html())
                comparison = gr.HTML()
                comparison_tab.select(comparison_on_load, [], [compare_notice, comparison])
            with gr.Tab("Provenance"):
                provenance_notice = gr.HTML(_notice_html())
                manifest = data["manifest"]
                fixture_hashes = "\n".join(
                    f"- `{name}` — `{digest}`" for name, digest in manifest["fixture_files"].items()
                )
                package_versions = ", ".join(
                    f"`{name} {value}`" for name, value in sorted(manifest["package_versions"].items())
                )
                gr.Markdown(
                    f"**Builder source commit:** `{manifest['source_commit']}`  \n"
                    f"**Fixture:** `{manifest['fixture_id']}` · generator "
                    f"`{manifest['fixture_generator']['name']} {manifest['fixture_generator']['version']}` · "
                    f"seed `{manifest['fixture_generator']['seed']}`  \n"
                    f"**Horizon:** {manifest['horizon_days']} calendar days · "
                    f"**Origins:** {manifest['forecast_origins']['first_origin']} to "
                    f"{manifest['forecast_origins']['last_origin']} · n={manifest['forecast_origins']['test_origins']}  \n"
                    f"**Synthetic floor:** F_min = `{manifest['f_min']:.6g}` · {manifest['f_min_rule']}  \n"
                    f"**Packages:** {package_versions}  \n\n"
                    f"**Simulator interpretation:** {manifest['data_generating_process']['interpretation']}  \n\n"
                    f"**Input SHA-256**  \n{fixture_hashes}"
                )
    demo.queue(max_size=16, default_concurrency_limit=1)
    return demo


if __name__ == "__main__":
    build_app().launch(server_name="0.0.0.0", server_port=7860, debug=False, show_error=False)
