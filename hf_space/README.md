---
title: Forecast Lab — Synthetic Forecast Explorer
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
license: mit
pinned: true
startup_duration_timeout: 10m
short_description: Compare five synthetic 30-day volatility forecasts
---

# Forecast Lab — interactive demo

Explore precomputed 30-day variance forecasts from five models (M0–M4). Compare each forecast with the variance later realised, review descriptive QLIKE and squared-error summaries, and inspect artifact provenance.

> **SYNTHETIC — not market data. Research demonstration only; not investment advice or a trading system.**
>
> Generator: GARCH(1,1). VIX is a noisy, scaled observation of latent variance. Rankings reflect this simulator, not market evidence.

Choose a saved forecast origin or compare the five model series over the fixed test window. Each origin compares a forecast made at date *t* with variance realised over the next 30 calendar days. QLIKE uses floored forecasts; squared error uses raw forecasts. Window means are descriptive only, not evidence of statistical significance or model superiority.

Interactive callbacks run on ZeroGPU to support this account's available Space hardware. The callbacks only read and chart saved artifacts; they do not run model fitting or GPU computations. Each callback has a 10-second maximum allocation to limit quota use, but interactions still use ZeroGPU quota and may wait for allocation. Hugging Face may require sign-in; anonymous users have a smaller daily quota.

The forecast tables are generated from the checked-in synthetic fixture using the model code and loss definitions in this repository. The complete source commit, fixture hashes, generator details, and output hashes are shown in the app's provenance section.

This read-only demo contains no licensed market series and does not fit models at runtime.
