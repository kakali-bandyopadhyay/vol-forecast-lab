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
suggested_hardware: cpu-basic
pinned: true
startup_duration_timeout: 10m
short_description: Synthetic M0–M4 variance forecasting demo
---

# Forecast Lab — interactive demo

This read-only demo explores precomputed forecasts from the repository's synthetic fixture. It does not fit models at runtime and does not contain market data.

> **SYNTHETIC — not market data. Research demonstration only; not investment advice or a trading system.**
>
> Generator: GARCH(1,1). VIX is a noisy, scaled observation of latent variance. Rankings reflect this simulator, not market evidence.

Choose one saved forecast origin or compare the five model series over the fixed synthetic test window. Each origin compares a forecast made at date *t* with variance realised over the next 30 calendar days. QLIKE uses floored forecasts; squared error uses raw forecasts. Window means are descriptive only.

The forecast tables are generated from the checked-in synthetic fixture using the model code and loss definitions in this repository. The complete source commit, fixture hashes, generator details, and output hashes are shown in the app's provenance section.
