from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .anomaly import RandomFeatureAnomalyDetector
from .datasets import all_dataset_groups
from .metrics import anomaly_metrics, classification_metrics, regression_metrics, rmse, mae, mape
from .models import (
    BLSClassifier,
    BLSRegressor,
    ELMClassifier,
    ELMRegressor,
    ESNClassifier,
    ESNRegressor,
    RKSClassifier,
    RKSRegressor,
    RVFLClassifier,
    RVFLRegressor,
    SCNClassifier,
    SCNRegressor,
)
from .time_series import make_lagged_matrix, smape
from .uncertainty import ConformalRegressor


RANDOM_STATE = 42


def model_suite(task: str, fast: bool = True):
    if fast:
        h, res, scn_nodes, cand, rks = 48, 60, 36, 10, 80
    else:
        h, res, scn_nodes, cand, rks = 140, 160, 100, 25, 220

    if task == "regression" or task == "time_series" or task == "uncertainty":
        return {
            "RVFL": RVFLRegressor(n_hidden=h, activation="tanh", alpha=1e-2, random_state=RANDOM_STATE),
            "ELM": ELMRegressor(n_hidden=h, activation="tanh", alpha=1e-2, random_state=RANDOM_STATE),
            "BLS": BLSRegressor(n_windows=4, n_features_per_window=max(8, h // 4), n_enhancement=h, alpha=1e-2, random_state=RANDOM_STATE),
            "ESN": ESNRegressor(n_reservoir=res, alpha=1e-2, random_state=RANDOM_STATE),
            "SCN": SCNRegressor(n_nodes=scn_nodes, candidate_pool=cand, alpha=1e-2, random_state=RANDOM_STATE),
            "RKS-Ridge": RKSRegressor(n_components=rks, alpha=1e-2, random_state=RANDOM_STATE),
        }

    if task == "classification":
        return {
            "RVFL": RVFLClassifier(n_hidden=h, activation="tanh", alpha=1e-2, random_state=RANDOM_STATE),
            "ELM": ELMClassifier(n_hidden=h, activation="tanh", alpha=1e-2, random_state=RANDOM_STATE),
            "BLS": BLSClassifier(n_windows=4, n_features_per_window=max(8, h // 4), n_enhancement=h, alpha=1e-2, random_state=RANDOM_STATE),
            "ESN": ESNClassifier(n_reservoir=res, alpha=1e-2, random_state=RANDOM_STATE),
            "SCN": SCNClassifier(n_nodes=scn_nodes, candidate_pool=cand, alpha=1e-2, random_state=RANDOM_STATE),
            "RKS-Ridge": RKSClassifier(n_components=rks, alpha=1e-2, random_state=RANDOM_STATE),
        }

    if task == "anomaly":
        return {
            "RFAD-tanh": RandomFeatureAnomalyDetector(n_hidden=h * 2, activation="tanh", contamination=0.10, random_state=RANDOM_STATE),
            "RFAD-relu": RandomFeatureAnomalyDetector(n_hidden=h * 2, activation="relu", contamination=0.10, random_state=RANDOM_STATE + 1),
            "RFAD-sine": RandomFeatureAnomalyDetector(n_hidden=h * 2, activation="sine", contamination=0.10, random_state=RANDOM_STATE + 2),
            "IsolationForest": IsolationForest(n_estimators=100 if fast else 250, contamination=0.10, random_state=RANDOM_STATE),
        }

    raise ValueError(f"Unknown task: {task}")


def _safe_fit_predict(model, X_train, y_train, X_test):
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - start
    start = time.perf_counter()
    pred = model.predict(X_test)
    predict_time = time.perf_counter() - start
    return pred, fit_time, predict_time


def run_regression(max_samples=1200, fast=True):
    rows = []
    for ds in all_dataset_groups(max_samples=max_samples)["regression"]:
        X, y = ds.X, ds.y
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=RANDOM_STATE)
        for name, model in model_suite("regression", fast=fast).items():
            try:
                pred, fit_time, pred_time = _safe_fit_predict(model, X_train, y_train, X_test)
                vals = regression_metrics(y_test, pred)
                vals.update({"Task": "Regression", "Dataset": ds.name, "Model": name, "FitTime": fit_time, "PredictTime": pred_time})
                rows.append(vals)
            except Exception as exc:
                rows.append({"Task": "Regression", "Dataset": ds.name, "Model": name, "Error": str(exc)})
    return pd.DataFrame(rows)


def run_classification(max_samples=1200, fast=True):
    rows = []
    for ds in all_dataset_groups(max_samples=max_samples)["classification"]:
        X, y = ds.X, ds.y
        stratify = y if len(np.unique(y)) > 1 and min(np.bincount(y.astype(int))) >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=stratify)
        for name, model in model_suite("classification", fast=fast).items():
            try:
                pred, fit_time, pred_time = _safe_fit_predict(model, X_train, y_train, X_test)
                vals = classification_metrics(y_test, pred)
                vals.update({"Task": "Classification", "Dataset": ds.name, "Model": name, "FitTime": fit_time, "PredictTime": pred_time})
                rows.append(vals)
            except Exception as exc:
                rows.append({"Task": "Classification", "Dataset": ds.name, "Model": name, "Error": str(exc)})
    return pd.DataFrame(rows)


def run_anomaly(max_samples=1200, fast=True):
    rows = []
    for ds in all_dataset_groups(max_samples=max_samples)["anomaly"]:
        X, y = ds.X, ds.y.astype(int)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.35, random_state=RANDOM_STATE, stratify=y)
        # fit unsupervised models primarily on normal training points
        X_fit = X_train[y_train == 0]
        if len(X_fit) < 10:
            X_fit = X_train
        contamination = float(np.clip(y_train.mean(), 0.02, 0.35))
        for name, model in model_suite("anomaly", fast=fast).items():
            try:
                if hasattr(model, "contamination"):
                    model.set_params(contamination=contamination)
                start = time.perf_counter()
                model.fit(X_fit)
                fit_time = time.perf_counter() - start
                start = time.perf_counter()
                if hasattr(model, "score_samples"):
                    raw_scores = model.score_samples(X_test)
                    # sklearn IsolationForest scores higher for normal; invert it.
                    scores = -raw_scores if name == "IsolationForest" else raw_scores
                else:
                    scores = model.decision_function(X_test)
                labels = model.predict(X_test)
                pred_time = time.perf_counter() - start
                vals = anomaly_metrics(y_test, scores, labels)
                vals.update({"Task": "Anomaly", "Dataset": ds.name, "Model": name, "FitTime": fit_time, "PredictTime": pred_time, "Contamination": contamination})
                rows.append(vals)
            except Exception as exc:
                rows.append({"Task": "Anomaly", "Dataset": ds.name, "Model": name, "Error": str(exc)})
    return pd.DataFrame(rows)


def run_time_series(fast=True, look_back=12):
    rows = []
    forecast_rows = []
    for ds in all_dataset_groups()["time_series"]:
        y_series = np.asarray(ds.y, dtype=float)
        y_series = y_series[np.isfinite(y_series)]
        if len(y_series) > 800:
            y_series = y_series[-800:]
        # stabilize scale for very large series
        scaler = StandardScaler()
        y_scaled = scaler.fit_transform(y_series.reshape(-1, 1)).ravel()
        X, y = make_lagged_matrix(y_scaled, look_back=look_back, horizon=1)
        split = max(int(0.70 * len(y)), look_back + 2)
        X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]
        for name, model in model_suite("time_series", fast=fast).items():
            try:
                pred, fit_time, pred_time = _safe_fit_predict(model, X_train, y_train, X_test)
                vals = regression_metrics(y_test, pred)
                vals["SMAPE"] = smape(y_test, pred)
                vals.update({"Task": "Time Series", "Dataset": ds.name, "Model": name, "FitTime": fit_time, "PredictTime": pred_time})
                rows.append(vals)
                for i, (yy, pp) in enumerate(zip(y_test[:120], np.asarray(pred).ravel()[:120])):
                    forecast_rows.append({"Dataset": ds.name, "Model": name, "Step": i, "Actual": yy, "Forecast": pp})
            except Exception as exc:
                rows.append({"Task": "Time Series", "Dataset": ds.name, "Model": name, "Error": str(exc)})
    return pd.DataFrame(rows), pd.DataFrame(forecast_rows)


def run_uncertainty(max_samples=1200, fast=True, alpha=0.10):
    rows = []
    for ds in all_dataset_groups(max_samples=max_samples)["uncertainty"]:
        X, y = ds.X, ds.y
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=RANDOM_STATE)
        # Avoid SCN to keep interval benchmark compact.
        models = {k: v for k, v in model_suite("uncertainty", fast=fast).items() if k in {"RVFL", "ELM", "BLS", "RKS-Ridge"}}
        for name, base in models.items():
            try:
                conformal = ConformalRegressor(base, alpha=alpha, calibration_fraction=0.25, random_state=RANDOM_STATE)
                start = time.perf_counter()
                conformal.fit(X_train, y_train)
                fit_time = time.perf_counter() - start
                start = time.perf_counter()
                pred = conformal.predict(X_test)
                lo, hi = conformal.predict_interval(X_test)
                pred_time = time.perf_counter() - start
                coverage = float(np.mean((y_test >= lo) & (y_test <= hi)))
                width = float(np.mean(hi - lo))
                vals = regression_metrics(y_test, pred)
                vals.update({
                    "Task": "Uncertainty",
                    "Dataset": ds.name,
                    "Model": name,
                    "Coverage": coverage,
                    "AvgWidth": width,
                    "Alpha": alpha,
                    "FitTime": fit_time,
                    "PredictTime": pred_time,
                })
                rows.append(vals)
            except Exception as exc:
                rows.append({"Task": "Uncertainty", "Dataset": ds.name, "Model": name, "Error": str(exc)})
    return pd.DataFrame(rows)


def _rank_table(df: pd.DataFrame, metric: str, higher_is_better: bool = False):
    if df.empty or metric not in df.columns:
        return pd.DataFrame()
    d = df.dropna(subset=[metric]).copy()
    d[metric] = pd.to_numeric(d[metric], errors="coerce")
    d = d.dropna(subset=[metric])
    d[f"{metric}_rank"] = d.groupby(["Task", "Dataset"])[metric].rank(ascending=not higher_is_better, method="average")
    return d.groupby(["Task", "Model"], as_index=False)[f"{metric}_rank"].mean()


def compute_average_ranks(all_results: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = []
    rank_specs = [
        ("regression", "RMSE", False),
        ("regression", "MAE", False),
        ("classification", "Accuracy", True),
        ("classification", "MacroF1", True),
        ("anomaly", "ROC_AUC", True),
        ("anomaly", "AveragePrecision", True),
        ("time_series", "RMSE", False),
        ("time_series", "SMAPE", False),
        ("uncertainty", "Coverage", True),
        ("uncertainty", "AvgWidth", False),
    ]
    for task, metric, hib in rank_specs:
        df = all_results.get(task, pd.DataFrame())
        r = _rank_table(df, metric, higher_is_better=hib)
        if not r.empty:
            r = r.rename(columns={f"{metric}_rank": f"{task}_{metric}_rank"})
            frames.append(r)
    if not frames:
        return pd.DataFrame()
    merged = frames[0]
    for r in frames[1:]:
        merged = pd.merge(merged, r, on=["Task", "Model"], how="outer")
    rank_cols = [c for c in merged.columns if c.endswith("_rank")]
    merged["AverageRank"] = merged[rank_cols].mean(axis=1)
    summary = merged.groupby("Model", as_index=False)["AverageRank"].mean().sort_values("AverageRank")
    summary.insert(0, "FinalRank", range(1, len(summary) + 1))
    return summary


def save_csvs(outdir: Path, results: Dict[str, pd.DataFrame], ts_forecasts: pd.DataFrame):
    outdir.mkdir(parents=True, exist_ok=True)
    for name, df in results.items():
        df.to_csv(outdir / f"{name}_results.csv", index=False)
    if not ts_forecasts.empty:
        ts_forecasts.to_csv(outdir / "time_series_forecasts.csv", index=False)
    combined = pd.concat([df for df in results.values() if not df.empty], ignore_index=True, sort=False)
    combined.to_csv(outdir / "all_results.csv", index=False)
    ranks = compute_average_ranks(results)
    ranks.to_csv(outdir / "average_ranks.csv", index=False)
    return combined, ranks


def _safe_metric_df(df: pd.DataFrame, metric: str):
    if df.empty or metric not in df.columns:
        return pd.DataFrame()
    d = df.copy()
    d[metric] = pd.to_numeric(d[metric], errors="coerce")
    d = d.dropna(subset=[metric])
    return d


def savefig(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


def make_plots(outdir: Path, results: Dict[str, pd.DataFrame], ts_forecasts: pd.DataFrame, ranks: pd.DataFrame):
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plot_specs = [
        ("regression", "RMSE", "Regression RMSE by Dataset and Model", "regression_rmse_heatmap.png", False),
        ("classification", "Accuracy", "Classification Accuracy by Dataset and Model", "classification_accuracy_heatmap.png", True),
        ("anomaly", "ROC_AUC", "Anomaly Detection ROC-AUC by Dataset and Model", "anomaly_roc_auc_heatmap.png", True),
        ("time_series", "RMSE", "Time-Series Forecasting RMSE by Dataset and Model", "time_series_rmse_heatmap.png", False),
        ("uncertainty", "Coverage", "Conformal Coverage by Dataset and Model", "uncertainty_coverage_heatmap.png", True),
        ("uncertainty", "AvgWidth", "Conformal Average Width by Dataset and Model", "uncertainty_width_heatmap.png", False),
    ]

    for task, metric, title, filename, hib in plot_specs:
        df = _safe_metric_df(results.get(task, pd.DataFrame()), metric)
        if df.empty:
            continue
        pivot = df.pivot_table(index="Dataset", columns="Model", values=metric, aggfunc="mean")
        plt.figure(figsize=(max(10, 1.2 * pivot.shape[1] + 3), max(4, 0.65 * pivot.shape[0] + 2)))
        cmap = "viridis" if hib else "magma_r"
        sns.heatmap(pivot, annot=True, fmt=".3g", cmap=cmap, linewidths=0.5, cbar_kws={"shrink": 0.75})
        plt.title(title, fontsize=15, fontweight="bold")
        plt.xlabel("")
        plt.ylabel("")
        plt.xticks(rotation=45, ha="right")
        savefig(figdir / filename)

    if not ranks.empty:
        plt.figure(figsize=(10, max(4, 0.45 * len(ranks))))
        sns.barplot(data=ranks.sort_values("AverageRank"), x="AverageRank", y="Model", color="steelblue")
        plt.title("Overall Average Rank Across Tasks", fontsize=15, fontweight="bold")
        plt.xlabel("Average rank; lower is better")
        plt.ylabel("Model")
        savefig(figdir / "overall_average_rank.png")

    # Regression/time-series distribution plots
    for task, metric, filename, title in [
        ("regression", "RMSE", "regression_rmse_boxplot.png", "Regression RMSE Distribution"),
        ("time_series", "SMAPE", "time_series_smape_boxplot.png", "Time-Series SMAPE Distribution"),
        ("uncertainty", "AvgWidth", "uncertainty_width_boxplot.png", "Conformal Interval Width Distribution"),
    ]:
        df = _safe_metric_df(results.get(task, pd.DataFrame()), metric)
        if df.empty:
            continue
        plt.figure(figsize=(11, 5.5))
        sns.boxplot(data=df, x="Model", y=metric)
        sns.stripplot(data=df, x="Model", y=metric, color="black", alpha=0.45, size=3)
        plt.title(title, fontsize=15, fontweight="bold")
        plt.xticks(rotation=45, ha="right")
        savefig(figdir / filename)

    if not ts_forecasts.empty:
        for dataset, sub in ts_forecasts.groupby("Dataset"):
            # Choose top 3 models by RMSE in that dataset.
            ts_metrics = results.get("time_series", pd.DataFrame())
            if not ts_metrics.empty and "RMSE" in ts_metrics.columns:
                top_models = ts_metrics[ts_metrics["Dataset"] == dataset].sort_values("RMSE")["Model"].head(3).tolist()
            else:
                top_models = sub["Model"].drop_duplicates().head(3).tolist()
            d = sub[sub["Model"].isin(top_models)]
            plt.figure(figsize=(12, 5.5))
            actual = d.groupby("Step")["Actual"].first().reset_index()
            plt.plot(actual["Step"], actual["Actual"], label="Actual", linewidth=2.2)
            for model, msub in d.groupby("Model"):
                plt.plot(msub["Step"], msub["Forecast"], label=model, linewidth=1.3)
            plt.title(f"{dataset}: Actual vs Forecast", fontsize=15, fontweight="bold")
            plt.xlabel("Test step")
            plt.ylabel("Standardized value")
            plt.legend()
            savefig(figdir / f"timeseries_{dataset}_forecast.png")


def _markdown_table(df: pd.DataFrame, max_rows: int = 30):
    if df.empty:
        return "No table available."
    d = df.head(max_rows).copy()
    for c in d.columns:
        if pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.4g}")
    return d.to_markdown(index=False)


def write_results_readme(outdir: Path, results: Dict[str, pd.DataFrame], ranks: pd.DataFrame):
    figdir = outdir / "figures"
    lines = []
    lines.append("# Benchmark Results")
    lines.append("")
    lines.append("This report is generated from five real datasets for each major evaluation setting: regression, classification, anomaly detection, time-series forecasting, and conformal uncertainty estimation.")
    lines.append("")
    lines.append("## Visual Summary")
    lines.append("")
    for fig in sorted(figdir.glob("*.png")):
        title = fig.stem.replace("_", " ").title()
        rel = fig.relative_to(outdir).as_posix()
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"![{title}]({rel})")
        lines.append("")

    lines.append("## Average Rank Summary")
    lines.append("")
    lines.append("Lower average rank indicates stronger overall performance across the available tasks and datasets.")
    lines.append("")
    lines.append(_markdown_table(ranks))
    lines.append("")
    lines.append("## Task-Level Notes")
    lines.append("")
    lines.append("- **Regression**: RMSE, MAE, and MAPE quantify point-forecast accuracy on real tabular regression datasets.")
    lines.append("- **Classification**: Accuracy and macro-F1 summarize multi-class and binary classification behavior.")
    lines.append("- **Anomaly detection**: ROC-AUC, average precision, and F1 evaluate randomized feature anomaly scoring against real class-derived anomaly labels.")
    lines.append("- **Time series**: Lagged one-step forecasting evaluates how shallow randomized models handle sequential dependence.")
    lines.append("- **Uncertainty**: Split-conformal wrappers evaluate empirical coverage and interval width.")
    lines.append("")
    lines.append("## CSV Files")
    lines.append("")
    for csv in sorted(outdir.glob("*.csv")):
        lines.append(f"- `{csv.name}`")
    lines.append("")
    (outdir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def write_root_readme(root: Path, outdir: Path, ranks: pd.DataFrame):
    lines = []
    lines.append("# Shallow Randomized Benchmarks")
    lines.append("")
    lines.append("Benchmark suite for shallow randomized neural architectures across regression, classification, anomaly detection, time-series forecasting, and uncertainty quantification.")
    lines.append("")
    lines.append("The repository implements and compares RVFL, ELM, ESN, BLS, SCN, and random kitchen sinks style models. Results are generated on at least five real datasets for each major task and rendered directly in the GitHub interface.")
    lines.append("")
    lines.append("## Implemented Architectures")
    lines.append("")
    lines.append("- **RVFL**: Random Vector Functional Link networks with direct input-output links.")
    lines.append("- **ELM**: Extreme Learning Machines with randomized hidden layers and ridge readouts.")
    lines.append("- **BLS**: Broad Learning System with randomized feature windows and enhancement nodes.")
    lines.append("- **ESN**: Echo State Network with fixed random reservoir and learned readout.")
    lines.append("- **SCN**: Stochastic Configuration Network-style incremental random-node selection.")
    lines.append("- **RKS-Ridge**: Random kitchen sinks / random Fourier feature ridge models.")
    lines.append("- **RFAD**: Randomized-feature anomaly detector.")
    lines.append("- **Conformal wrappers**: Split-conformal intervals and prediction sets for uncertainty estimation.")
    lines.append("")
    lines.append("## Tasks and Datasets")
    lines.append("")
    lines.append("| Task | Real datasets included |")
    lines.append("|---|---|")
    lines.append("| Regression | Diabetes, Linnerud Weight, Linnerud Waist, Linnerud Pulse, Wine Alcohol |")
    lines.append("| Classification | Iris, Wine, Breast Cancer, Digits, Diabetes Risk Tertile |")
    lines.append("| Anomaly Detection | Iris Setosa, Wine Class 2, Breast Cancer Malignant, Digits Zero, Diabetes High Progression |")
    lines.append("| Time Series | Sunspots, Nile, CO2, US Real GDP, El Niño Temperature |")
    lines.append("| Uncertainty | Same five real regression datasets with split-conformal intervals |")
    lines.append("")
    lines.append("## Installation")
    lines.append("")
    lines.append("```bash")
    lines.append("git clone https://github.com/statsdl/shallow-randomized-benchmarks.git")
    lines.append("cd shallow-randomized-benchmarks")
    lines.append("python3 -m venv .venv")
    lines.append("source .venv/bin/activate")
    lines.append("python -m pip install --upgrade pip")
    lines.append("python -m pip install -e \".[dev]\"")
    lines.append("```")
    lines.append("")
    lines.append("## Run the Complete Benchmark")
    lines.append("")
    lines.append("```bash")
    lines.append("python examples/run_benchmarks.py --outdir docs/results --fast")
    lines.append("```")
    lines.append("")
    lines.append("Use `--full` instead of `--fast` for a larger hidden-layer benchmark.")
    lines.append("")
    lines.append("## Results in GitHub Interface")
    lines.append("")
    lines.append("The generated plots and summary tables are displayed in [`docs/results/README.md`](docs/results/README.md). Key figures are shown below.")
    lines.append("")
    for fig in sorted((outdir / "figures").glob("*.png"))[:10]:
        title = fig.stem.replace("_", " ").title()
        rel = fig.as_posix() if not fig.is_absolute() else fig.relative_to(root).as_posix()
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"![{title}]({rel})")
        lines.append("")
    lines.append("## Overall Average Rank")
    lines.append("")
    lines.append(_markdown_table(ranks, max_rows=20))
    lines.append("")
    lines.append("## Discussion")
    lines.append("")
    lines.append("The benchmark emphasizes that shallow randomized methods can be competitive across a wide range of small-to-medium tabular and time-series problems when the randomized representation and ridge readout are properly scaled. RVFL and BLS often benefit from direct links and broader feature expansions, while ESN is useful when sequential structure is represented through lagged inputs or reservoir states. SCN provides a more selective random-node construction, and RKS-Ridge offers a kernel-style randomized baseline. The conformal uncertainty results should be interpreted jointly: good models require both reliable coverage and compact intervals.")
    lines.append("")
    lines.append("## Conclusion")
    lines.append("")
    lines.append("This repository provides a reproducible framework for comparing shallow randomized architectures across point prediction, classification, anomaly detection, sequential forecasting, and uncertainty estimation. The average-rank summary should be used together with task-specific heatmaps because no single architecture is universally dominant across every dataset and metric.")
    lines.append("")
    lines.append("## License")
    lines.append("")
    lines.append("This project is licensed under the MIT License.")
    lines.append("")
    (root / "README.md").write_text("\n".join(lines), encoding="utf-8")


def run_all(outdir: str | Path = "docs/results", fast: bool = True, max_samples: int = 1200, alpha: float = 0.10):
    outdir = Path(outdir)
    results = {}
    results["regression"] = run_regression(max_samples=max_samples, fast=fast)
    results["classification"] = run_classification(max_samples=max_samples, fast=fast)
    results["anomaly"] = run_anomaly(max_samples=max_samples, fast=fast)
    ts_df, ts_forecasts = run_time_series(fast=fast)
    results["time_series"] = ts_df
    results["uncertainty"] = run_uncertainty(max_samples=max_samples, fast=fast, alpha=alpha)
    combined, ranks = save_csvs(outdir, results, ts_forecasts)
    make_plots(outdir, results, ts_forecasts, ranks)
    write_results_readme(outdir, results, ranks)
    write_root_readme(Path.cwd(), outdir, ranks)
    return results, ranks
