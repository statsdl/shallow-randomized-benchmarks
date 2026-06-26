# Shallow Randomized Benchmarks

Benchmark suite for shallow randomized neural architectures across regression, classification, anomaly detection, time-series forecasting, and uncertainty quantification.

The repository implements and compares RVFL, ELM, ESN, BLS, SCN, and random kitchen sinks style models. Results are generated on at least five real datasets for each major task and rendered directly in the GitHub interface.

## Implemented Architectures

- **RVFL**: Random Vector Functional Link networks with direct input-output links.
- **ELM**: Extreme Learning Machines with randomized hidden layers and ridge readouts.
- **BLS**: Broad Learning System with randomized feature windows and enhancement nodes.
- **ESN**: Echo State Network with fixed random reservoir and learned readout.
- **SCN**: Stochastic Configuration Network-style incremental random-node selection.
- **RKS-Ridge**: Random kitchen sinks / random Fourier feature ridge models.
- **RFAD**: Randomized-feature anomaly detector.
- **Conformal wrappers**: Split-conformal intervals and prediction sets for uncertainty estimation.

## Tasks and Datasets

| Task | Real datasets included |
|---|---|
| Regression | Diabetes, Linnerud Weight, Linnerud Waist, Linnerud Pulse, Wine Alcohol |
| Classification | Iris, Wine, Breast Cancer, Digits, Diabetes Risk Tertile |
| Anomaly Detection | Iris Setosa, Wine Class 2, Breast Cancer Malignant, Digits Zero, Diabetes High Progression |
| Time Series | Sunspots, Nile, CO2, US Real GDP, El Niño Temperature |
| Uncertainty | Same five real regression datasets with split-conformal intervals |

## Installation

```bash
git clone https://github.com/statsdl/shallow-randomized-benchmarks.git
cd shallow-randomized-benchmarks
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Run the Complete Benchmark

```bash
python examples/run_benchmarks.py --outdir docs/results --fast
```

Use `--full` instead of `--fast` for a larger hidden-layer benchmark.

## Results in GitHub Interface

The generated plots and summary tables are displayed in [`docs/results/README.md`](docs/results/README.md). Key figures are shown below.

### Anomaly Roc Auc Heatmap

![Anomaly Roc Auc Heatmap](docs/results/figures/anomaly_roc_auc_heatmap.png)

### Classification Accuracy Heatmap

![Classification Accuracy Heatmap](docs/results/figures/classification_accuracy_heatmap.png)

### Overall Average Rank

![Overall Average Rank](docs/results/figures/overall_average_rank.png)

### Regression Rmse Boxplot

![Regression Rmse Boxplot](docs/results/figures/regression_rmse_boxplot.png)

### Regression Rmse Heatmap

![Regression Rmse Heatmap](docs/results/figures/regression_rmse_heatmap.png)

### Time Series Rmse Heatmap

![Time Series Rmse Heatmap](docs/results/figures/time_series_rmse_heatmap.png)

### Time Series Smape Boxplot

![Time Series Smape Boxplot](docs/results/figures/time_series_smape_boxplot.png)

### Timeseries Co2 Forecast

![Timeseries Co2 Forecast](docs/results/figures/timeseries_co2_forecast.png)

### Timeseries Elnino Temperature Forecast

![Timeseries Elnino Temperature Forecast](docs/results/figures/timeseries_elnino_temperature_forecast.png)

### Timeseries Macro Realgdp Forecast

![Timeseries Macro Realgdp Forecast](docs/results/figures/timeseries_macro_realgdp_forecast.png)

## Overall Average Rank

|   FinalRank | Model           |   AverageRank |
|------------:|:----------------|--------------:|
|           1 | IsolationForest |         1.4   |
|           2 | RFAD-relu       |         2     |
|           3 | ESN             |         2.217 |
|           4 | RVFL            |         3.038 |
|           5 | RFAD-sine       |         3.1   |
|           6 | ELM             |         3.188 |
|           7 | SCN             |         3.433 |
|           8 | RFAD-tanh       |         3.5   |
|           9 | RKS-Ridge       |         3.862 |
|          10 | BLS             |         3.925 |

## Discussion

The benchmark emphasizes that shallow randomized methods can be competitive across a wide range of small-to-medium tabular and time-series problems when the randomized representation and ridge readout are properly scaled. RVFL and BLS often benefit from direct links and broader feature expansions, while ESN is useful when sequential structure is represented through lagged inputs or reservoir states. SCN provides a more selective random-node construction, and RKS-Ridge offers a kernel-style randomized baseline. The conformal uncertainty results should be interpreted jointly: good models require both reliable coverage and compact intervals.

## Conclusion

This repository provides a reproducible framework for comparing shallow randomized architectures across point prediction, classification, anomaly detection, sequential forecasting, and uncertainty estimation. The average-rank summary should be used together with task-specific heatmaps because no single architecture is universally dominant across every dataset and metric.

## License

This project is licensed under the MIT License.
