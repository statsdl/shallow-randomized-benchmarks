# Benchmark Results

This report is generated from five real datasets for each major evaluation setting: regression, classification, anomaly detection, time-series forecasting, and conformal uncertainty estimation.

## Visual Summary

### Anomaly Roc Auc Heatmap

![Anomaly Roc Auc Heatmap](figures/anomaly_roc_auc_heatmap.png)

### Classification Accuracy Heatmap

![Classification Accuracy Heatmap](figures/classification_accuracy_heatmap.png)

### Overall Average Rank

![Overall Average Rank](figures/overall_average_rank.png)

### Regression Rmse Boxplot

![Regression Rmse Boxplot](figures/regression_rmse_boxplot.png)

### Regression Rmse Heatmap

![Regression Rmse Heatmap](figures/regression_rmse_heatmap.png)

### Time Series Rmse Heatmap

![Time Series Rmse Heatmap](figures/time_series_rmse_heatmap.png)

### Time Series Smape Boxplot

![Time Series Smape Boxplot](figures/time_series_smape_boxplot.png)

### Timeseries Co2 Forecast

![Timeseries Co2 Forecast](figures/timeseries_co2_forecast.png)

### Timeseries Elnino Temperature Forecast

![Timeseries Elnino Temperature Forecast](figures/timeseries_elnino_temperature_forecast.png)

### Timeseries Macro Realgdp Forecast

![Timeseries Macro Realgdp Forecast](figures/timeseries_macro_realgdp_forecast.png)

### Timeseries Nile Forecast

![Timeseries Nile Forecast](figures/timeseries_nile_forecast.png)

### Timeseries Sunspots Forecast

![Timeseries Sunspots Forecast](figures/timeseries_sunspots_forecast.png)

### Uncertainty Coverage Heatmap

![Uncertainty Coverage Heatmap](figures/uncertainty_coverage_heatmap.png)

### Uncertainty Width Boxplot

![Uncertainty Width Boxplot](figures/uncertainty_width_boxplot.png)

### Uncertainty Width Heatmap

![Uncertainty Width Heatmap](figures/uncertainty_width_heatmap.png)

## Average Rank Summary

Lower average rank indicates stronger overall performance across the available tasks and datasets.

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

## Task-Level Notes

- **Regression**: RMSE, MAE, and MAPE quantify point-forecast accuracy on real tabular regression datasets.
- **Classification**: Accuracy and macro-F1 summarize multi-class and binary classification behavior.
- **Anomaly detection**: ROC-AUC, average precision, and F1 evaluate randomized feature anomaly scoring against real class-derived anomaly labels.
- **Time series**: Lagged one-step forecasting evaluates how shallow randomized models handle sequential dependence.
- **Uncertainty**: Split-conformal wrappers evaluate empirical coverage and interval width.

## CSV Files

- `all_results.csv`
- `anomaly_results.csv`
- `average_ranks.csv`
- `classification_results.csv`
- `regression_results.csv`
- `time_series_forecasts.csv`
- `time_series_results.csv`
- `uncertainty_results.csv`
