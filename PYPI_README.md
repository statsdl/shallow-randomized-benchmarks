[![Feature - Shallow Randomized Architectures](https://img.shields.io/badge/Feature-Shallow%20Randomized%20Architectures-blue)](https://github.com/statsdl/shallow-randomized-benchmarks)
[![GitHub last commit](https://img.shields.io/github/last-commit/statsdl/shallow-randomized-benchmarks)](https://github.com/statsdl/shallow-randomized-benchmarks/commits/main)
[![Python Version](https://img.shields.io/pypi/pyversions/shallow-randomized-benchmarks)](https://pypi.org/project/shallow-randomized-benchmarks/)
[![License](https://img.shields.io/pypi/l/shallow-randomized-benchmarks)](https://github.com/statsdl/shallow-randomized-benchmarks/blob/main/LICENSE)

A rich documentation and generated benchmark report are available in the GitHub repository.

# shallow-randomized-benchmarks

Benchmark suite for RVFL, ELM, ESN, BLS, SCN, random kitchen sinks, randomized anomaly detection, and conformal uncertainty wrappers.

This package provides implementations and reproducible comparisons across regression, classification, anomaly detection, time-series forecasting, and uncertainty quantification.

## Key Features

- **RVFL and ELM**: Randomized hidden-layer networks with regularized readouts.
- **BLS**: Broad Learning System with random feature windows and enhancement nodes.
- **ESN**: Echo State Network with random reservoir dynamics.
- **SCN**: Compact stochastic configuration network-style node selection.
- **RKS-Ridge**: Random Fourier feature ridge models.
- **Anomaly Detection**: Randomized-feature anomaly detector.
- **Uncertainty Quantification**: Split-conformal wrappers for regression and classification.
- **Benchmark Reports**: CSV tables, heatmaps, rank plots, and GitHub-rendered result reports.

## Installation

```bash
git clone https://github.com/statsdl/shallow-randomized-benchmarks.git
cd shallow-randomized-benchmarks
pip install -e ".[dev]"
```

Using PyPI:

```bash
pip install shallow-randomized-benchmarks
```

## Usage

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from shallow_randomized_benchmarks import RVFLRegressor, ConformalRegressor

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

base = RVFLRegressor(n_hidden=80, random_state=0)
model = ConformalRegressor(base, alpha=0.1, random_state=0)
model.fit(X_train, y_train)

pred = model.predict(X_test)
lo, hi = model.predict_interval(X_test)
```

Run the benchmark:

```bash
python examples/run_benchmarks.py --outdir docs/results --fast
```

## Implemented Architectures

- `RVFLRegressor`, `RVFLClassifier`
- `ELMRegressor`, `ELMClassifier`
- `BLSRegressor`, `BLSClassifier`
- `ESNRegressor`, `ESNClassifier`
- `SCNRegressor`, `SCNClassifier`
- `RKSRegressor`, `RKSClassifier`
- `RandomFeatureAnomalyDetector`
- `ConformalRegressor`, `ConformalClassifier`

## License

This project is licensed under the MIT License.
