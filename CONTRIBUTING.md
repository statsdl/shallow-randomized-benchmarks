# Contributing

Contributions are welcome. Please keep benchmark additions reproducible and document any new dataset or architecture clearly.

## Development

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
```

## Benchmark changes

When adding a new architecture or dataset, update:

- `src/shallow_randomized_benchmarks/models.py` or the relevant module
- `src/shallow_randomized_benchmarks/datasets.py`
- `src/shallow_randomized_benchmarks/benchmark.py`
- tests under `tests/`
