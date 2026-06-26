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
print(pred[:5])
print(list(zip(lo[:5], hi[:5])))
