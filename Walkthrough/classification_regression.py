
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, mean_absolute_error

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

for estimator in [
    LogisticRegression(max_iter=1000),
    KNeighborsClassifier(5),
    SVC()
]:
    model = make_pipeline(StandardScaler(), estimator).fit(X_train, y_train)
    print(type(estimator).__name__, accuracy_score(y_test, model.predict(X_test)))

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42
)

for model in [
    LinearRegression(),
    make_pipeline(PolynomialFeatures(2), LinearRegression())
]:
    model.fit(X_train, y_train)
    print("MAE:", mean_absolute_error(y_test, model.predict(X_test)))

import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([[1], [2], [3], [4]], dtype=float)
y = np.array([7, 9, 11, 13], dtype=float)

model = LinearRegression().fit(X, y)
new_rows = np.array([[5], [6]], dtype=float)

print("Input shape:", new_rows.shape)
print("Predictions:", model.predict(new_rows))
print("Coefficient:", model.coef_)
print("Intercept:", model.intercept_)
