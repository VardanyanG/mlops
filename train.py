import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
import numpy as np

X = np.array([
    [25, 800],
    [30, 1200],
    [40, 2000],
    [22, 700]
])
y = np.array([0, 1, 1, 0])

with mlflow.start_run():
    model = LogisticRegression()
    model.fit(X, y)

    accuracy = model.score(X, y)

    mlflow.log_param("model_type", "LogisticRegression")
    mlflow.log_metric("accuracy", accuracy)

    mlflow.sklearn.log_model(model, "model")
