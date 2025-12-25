import mlflow
import mlflow.sklearn

# from sklearn.linear_model import LogisticRegression
# ... (your data loading/splitting code) ...

with mlflow.start_run():
    mlflow.log_param("solver", "lbfgs")
    # mlflow.log_metric("accuracy", accuracy)
    # mlflow.sklearn.log_model(model, "model")
