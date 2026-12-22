"""MLflow cục bộ: đăng ký 2 version, đổi alias và nạp lại để rollback."""
import argparse
import os
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

from train import fit_models, load_orders, time_split


class ETAModel(mlflow.pyfunc.PythonModel):
    def __init__(self, coefficients):
        self.coefficients = coefficients

    def predict(self, context, model_input, params=None):
        return [
            self.coefficients[int(peak)][0] + self.coefficients[int(peak)][1] * km
            for km, peak in zip(model_input["distance_km"], model_input["peak"])
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=Path(".eta_mlflow"))
    args = parser.parse_args()
    store = args.store.resolve()
    store.mkdir(parents=True, exist_ok=True)
    uri = "sqlite:///" + str(store / "eta.db")
    # Chỉ kết nối DB và artifact trên máy này, không cần token.
    os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name("eta-lab")
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(
        "eta-lab", artifact_location=(store / "artifacts").as_uri()
    )
    train, _ = time_split(load_orders())
    simple, groups = fit_models(train)
    sample = pd.DataFrame({"distance_km": [2.5, 6.5], "peak": [0, 1]})

    def register(coefficients, run_name):
        with mlflow.start_run(experiment_id=experiment_id, run_name=run_name):
            logged = mlflow.pyfunc.log_model(
                name="model", python_model=ETAModel(coefficients),
                input_example=sample, pip_requirements=[f"mlflow=={mlflow.__version__}"],
            )
            return mlflow.register_model(logged.model_uri, "eta-model").version

    old = register({0: simple, 1: simple}, "bayesian-baseline")
    new = register(groups, "bayesian-by-peak")
    client.set_registered_model_alias("eta-model", "champion", old)
    client.set_registered_model_alias("eta-model", "challenger", new)
    alias_uri = "models:/eta-model@champion"
    before = mlflow.pyfunc.load_model(alias_uri).predict(sample)
    client.set_registered_model_alias("eta-model", "champion", new)
    promoted = mlflow.pyfunc.load_model(alias_uri).predict(sample)
    client.set_registered_model_alias("eta-model", "champion", old)
    rolled_back = mlflow.pyfunc.load_model(alias_uri).predict(sample)
    assert list(before) != list(promoted)
    assert list(before) == list(rolled_back)
    print(f"Version cơ sở={old} | ứng viên={new} | champion sau rollback={old}")
    for title, values in [("Trước promote", before), ("Sau promote", promoted),
                          ("Sau rollback + reload", rolled_back)]:
        print(title, [round(v, 2) for v in values])
    print("REGISTRY OK. Đây là mô phỏng alias/reload, không deploy production.")


if __name__ == "__main__":
    main()
