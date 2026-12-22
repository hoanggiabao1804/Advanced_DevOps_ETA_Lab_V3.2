"""XGBoost dự báo ETA theo phút, không dùng dữ liệu tương lai để fit."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

import numpy as np
from xgboost import XGBRegressor

from features import to_km

DATA = Path(__file__).parent / "data" / "eta_orders.csv"


def load_orders(path=DATA):
    with open(path, newline="", encoding="utf-8") as handle:
        return [
            {**r, "distance_km": to_km(float(r["distance"]), r["unit"]),
             "peak": int(r["peak"]), "actual_minutes": float(r["actual_minutes"])}
            for r in csv.DictReader(handle)
        ]


def time_split(orders):
    ordered = sorted(orders, key=lambda r: r["ordered_at"])
    cut = len(ordered) * 3 // 4
    train, val = ordered[:cut], ordered[cut:]
    if not train or not val or train[-1]["ordered_at"] >= val[0]["ordered_at"]:
        raise ValueError("Cần hai tập không rỗng và không chồng lấn thời gian.")
    return train, val


def model_features(rows, use_peak):
    return np.asarray(
        [[row["distance_km"], row["peak"]] if use_peak else [row["distance_km"]]
         for row in rows], dtype=float
    )


def fit_xgboost(rows, use_peak=False):
    if not rows:
        raise ValueError("Cần dữ liệu huấn luyện")
    estimator = XGBRegressor(
        n_estimators=120, max_depth=2, learning_rate=0.05,
        min_child_weight=3, reg_lambda=3, objective="reg:squarederror",
        random_state=2401, n_jobs=1,
    )
    estimator.fit(model_features(rows, use_peak),
                  np.asarray([row["actual_minutes"] for row in rows], dtype=float))
    return {"estimator": estimator, "use_peak": use_peak}


def fit_models(train):
    return fit_xgboost(train), fit_xgboost(train, use_peak=True)


def predict(model, km, peak):
    row = {"distance_km": km, "peak": peak}
    return float(model["estimator"].predict(model_features([row], model["use_peak"]))[0])


def mae(rows, model):
    return mean(abs(r["actual_minutes"] - predict(model, r["distance_km"], r["peak"])) for r in rows)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--smoke", action="store_true", help="chỉ fit bằng 200 dòng train đầu")
    args = cli.parse_args()
    train, val = time_split(load_orders())
    if args.smoke:
        train = train[:200]
        assert len(train) == 200
    base, candidate = fit_models(train)
    scores = (mae(val, base), mae(val, candidate))
    assert all(math.isfinite(v) for v in scores)
    print(f"{'SMOKE' if args.smoke else 'TRAIN'} OK | train={len(train)}, validation={len(val)}")
    print(f"MAE champion={scores[0]:.3f} phút | challenger={scores[1]:.3f} phút")


if __name__ == "__main__":
    main()
