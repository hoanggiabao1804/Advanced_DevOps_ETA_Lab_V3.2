"""ANN dự báo ETA theo phút, không dùng dữ liệu tương lai để fit."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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


def model_features(row, use_peak):
    values = [row["distance_km"]]
    if use_peak:
        values.append(row["peak"])
    return values


def fit_ann(rows, use_peak=False):
    """Chuẩn hóa đặc trưng và fit MLP một tầng ẩn với seed cố định."""
    if not rows:
        raise ValueError("Cần dữ liệu huấn luyện")
    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(8,), solver="lbfgs", alpha=1.0,
                     max_iter=1000, random_state=2401),
    )
    model.fit([model_features(row, use_peak) for row in rows],
              [row["actual_minutes"] for row in rows])
    return {"estimator": model, "use_peak": use_peak}


def fit_models(train):
    return fit_ann(train), fit_ann(train, use_peak=True)


def predict(model, km, peak):
    row = {"distance_km": km, "peak": peak}
    return float(model["estimator"].predict([model_features(row, model["use_peak"])])[0])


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
