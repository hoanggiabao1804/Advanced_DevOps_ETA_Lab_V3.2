"""Dự đoán xác suất đơn hàng mất hơn 30 phút bằng Logistic Regression."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from features import to_km

DATA = Path(__file__).parent / "data" / "eta_orders.csv"
LATE_THRESHOLD = 30.0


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


def _sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1 + exp_value)


def _features(row, use_peak):
    values = [row["distance_km"]]
    if use_peak:
        values.append(row["peak"])
    return values


def fit_logistic(rows, use_peak=False):
    """Fit batch gradient descent với chuẩn hóa đặc trưng và L2 nhẹ."""
    if not rows:
        raise ValueError("Cần dữ liệu huấn luyện")
    labels = [int(row["actual_minutes"] > LATE_THRESHOLD) for row in rows]
    if len(set(labels)) < 2:
        raise ValueError("Tập huấn luyện cần cả hai lớp ETA")
    raw = [_features(row, use_peak) for row in rows]
    centers = [mean(column) for column in zip(*raw)]
    scales = [math.sqrt(mean((value - center) ** 2 for value in column)) or 1.0
              for column, center in zip(zip(*raw), centers)]
    normalized = [[(value - center) / scale
                   for value, center, scale in zip(row, centers, scales)] for row in raw]
    weights = [0.0] * (len(centers) + 1)
    rate = 0.1
    regularization = 0.01
    for _ in range(2000):
        gradients = [0.0] * len(weights)
        for values, label in zip(normalized, labels):
            error = _sigmoid(weights[0] + sum(w * x for w, x in zip(weights[1:], values))) - label
            gradients[0] += error
            for index, value in enumerate(values, 1):
                gradients[index] += error * value
        weights[0] -= rate * gradients[0] / len(rows)
        for index in range(1, len(weights)):
            weights[index] -= rate * (gradients[index] / len(rows) + regularization * weights[index])
    return {"weights": weights, "centers": centers, "scales": scales,
            "use_peak": use_peak}


def fit_models(train):
    return fit_logistic(train), fit_logistic(train, use_peak=True)


def predict(model, km, peak):
    raw = [km, peak] if model["use_peak"] else [km]
    values = [(value - center) / scale for value, center, scale in
              zip(raw, model["centers"], model["scales"])]
    score = model["weights"][0] + sum(w * x for w, x in zip(model["weights"][1:], values))
    return _sigmoid(score)


def log_loss(rows, model):
    if not rows:
        raise ValueError("Cần dữ liệu đánh giá")
    epsilon = 1e-15
    losses = []
    for row in rows:
        label = int(row["actual_minutes"] > LATE_THRESHOLD)
        probability = predict(model, row["distance_km"], row["peak"])
        probability = min(1 - epsilon, max(epsilon, probability))
        losses.append(-label * math.log(probability) - (1 - label) * math.log1p(-probability))
    return mean(losses)


def accuracy(rows, model):
    return mean((predict(model, row["distance_km"], row["peak"]) >= 0.5) ==
                (row["actual_minutes"] > LATE_THRESHOLD) for row in rows)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--smoke", action="store_true", help="chỉ fit bằng 200 dòng train đầu")
    args = cli.parse_args()
    train, val = time_split(load_orders())
    if args.smoke:
        train = train[:200]
        assert len(train) == 200
    base, candidate = fit_models(train)
    scores = (log_loss(val, base), log_loss(val, candidate))
    assert all(math.isfinite(v) for v in scores)
    print(f"{'SMOKE' if args.smoke else 'TRAIN'} OK | train={len(train)}, validation={len(val)}")
    print(f"Log loss (> {LATE_THRESHOLD:g} phút): baseline={scores[0]:.3f} | "
          f"challenger={scores[1]:.3f}")
    print(f"Accuracy: baseline={accuracy(val, base):.3f} | challenger={accuracy(val, candidate):.3f}")


if __name__ == "__main__":
    main()
