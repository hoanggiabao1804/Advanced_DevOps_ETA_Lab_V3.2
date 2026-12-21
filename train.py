"""Hai phiên bản hồi quy tối giản, không dùng dữ liệu tương lai để fit."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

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


def fit_line(rows):
    x = [r["distance_km"] for r in rows]
    y = [r["actual_minutes"] for r in rows]
    x_mean, y_mean = mean(x), mean(y)
    denominator = sum((v - x_mean) ** 2 for v in x)
    if denominator == 0:
        return y_mean, 0.0
    slope = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y)) / denominator
    return y_mean - slope * x_mean, slope


def fit_models(train):
    overall = fit_line(train)
    groups = {}
    for peak in (0, 1):
        group = [r for r in train if r["peak"] == peak]
        groups[peak] = fit_line(group) if len(group) >= 2 else overall
    return overall, groups


def predict(model, km, peak):
    intercept, slope = model[peak] if isinstance(model, dict) else model
    return intercept + slope * km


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
