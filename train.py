"""Hồi quy tuyến tính Bayesian cho ETA, không dùng dữ liệu tương lai để fit."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from features import to_km

DATA = Path(__file__).parent / "data" / "eta_orders.csv"
NOISE_VARIANCE = 9.0  # likelihood Gaussian với độ lệch chuẩn cố định 3 phút
INTERCEPT_PRIOR_VARIANCE = 10000.0
SLOPE_PRIOR_VARIANCE = 100.0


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


def fit_bayesian_line(rows):
    """Posterior Gaussian của intercept và slope với prior N(0, variance)."""
    if not rows:
        raise ValueError("Cần dữ liệu huấn luyện")
    x = [row["distance_km"] for row in rows]
    y = [row["actual_minutes"] for row in rows]
    # Precision posterior = precision prior + XᵀX / variance nhiễu.
    a = 1 / INTERCEPT_PRIOR_VARIANCE + len(rows) / NOISE_VARIANCE
    b = sum(x) / NOISE_VARIANCE
    c = 1 / SLOPE_PRIOR_VARIANCE + sum(value * value for value in x) / NOISE_VARIANCE
    determinant = a * c - b * b
    variance_intercept = c / determinant
    covariance = -b / determinant
    variance_slope = a / determinant
    target_intercept = sum(y) / NOISE_VARIANCE
    target_slope = sum(distance * minutes for distance, minutes in zip(x, y)) / NOISE_VARIANCE
    intercept = variance_intercept * target_intercept + covariance * target_slope
    slope = covariance * target_intercept + variance_slope * target_slope
    return intercept, slope, (variance_intercept, covariance, variance_slope)


def fit_models(train):
    overall = fit_bayesian_line(train)
    groups = {}
    for peak in (0, 1):
        group = [r for r in train if r["peak"] == peak]
        groups[peak] = fit_bayesian_line(group) if group else overall
    return overall, groups


def predict(model, km, peak):
    intercept, slope, _ = model[peak] if isinstance(model, dict) else model
    return intercept + slope * km


def predict_std(model, km, peak):
    """Độ lệch chuẩn dự báo, gồm bất định tham số và nhiễu quan sát."""
    _, _, (variance_intercept, covariance, variance_slope) = (
        model[peak] if isinstance(model, dict) else model
    )
    variance = (NOISE_VARIANCE + variance_intercept + 2 * km * covariance
                + km * km * variance_slope)
    return math.sqrt(variance)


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
    sample_km, sample_peak = 6.5, 1
    estimate = predict(candidate, sample_km, sample_peak)
    uncertainty = predict_std(candidate, sample_km, sample_peak)
    print(f"Ví dụ 6.5 km, giờ cao điểm: ETA={estimate:.2f} ± {1.96 * uncertainty:.2f} phút "
          "(khoảng dự báo xấp xỉ 95%)")


if __name__ == "__main__":
    main()
