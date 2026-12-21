"""Sinh lại CSV giả lập; không cần tải dữ liệu bên ngoài."""
import csv
from datetime import datetime, timedelta
from pathlib import Path
from random import Random

PATH = Path(__file__).parent / "data" / "eta_orders.csv"


def generate():
    rng = Random(2401)
    start = datetime(2026, 1, 5, 7)
    with PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["order_id", "ordered_at", "distance", "unit", "peak", "actual_minutes"])
        for i in range(320):
            at = start + timedelta(hours=i)
            peak = int(at.hour in {11, 12, 17, 18, 19})
            km = rng.randint(10, 95) / 10
            unit = "km" if i % 3 == 0 else "m"
            distance = km if unit == "km" else round(km * 1000)
            actual = round(12 + 2.6 * km + 6 * peak + rng.uniform(-3.5, 3.5), 2)
            writer.writerow([f"ETA-{i:03}", at.isoformat(timespec="minutes"), distance, unit, peak, actual])


if __name__ == "__main__":
    generate()
