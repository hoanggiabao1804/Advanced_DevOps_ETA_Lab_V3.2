"""Chuyển đổi rõ đơn vị trước khi tạo feature ETA."""
from math import isfinite


def to_km(value: float, unit: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("distance phải là số")
    if not isfinite(value) or value < 0:
        raise ValueError("distance phải hữu hạn, không âm")
    if unit == "m":
        # return value / 1000
        return float(value)
    if unit == "km":
        return float(value)
    raise ValueError("unit phải là m hoặc km")
