import pytest

from features import to_km
from train import fit_bayesian_line, load_orders, predict, predict_std, time_split


@pytest.fixture
def orders():
    return load_orders()


def test_met_sang_km():
    assert to_km(2500, unit="m") == 2.5


def test_km_giu_nguyen():
    assert to_km(2.5, unit="km") == 2.5


def test_khoang_cach_hop_le(orders):
    assert all(0 <= row["distance_km"] <= 50 for row in orders)


@pytest.mark.parametrize("value,unit", [(-1, "m"), (float("nan"), "m"), (3, "mi")])
def test_tu_choi_du_lieu_sai(value, unit):
    with pytest.raises(ValueError):
        to_km(value, unit)


def test_tach_theo_thoi_gian(orders):
    train, val = time_split(orders)
    assert len(train) == 240 and len(val) == 80
    assert train[-1]["ordered_at"] < val[0]["ordered_at"]
    assert {r["order_id"] for r in train}.isdisjoint(r["order_id"] for r in val)


def test_bayesian_posterior_giam_bat_dinh_khi_co_them_du_lieu(orders):
    small = fit_bayesian_line(orders[:20])
    large = fit_bayesian_line(orders[:200])
    assert 0 < predict_std(large, 6.5, 1) < predict_std(small, 6.5, 1)
    assert 0 < predict(large, 6.5, 1) < 100
