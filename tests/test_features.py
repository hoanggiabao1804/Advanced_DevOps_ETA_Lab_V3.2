import pytest

from features import to_km
from train import fit_models, load_orders, mae, predict, time_split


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


def test_xgboost_dung_peak_va_cai_thien_mae(orders):
    train, val = time_split(orders)
    baseline, challenger = fit_models(train)
    assert baseline["estimator"].get_xgb_params()["objective"] == "reg:squarederror"
    assert predict(baseline, 6.5, 0) == predict(baseline, 6.5, 1)
    assert predict(challenger, 6.5, 1) > predict(challenger, 6.5, 0)
    assert mae(val, challenger) < mae(val, baseline)
