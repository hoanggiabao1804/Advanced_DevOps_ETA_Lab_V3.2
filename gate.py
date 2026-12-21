"""Ví dụ cổng chất lượng offline. Không tự động phục vụ model mới."""
import argparse
from train import fit_models, load_orders, mae, time_split


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--baseline", choices=["champion"], required=True)
    args = cli.parse_args()
    train, val = time_split(load_orders())
    base, candidate = fit_models(train)
    far = [r for r in val if r["distance_km"] > 5]
    if not far:
        raise SystemExit("GATE FAILED: thiếu đơn xa trong validation")
    base_all, new_all = mae(val, base), mae(val, candidate)
    base_far, new_far = mae(far, base), mae(far, candidate)
    passed = new_all <= base_all and new_far <= base_far + 1
    print(f"MAE tổng: {args.baseline}={base_all:.3f}, challenger={new_all:.3f}, n={len(val)}")
    print(f"MAE xa: champion={base_far:.3f}, challenger={new_far:.3f}, n={len(far)}")
    if not passed:
        raise SystemExit("GATE FAILED: không đạt ngưỡng")
    print("GATE PASSED (offline); chưa quyết định promote production.")


if __name__ == "__main__":
    main()
