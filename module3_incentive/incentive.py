"""모듈 3: 수급 불균형 지표, 인센티브 배분, 기사 반응 시나리오.

입력 : data/forecast_test.csv, data/dropoff_table.csv, docs/error_by_zone.csv
출력 : data/allocation.csv, docs/scenario_effect.csv
실행 : python module3_incentive/incentive.py --decision-time "2024-02-21 18:00"
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA, DOC = Path("data"), Path("docs")
FREQ_MIN = 30
LOOKBACK = 2          # 하차 후 60분까지 하차 구역의 공급으로 간주. TODO: 근거 기록
BUDGET = 10_000.0     # 구간당 인센티브 예산 상한(단위: 달러 가정). TODO: 값과 이유 기록
ALPHA = 1.0           # 인센티브 ∝ shortage**ALPHA (지표에 따라 증가)
HIGH_ERR_TOP = 5      # 모듈 2에서 오차 큰 상위 구역 수
HIGH_ERR_DISCOUNT = 0.7  # TODO: 오차 큰 구역 배분을 낮출지 올릴지 결정하고 이유 기록
# 기사 반응: 인센티브 1달러당 이동하는 기사 수 (낮은 값 / 높은 값). TODO: 근거 기록
RESPONSE = {"low": 0.002, "high": 0.01}


def supply_signal(drops, decision_time):
    """결정 시점 이전 LOOKBACK 구간의 하차 건수 = 구역별 공급 신호."""
    start = decision_time - pd.Timedelta(minutes=FREQ_MIN * LOOKBACK)
    w = drops[(drops.interval_start >= start) & (drops.interval_start < decision_time)]
    return w.groupby("zone_id")["dropoffs"].sum().rename("supply")


def build_table(fc, drops, decision_time):
    d = fc[fc.interval_start == decision_time].set_index("zone_id")[["y_pred"]].rename(columns={"y_pred": "pred_demand"})
    d = d.join(supply_signal(drops, decision_time)).fillna({"supply": 0})
    d["shortage"] = (d.pred_demand - d.supply).clip(lower=0)   # 공급 부족량
    d["imbalance"] = d.pred_demand - d.supply                   # 지표(차이 방식)
    return d


def allocate(d, high_err_zones):
    """부족량^ALPHA 비례 배분, 예산 상한 준수. 오차 큰 구역은 할인 계수 적용."""
    w = d.shortage ** ALPHA
    w = w.where(~w.index.isin(high_err_zones), w * HIGH_ERR_DISCOUNT)
    if w.sum() == 0:
        return pd.Series(0.0, index=d.index)
    return BUDGET * w / w.sum()


def apply_response(d, alloc, rate):
    """인센티브로 이동한 기사 수만큼 목적지 구역 공급 증가, 잉여 구역에서 비례 차감."""
    moved = np.minimum(alloc * rate, d.shortage)            # 구역별 유입 기사 수(부족량 초과 불가)
    surplus = (d.supply - d.pred_demand).clip(lower=0)      # 떠날 수 있는 잉여 공급
    total_in = moved.sum()
    out = surplus / surplus.sum() * total_in if surplus.sum() > 0 else surplus * 0
    out = np.minimum(out, surplus)
    new_supply = d.supply + moved - out
    new_short = (d.pred_demand - new_supply).clip(lower=0)
    return pd.DataFrame({"moved_in": moved, "moved_out": out, "new_shortage": new_short})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decision-time", required=True)
    a = ap.parse_args()
    t = pd.Timestamp(a.decision_time)

    fc = pd.read_csv(DATA / "forecast_test.csv", parse_dates=["interval_start"])
    drops = pd.read_csv(DATA / "dropoff_table.csv", parse_dates=["interval_start"])
    err = pd.read_csv(DOC / "error_by_zone.csv", index_col=0)
    high_err = set(err.index[:HIGH_ERR_TOP])

    d = build_table(fc, drops, t)
    d["incentive"] = allocate(d, high_err)
    d["high_error_zone"] = d.index.isin(high_err)
    assert d.incentive.sum() <= BUDGET + 1e-6

    rows = []
    for name, rate in RESPONSE.items():
        r = apply_response(d, d.incentive, rate)
        d[f"shortage_after_{name}"] = r.new_shortage
        rows.append({"scenario": name, "rate": rate,
                     "city_shortage_before": d.shortage.sum(),
                     "city_shortage_after": r.new_shortage.sum(),
                     "drivers_moved_in": r.moved_in.sum(),
                     "drivers_moved_out": r.moved_out.sum()})
    pd.DataFrame(rows).to_csv(DOC / "scenario_effect.csv", index=False)

    # TODO: 열 이름과 값 규칙은 기록_기준값.md에 맞춰 수정
    out = d.reset_index().assign(interval_start=t)
    out.to_csv(DATA / "allocation.csv", index=False)
    print(out.sort_values("incentive", ascending=False).head(10))
    print(pd.DataFrame(rows))
    # TODO: 두 시나리오 간 구역 순위/배분 변화 비교 후 docs/incentive_memo.md에 기록


if __name__ == "__main__":
    main()
