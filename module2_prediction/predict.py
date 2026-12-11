"""모듈 2: 예측 변수 생성, 시간순 분할, 베이스라인 vs XGBoost, 오차 분석.

입력 : data/demand_table.csv
출력 : data/forecast_test.csv   (zone_id, interval_start, y_true, y_pred, y_naive)  -> 모듈 3 입력
       docs/error_by_hour.csv, docs/error_by_zone.csv, docs/model_comparison.csv,
       docs/regularization.csv, docs/pred_vs_actual.png
실행 : python module2_prediction/predict.py
"""
from xgboost import XGBRegressor
from pandas.tseries.holiday import USFederalHolidayCalendar
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

DATA, DOC = Path("data"), Path("docs")
STEPS_PER_DAY = 48          # FREQ=30min 기준. FREQ를 바꾸면 함께 수정
WEEK = STEPS_PER_DAY * 7

# 실제 데이터 기간에 맞춰 수정하고 시간 표(docs/forecast_report.md)에 기록
SPLIT = {"valid_start": "2024-02-12", "test_start": "2024-02-20"}
TARGETS = {"pickups": "건", "avg_wait_min": "분"}
FEATURES = [
    "hour", "dow", "is_holiday",
    "lag_1", "lag_2", "lag_day", "lag_week",
    "roll_mean_4", "roll_mean_48", "zone_id",
]


def make_features(df, target):
    """예측 대상 시점 t의 입력은 t-1 이전 값만 사용 (shift 후 rolling)."""
    out = df.sort_values(["zone_id", "interval_start"]).copy()
    g = out.groupby("zone_id")[target]

    out["hour"] = out["interval_start"].dt.hour + \
        out["interval_start"].dt.minute / 60.0
    out["dow"] = out["interval_start"].dt.dayofweek

    cal_start = out["interval_start"].min() - pd.Timedelta(days=1)
    cal_end = out["interval_start"].max() + pd.Timedelta(days=1)
    hol = USFederalHolidayCalendar().holidays(cal_start, cal_end)
    out["is_holiday"] = out["interval_start"].dt.normalize().isin(hol).astype(int)

    out["lag_1"] = g.shift(1)
    out["lag_2"] = g.shift(2)
    out["lag_day"] = g.shift(STEPS_PER_DAY)
    out["lag_week"] = g.shift(WEEK)
    out["roll_mean_4"] = g.transform(lambda s: s.shift(1).rolling(4).mean())
    out["roll_mean_48"] = g.transform(
        lambda s: s.shift(1).rolling(STEPS_PER_DAY).mean())

    # 외부 변수(날씨 등)는 이용 조건 확인 후에만 결합, 미결합 시 사유를 데이터 카드에 기록
    return out.dropna(subset=["lag_week"]).copy()


def split(df):
    t = df["interval_start"]
    valid_ts = pd.Timestamp(SPLIT["valid_start"])
    test_ts = pd.Timestamp(SPLIT["test_start"])
    train = df[t < valid_ts].copy()
    valid = df[(t >= valid_ts) & (t < test_ts)].copy()
    test = df[t >= test_ts].copy()
    return train, valid, test


def metrics(y, p):
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    m = ~np.isnan(y_arr) & ~np.isnan(p_arr)
    y_f, p_f = y_arr[m], p_arr[m]
    if len(y_f) == 0:
        return {"MAE": np.nan, "RMSE": np.nan}
    return {
        "MAE": float(np.mean(np.abs(y_f - p_f))),
        "RMSE": float(np.sqrt(np.mean((y_f - p_f) ** 2))),
    }


def fit(train, valid, **params):
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        early_stopping_rounds=30,
        tree_method="hist",
        random_state=42,
        **params,
    )
    model.fit(
        train[FEATURES],
        train["y"],
        eval_set=[(valid[FEATURES], valid["y"])],
        verbose=False,
    )
    return model


def run_target(df, target):
    d = make_features(df, target).rename(columns={target: "y"})
    d["y_naive"] = d["lag_week"]
    train, valid, test = split(d)

    if target != "pickups":  # 대기시간 NaN(0건 구간)은 학습/평가에서 제외
        train = train.dropna(subset=["y"]).copy()
        valid = valid.dropna(subset=["y"]).copy()
        test = test.dropna(subset=["y"]).copy()

    for part in (train, valid, test):
        part[FEATURES] = part[FEATURES].fillna(-1)

    # 규제 적용 전: 깊이 제한 없음 / 적용 후: 검증 RMSE 기준 그리드 탐색
    before = fit(train, valid, max_depth=10, reg_lambda=0)
    v_before = metrics(valid["y"].values, before.predict(valid[FEATURES]))

    best, best_rmse, best_cfg = None, np.inf, (3, 1)
    for depth in (3, 5, 7):
        for lam in (1, 10, 50):
            m = fit(train, valid, max_depth=depth, reg_lambda=lam)
            r = metrics(valid["y"].values, m.predict(valid[FEATURES]))["RMSE"]
            if r < best_rmse:
                best, best_rmse, best_cfg = m, r, (depth, lam)

    v_after = metrics(valid["y"].values, best.predict(valid[FEATURES]))
    reg = pd.DataFrame([
        {"target": target, "stage": "before", **v_before},
        {"target": target,
            "stage": f"after depth={best_cfg[0]}, lambda={best_cfg[1]}", **v_after},
    ])

    test = test.copy()
    test["y_pred"] = best.predict(test[FEATURES])
    comp = pd.DataFrame([
        {
            "target": target,
            "unit": TARGETS[target],
            "model": "seasonal_naive",
            **metrics(test["y"].values, test["y_naive"].values),
        },
        {
            "target": target,
            "unit": TARGETS[target],
            "model": "xgboost",
            **metrics(test["y"].values, test["y_pred"].values),
        },
    ])
    return test, comp, reg


def error_tables(test):
    t = test.assign(
        err=(test["y"] - test["y_pred"]).abs(),
        hour_i=test["interval_start"].dt.hour,
    )
    by_hour = (
        t.groupby("hour_i", group_keys=False)
        .apply(lambda g: pd.Series(metrics(g["y"].values, g["y_pred"].values)))
    )
    by_zone = (
        t.groupby("zone_id", group_keys=False)
        .apply(lambda g: pd.Series(metrics(g["y"].values, g["y_pred"].values)))
        .sort_values("MAE", ascending=False)
    )
    return by_hour, by_zone


def plot(test, zone, path):
    g = test[test["zone_id"] == zone].sort_values("interval_start")
    plt.figure(figsize=(12, 4))
    plt.plot(g["interval_start"], g["y"], label="actual")
    plt.plot(g["interval_start"], g["y_pred"], label="xgboost")
    plt.plot(g["interval_start"], g["y_naive"],
             label="seasonal naive", alpha=0.5)
    plt.title(f"zone {zone} pickups (count / 30min)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    DOC.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA / "demand_table.csv", parse_dates=["interval_start"])
    comps, regs = [], []

    for target in TARGETS:
        test, comp, reg = run_target(df, target)
        comps.append(comp)
        regs.append(reg)
        if target == "pickups":
            test[["zone_id", "interval_start", "y", "y_pred", "y_naive"]].rename(
                columns={"y": "y_true"}
            ).to_csv(DATA / "forecast_test.csv", index=False, encoding="utf-8-sig")

            by_hour, by_zone = error_tables(test)
            by_hour.to_csv(DOC / "error_by_hour.csv", encoding="utf-8-sig")
            by_zone.to_csv(DOC / "error_by_zone.csv", encoding="utf-8-sig")
            if len(by_zone) > 0:
                plot(test, by_zone.index[0], DOC / "pred_vs_actual.png")

    comp_df = pd.concat(comps, ignore_index=True)
    reg_df = pd.concat(regs, ignore_index=True)
    comp_df.to_csv(DOC / "model_comparison.csv",
                   index=False, encoding="utf-8-sig")
    reg_df.to_csv(DOC / "regularization.csv",
                  index=False, encoding="utf-8-sig")
    print(comp_df)
    print(reg_df)


if __name__ == "__main__":
    main()
