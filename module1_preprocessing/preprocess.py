"""
모듈 1: 데이터 전처리와 구역별 구간별 승차 건수 표 생성.

입력 : data/raw/fhvhv_tripdata_YYYY-MM.parquet (또는 SAMPLE_fhvhv_tripdata_YYYY-MM.parquet)
출력 : data/demand_table.csv   (zone_id, interval_start, pickups, avg_wait_min)
       data/dropoff_table.csv  (zone_id, interval_start, dropoffs)  -> 모듈 3 공급 신호용
       docs/cleaning_log.csv   (결함, 처리 방법, 처리한 행 수)      -> 데이터 카드에 옮겨 적기
실행 : python module1_preprocessing/preprocess.py --months 2024-01 2024-02

"""
import argparse
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data")
DOC_DIR = Path("docs")

FREQ = "30min"  # 0건 구간 비율과 운영 대응 간격(30분) 균형 고려, 근거는 데이터 카드에 기록
COLS = [
    "request_datetime",
    "pickup_datetime",
    "dropoff_datetime",
    "PULocationID",
    "DOLocationID",
]  # 필요한 열만 선택해 메모리 절약
VALID_ZONES = range(1, 264)  # TLC 택시 구역 번호 1~263 (264, 265는 unknown/외부 등)
MAX_WAIT_MIN = 60  # 대기시간 분포 확인 후 상한 설정(초과/음수는 wait_min만 NA 처리)


def download(months):
    """TLC 파일 다운로드 안내 (실제 다운로드 URL 및 수신일은 README/데이터 카드에 기록)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raise NotImplementedError(
        "data/raw/에 fhvhv_tripdata_YYYY-MM.parquet 파일을 배치하거나 README의 다운로드 안내를 참고하세요."
    )


def _resolve_parquet_path(month: str) -> Path:
    standard_path = RAW_DIR / f"fhvhv_tripdata_{month}.parquet"
    sample_path = RAW_DIR / f"SAMPLE_fhvhv_tripdata_{month}.parquet"
    if standard_path.exists():
        return standard_path
    if sample_path.exists():
        return sample_path
    raise FileNotFoundError(
        f"원시 파일을 찾을 수 없습니다: {standard_path} (또는 {sample_path})"
    )


def load(months):
    frames = [pd.read_parquet(_resolve_parquet_path(
        m), columns=COLS) for m in months]
    return pd.concat(frames, ignore_index=True)


def clean(df, months):
    months_sorted = sorted(months)
    log = []

    def drop(mask, defect, treatment):
        nonlocal df
        mask_bool = mask.fillna(False).astype(bool)
        n = int(mask_bool.sum())
        log.append({"defect": defect, "treatment": treatment, "rows": n})
        df = df.loc[~mask_bool].copy()

    drop(
        df[["pickup_datetime", "dropoff_datetime",
            "PULocationID", "DOLocationID"]].isna().any(axis=1),
        "핵심 열 결측",
        "행 제거",
    )
    drop(~df["PULocationID"].isin(VALID_ZONES), "승차 구역 번호 범위 밖", "행 제거")

    start = pd.Timestamp(f"{months_sorted[0]}-01")
    end = pd.Timestamp(f"{months_sorted[-1]}-01") + pd.offsets.MonthBegin(1)
    drop(
        ~df["pickup_datetime"].between(start, end, inclusive="left"),
        "분석 기간 밖 승차 시각",
        "행 제거",
    )
    drop(
        df["dropoff_datetime"] < df["pickup_datetime"],
        "하차 시각이 승차보다 빠름",
        "행 제거",
    )

    df = df.copy()
    df["wait_min"] = (
        df["pickup_datetime"] - df["request_datetime"]
    ).dt.total_seconds() / 60

    # 호출 시각이 없거나 wait_min이 음수 또는 상한 초과인 경우 대기시간만 NA 처리(승차 건수는 유지)
    bad_wait = df["wait_min"].isna() | (
        df["wait_min"] < 0) | (df["wait_min"] > MAX_WAIT_MIN)
    log.append({
        "defect": "대기시간 결측/음수 또는 상한 초과",
        "treatment": "wait_min만 NaN 처리",
        "rows": int(bad_wait.sum()),
    })
    df.loc[bad_wait, "wait_min"] = pd.NA

    DOC_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(DOC_DIR / "cleaning_log.csv",
                             index=False, encoding="utf-8-sig")
    return df


def aggregate(df, top_zones=None):
    df = df.copy()
    df["pu_t"] = df["pickup_datetime"].dt.floor(FREQ)
    df["do_t"] = df["dropoff_datetime"].dt.floor(FREQ)

    demand = (
        df.groupby(["PULocationID", "pu_t"])
        .agg(pickups=("pu_t", "size"), avg_wait_min=("wait_min", "mean"))
        .reset_index()
        .rename(columns={"PULocationID": "zone_id", "pu_t": "interval_start"})
    )
    drops = (
        df.groupby(["DOLocationID", "do_t"])
        .size()
        .rename("dropoffs")
        .reset_index()
        .rename(columns={"DOLocationID": "zone_id", "do_t": "interval_start"})
    )

    if top_zones:
        keep = demand.groupby("zone_id")[
            "pickups"].sum().nlargest(top_zones).index
        demand = demand[demand["zone_id"].isin(keep)]
        drops = drops[drops["zone_id"].isin(keep)]

    zones = sorted(demand["zone_id"].unique())
    t_min = min(demand["interval_start"].min(), drops["interval_start"].min())
    t_max = max(demand["interval_start"].max(), drops["interval_start"].max())
    full = pd.MultiIndex.from_product(
        [zones, pd.date_range(t_min, t_max, freq=FREQ)],
        names=["zone_id", "interval_start"],
    )

    demand = demand.set_index(["zone_id", "interval_start"]).reindex(full)
    demand["pickups"] = demand["pickups"].fillna(0).astype(int)

    drops = drops.set_index(["zone_id", "interval_start"]).reindex(full)
    drops["dropoffs"] = drops["dropoffs"].fillna(0).astype(int)

    return demand.reset_index(), drops.reset_index()


def zero_ratio_report(demand):
    """공간 단위/구간 길이 선정 근거용: 구역별 0건 구간 비율 분포. 4-분위수로 표기"""
    r = demand.groupby("zone_id")["pickups"].apply(lambda s: (s == 0).mean())
    print("구역별 0건 구간 비율 요약\n", r.describe())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", nargs="+", required=True)
    ap.add_argument("--top-zones", type=int, default=None)
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOC_DIR.mkdir(parents=True, exist_ok=True)

    if a.download:
        download(a.months)

    df = clean(load(a.months), a.months)
    demand, drops = aggregate(df, a.top_zones)
    zero_ratio_report(demand)

    demand.to_csv(OUT_DIR / "demand_table.csv",
                  index=False, encoding="utf-8-sig")
    drops.to_csv(OUT_DIR / "dropoff_table.csv",
                 index=False, encoding="utf-8-sig")
    print("saved:", len(demand), "demand rows,", len(drops), "dropoff rows")


if __name__ == "__main__":
    main()
