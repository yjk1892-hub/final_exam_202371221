from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
WEEKDAYS = ("월", "화", "수", "목", "금", "토", "일")
SOURCE_COLUMNS = (
    "날짜",
    "요일",
    "대여소번호",
    "대여소유형",
    "거치대수",
    "기온",
    "강수량",
    "풍속",
    "담당자연락처",
    "대여건수",
    "대여수준",
)
OUTPUT_COLUMNS = (
    "요일",
    "대여소유형",
    "거치대수",
    "기온",
    "강수량",
    "풍속",
    "대여수준",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="따릉이 B 데이터를 정제합니다.")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_DIR / "raw" / "따릉이_B.csv",
        help="원본 CSV 경로",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_DIR / "data" / "clean.csv",
        help="정제 CSV 저장 경로",
    )
    return parser.parse_args()


def clean_data(input_path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"원본 CSV를 찾을 수 없습니다: {input_path}")

    raw = pd.read_csv(input_path, encoding="utf-8-sig")
    missing_columns = sorted(set(SOURCE_COLUMNS) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"원본 CSV에 필요한 열이 없습니다: {missing_columns}")

    work = raw.loc[:, SOURCE_COLUMNS].copy()
    parsed_dates = pd.to_datetime(work["날짜"], errors="coerce")
    invalid_dates = int(parsed_dates.isna().sum())
    if invalid_dates:
        raise ValueError(f"날짜를 읽을 수 없는 행이 {invalid_dates}개 있습니다.")

    work["날짜"] = parsed_dates.dt.strftime("%Y-%m-%d")
    exact_duplicates = int(work.duplicated().sum())
    work = work.drop_duplicates().copy()

    duplicate_keys = work.duplicated(
        subset=["날짜", "대여소번호"], keep=False
    )
    conflicting_groups = int(
        work.loc[duplicate_keys].groupby(
            ["날짜", "대여소번호"], dropna=False
        ).ngroups
    )
    conflicting_rows = int(duplicate_keys.sum())
    work = work.loc[~duplicate_keys].copy()

    noncanonical_weekdays = int(
        (~work["요일"].isin(WEEKDAYS)).sum()
    )
    weekdays = parsed_dates.loc[work.index].map(
        lambda value: value.weekday()
    )
    work["요일"] = weekdays.map(
        dict(enumerate(WEEKDAYS))
    )

    racks = pd.to_numeric(work["거치대수"], errors="coerce")
    invalid_racks = int(racks.lt(0).sum())
    work["거치대수"] = racks.mask(racks.lt(0))

    temperature = pd.to_numeric(
        work["기온"].astype("string").str.replace("도", "", regex=False),
        errors="coerce",
    )
    invalid_temperatures = int(temperature.lt(-50).sum())
    work["기온"] = temperature.mask(temperature.lt(-50))

    for column in ("강수량", "풍속"):
        work[column] = pd.to_numeric(work[column], errors="coerce")

    missing_rainfall = int(work["강수량"].isna().sum())
    invalid_labels = sorted(
        set(work["대여수준"].dropna()) - {"많음", "적음"}
    )
    if work["대여수준"].isna().any() or invalid_labels:
        raise ValueError(f"대여수준에 누락되거나 알 수 없는 값이 있습니다: {invalid_labels}")

    cleaned = work.loc[:, OUTPUT_COLUMNS].reset_index(drop=True)
    if cleaned.empty:
        raise ValueError("정제 후 데이터가 비어 있습니다.")

    counts = {
        "input_rows": len(raw),
        "invalid_dates": invalid_dates,
        "exact_duplicates_removed": exact_duplicates,
        "conflicting_station_day_groups_removed": conflicting_groups,
        "conflicting_rows_removed": conflicting_rows,
        "noncanonical_weekdays_normalized": noncanonical_weekdays,
        "temperature_unit_suffixes_removed": int(
            raw["기온"].astype("string").str.endswith("도", na=False).sum()
        ),
        "negative_rack_counts_set_missing": invalid_racks,
        "impossible_temperatures_set_missing": invalid_temperatures,
        "missing_rainfall_values": missing_rainfall,
        "contact_values_excluded": int(raw["담당자연락처"].notna().sum()),
        "rental_count_values_excluded": int(raw["대여건수"].notna().sum()),
        "output_rows": len(cleaned),
    }
    return cleaned, counts


def main() -> None:
    args = parse_args()
    cleaned, counts = clean_data(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.output, index=False, encoding="utf-8-sig")

    for name, count in counts.items():
        print(f"{name}: {count}")
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
