from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "results" / "model.joblib"
CLEAN_DATA_PATH = PROJECT_DIR / "data" / "clean.csv"
WEEKDAYS = ("월", "화", "수", "목", "금", "토", "일")
NUMERIC_FEATURES = ("거치대수", "기온", "강수량", "풍속")
CATEGORICAL_FEATURES = ("요일", "대여소유형")
FEATURES = (*CATEGORICAL_FEATURES, *NUMERIC_FEATURES)
DISPLAY_NAMES = {
    "거치대수": "거치대 수",
    "기온": "기온",
    "강수량": "강수량",
    "풍속": "풍속",
}


@st.cache_resource
def load_model() -> Pipeline:
    loaded = joblib.load(MODEL_PATH)
    if not isinstance(loaded, Pipeline):
        raise TypeError("model.joblib에 저장된 객체가 scikit-learn Pipeline이 아닙니다.")
    return loaded


@st.cache_data
def load_clean_data() -> pd.DataFrame:
    return pd.read_csv(CLEAN_DATA_PATH, encoding="utf-8-sig")


def impossible_values(values: dict[str, object]) -> list[str]:
    problems: list[str] = []
    if float(values["거치대수"]) <= 0:
        problems.append("거치대 수는 1개 이상이어야 합니다.")
    if not -50 <= float(values["기온"]) <= 60:
        problems.append("기온은 -50°C에서 60°C 사이로 입력해 주세요.")
    if float(values["강수량"]) < 0:
        problems.append("강수량은 음수일 수 없습니다.")
    if float(values["풍속"]) < 0:
        problems.append("풍속은 음수일 수 없습니다.")
    return problems


st.set_page_config(page_title="따릉이 대여 수준 예측", page_icon="🚲")
st.title("따릉이 대여 수준 예측")
st.write("요일과 날씨, 대여소 유형을 입력하면 대여 수준을 분류합니다.")

if not MODEL_PATH.is_file():
    st.error("모델 파일이 없습니다. 먼저 `python train.py`를 실행해 주세요.")
    st.stop()
if not CLEAN_DATA_PATH.is_file():
    st.error("정제 데이터가 없습니다. 먼저 `python clean.py`를 실행해 주세요.")
    st.stop()

model = load_model()
reference = load_clean_data()
missing_features = sorted(set(FEATURES) - set(reference.columns))
if missing_features:
    raise ValueError(f"clean.csv에 필요한 입력 열이 없습니다: {missing_features}")

station_types = sorted(reference["대여소유형"].dropna().unique().tolist())
numeric_defaults = reference.loc[:, NUMERIC_FEATURES].median()
numeric_ranges = {
    feature: (
        float(reference[feature].min()),
        float(reference[feature].max()),
    )
    for feature in NUMERIC_FEATURES
}

st.subheader("예측 조건")
with st.form("prediction_form"):
    weekday_col, type_col = st.columns(2)
    with weekday_col:
        weekday = st.selectbox("요일", WEEKDAYS, key="weekday")
    with type_col:
        station_type = st.selectbox(
            "대여소 유형", station_types, key="station_type"
        )

    rack_col, temperature_col = st.columns(2)
    with rack_col:
        racks = st.number_input(
            "거치대 수",
            min_value=-100,
            max_value=500,
            value=int(round(float(numeric_defaults["거치대수"]))),
            step=1,
            key="racks",
        )
    with temperature_col:
        temperature = st.number_input(
            "기온 (°C)",
            min_value=-100.0,
            max_value=70.0,
            value=float(numeric_defaults["기온"]),
            step=0.1,
            format="%.1f",
            key="temperature",
        )

    rain_col, wind_col = st.columns(2)
    with rain_col:
        rainfall = st.number_input(
            "강수량 (mm)",
            min_value=-10.0,
            max_value=1000.0,
            value=float(numeric_defaults["강수량"]),
            step=0.1,
            format="%.1f",
            key="rainfall",
        )
    with wind_col:
        wind = st.number_input(
            "풍속 (m/s)",
            min_value=-10.0,
            max_value=100.0,
            value=float(numeric_defaults["풍속"]),
            step=0.1,
            format="%.1f",
            key="wind",
        )

    submitted = st.form_submit_button("대여 수준 예측", type="primary")

st.caption("모델이 학습한 범위 밖의 값은 경고와 함께 예측합니다.")

if submitted:
    inputs: dict[str, object] = {
        "요일": weekday,
        "대여소유형": station_type,
        "거치대수": racks,
        "기온": temperature,
        "강수량": rainfall,
        "풍속": wind,
    }
    problems = impossible_values(inputs)
    if problems:
        for problem in problems:
            st.error(problem)
    else:
        out_of_range = [
            f"{DISPLAY_NAMES[feature]} {float(inputs[feature]):g}은(는) 학습 데이터 범위 "
            f"{minimum:g}–{maximum:g} 밖입니다."
            for feature, (minimum, maximum) in numeric_ranges.items()
            if not minimum <= float(inputs[feature]) <= maximum
        ]
        for warning in out_of_range:
            st.warning(warning)

        model_input = pd.DataFrame([inputs], columns=list(FEATURES))
        prediction = str(model.predict(model_input)[0])
        probabilities = model.predict_proba(model_input)[0]
        confidence = float(probabilities.max())
        with st.container(border=True):
            st.metric("예측 대여 수준", prediction)
            st.metric("모델 확신도", f"{confidence:.1%}")

st.subheader("모델의 한계")
st.info(
    "이 모델은 실제 따릉이 기록이 아닌 가상 B 그룹 데이터로 학습했습니다. "
    "실제 서울시 대여량을 보장하지 않으며, B 그룹의 2026년 3월부터 11월까지의 "
    "조건 범위를 벗어나면 예측이 부정확할 수 있습니다. "
    "행사, 공사, 대여소별 이용 습관 등 데이터에 없는 조건은 반영하지 않습니다."
)
