from __future__ import annotations

import sys
from pathlib import Path
from typing import TextIO

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "clean.csv"
RESULTS_DIR = PROJECT_DIR / "results"
TARGET = "대여수준"
NUMERIC_FEATURES = ("거치대수", "기온", "강수량", "풍속")
CATEGORICAL_FEATURES = ("요일", "대여소유형")
FEATURES = (*CATEGORICAL_FEATURES, *NUMERIC_FEATURES)
LABELS = ("적음", "많음")
RANDOM_STATE = 42


class Tee:
    def __init__(self, stream: TextIO, log_file: TextIO) -> None:
        self.stream = stream
        self.log_file = log_file

    def write(self, text: str) -> int:
        self.stream.write(text)
        self.log_file.write(text)
        return len(text)

    def flush(self) -> None:
        self.stream.flush()
        self.log_file.flush()


def make_preprocessor() -> ColumnTransformer:
    numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )


def evaluate(
    name: str,
    model: Pipeline | DummyClassifier,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[float, float]:
    model.fit(x_train, y_train)
    train_score = accuracy_score(y_train, model.predict(x_train))
    test_score = accuracy_score(y_test, model.predict(x_test))
    print(f"{name:<18} {train_score:.3f} {test_score:.3f}")
    return train_score, test_score


def run_training() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"{DATA_PATH}가 없습니다. 먼저 python clean.py를 실행하세요."
        )

    data = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    required = {*FEATURES, TARGET}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"clean.csv에 필요한 열이 없습니다: {missing}")

    x = data.loc[:, list(FEATURES)]
    y = data[TARGET]
    if y.nunique() != 2 or set(y.unique()) != set(LABELS):
        raise ValueError(f"대여수준은 {LABELS} 두 값이어야 합니다.")

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"random_state: {RANDOM_STATE}")
    print(f"train rows: {len(x_train)}")
    print(f"test rows: {len(x_test)}")
    print("accuracies (train / test)")
    print(f"{'model':<18} {'train':>7} {'test':>7}")

    baseline = DummyClassifier(strategy="most_frequent")
    evaluate("Majority baseline", baseline, x_train, x_test, y_train, y_test)

    candidates: dict[str, Pipeline] = {
        "Logistic regression": make_pipeline(
            make_preprocessor(),
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        ),
        "MLP (32, 16)": make_pipeline(
            make_preprocessor(),
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                max_iter=1000,
                alpha=0.01,
                learning_rate_init=0.01,
                random_state=RANDOM_STATE,
            ),
        ),
    }

    scores: dict[str, tuple[float, float]] = {}
    for name, model in candidates.items():
        scores[name] = evaluate(
            name, model, x_train, x_test, y_train, y_test
        )

    selected_name = max(scores, key=lambda name: scores[name][1])
    selected_model = candidates[selected_name]
    predictions = selected_model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions, labels=LABELS)
    wrong = x_test.copy()
    wrong.insert(0, "실제 대여수준", y_test)
    wrong["예측 대여수준"] = predictions
    wrong = wrong.loc[wrong["실제 대여수준"] != wrong["예측 대여수준"]]
    wrong_examples_path = RESULTS_DIR / "wrong_examples.csv"
    model_path = RESULTS_DIR / "model.joblib"
    wrong.to_csv(
        wrong_examples_path,
        index=False,
        encoding="utf-8-sig",
    )
    joblib.dump(selected_model, model_path)

    print(f"selected model: {selected_name}")
    print("confusion matrix (rows=true, columns=predicted; labels=적음, 많음)")
    print(matrix)
    print(f"wrong test examples: {len(wrong)}")
    print(f"model saved: {model_path.relative_to(PROJECT_DIR).as_posix()}")
    print(
        "wrong examples saved: "
        f"{wrong_examples_path.relative_to(PROJECT_DIR).as_posix()}"
    )


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / "train_log.txt"
    original_stdout, original_stderr = sys.stdout, sys.stderr
    with log_path.open("w", encoding="utf-8", newline="") as log_file:
        sys.stdout = Tee(original_stdout, log_file)
        sys.stderr = Tee(original_stderr, log_file)
        try:
            run_training()
        finally:
            sys.stdout, sys.stderr = original_stdout, original_stderr


if __name__ == "__main__":
    main()
