from __future__ import annotations

import argparse
import ast
import csv
import re
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
PLACEHOLDER_MARKERS = (
    "TODO",
    "TBD",
    "[작성 필요]",
    "[내용 입력]",
    "여기에 작성",
    "________",
)
SECRET_ASSIGNMENT = re.compile(
    r"""(?im)^\s*api_key\s*=\s*(['"])(?!\s*['"])[^'"\r\n]+\1"""
)
PHONE_NUMBER = re.compile(r"(?<!\d)(?:\+?82[- ]?)?0?1[016789][- ]?\d{3,4}[- ]?\d{4}(?!\d)")
EMAIL_ADDRESS = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PRIVATE_HEADER_TERMS = (
    "이름",
    "성명",
    "학번",
    "전화",
    "연락처",
    "휴대폰",
    "이메일",
    "주소",
    "student_id",
    "phone",
    "email",
    "address",
)
TEXT_SUFFIXES = {".md", ".py", ".txt", ".toml", ".yaml", ".yml", ".ini", ".cfg"}
EXCLUDED_DIRS = {".git", ".venv", "venv", "__pycache__", "raw"}


def has_placeholder(text: str) -> bool:
    lowered = text.casefold()
    return any(marker.casefold() in lowered for marker in PLACEHOLDER_MARKERS)


def check_readme() -> bool:
    path = PROJECT_DIR / "README.md"
    if not path.is_file():
        return False
    content = path.read_text(encoding="utf-8-sig")
    return "넣으면" in content and not has_placeholder(content)


def check_clean_data() -> bool:
    path = PROJECT_DIR / "data" / "clean.csv"
    if not path.is_file():
        return False
    with path.open(encoding="utf-8-sig", newline="") as file:
        return sum(1 for _ in csv.DictReader(file)) >= 100


def check_python_syntax() -> bool:
    python_files = [
        path
        for path in PROJECT_DIR.rglob("*.py")
        if not EXCLUDED_DIRS.intersection(path.parts)
    ]
    if not python_files:
        return False
    try:
        for path in python_files:
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    except (OSError, SyntaxError, UnicodeError):
        return False
    return True


def check_execution_evidence() -> bool:
    sources = (
        PROJECT_DIR / "train.py",
        PROJECT_DIR / "clean.py",
        PROJECT_DIR / "data" / "clean.csv",
    )
    log = PROJECT_DIR / "results" / "train_log.txt"
    return log.is_file() and all(
        source.is_file() and log.stat().st_mtime > source.stat().st_mtime
        for source in sources
    )


def check_wrong_examples() -> bool:
    return (PROJECT_DIR / "results" / "wrong_examples.csv").is_file()


def check_secrets() -> bool:
    for path in PROJECT_DIR.rglob("*"):
        if (
            not path.is_file()
            or path.suffix.casefold() not in TEXT_SUFFIXES
            or EXCLUDED_DIRS.intersection(path.parts)
        ):
            continue
        try:
            content = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            continue
        if SECRET_ASSIGNMENT.search(content):
            return False
    return True


def check_personal_data() -> bool:
    path = PROJECT_DIR / "data" / "clean.csv"
    if not path.is_file():
        return False
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        headers = [header.casefold() for header in (reader.fieldnames or [])]
        if any(term.casefold() in header for header in headers for term in PRIVATE_HEADER_TERMS):
            return False
        for row in reader:
            for value in row.values():
                if value and (PHONE_NUMBER.search(value) or EMAIL_ADDRESS.search(value)):
                    return False
    return True


def check_ai_log() -> bool:
    path = PROJECT_DIR / "AI_LOG.md"
    return path.is_file() and not has_placeholder(
        path.read_text(encoding="utf-8-sig")
    )


def run_checks() -> list[str]:
    checks = (
        ("README", check_readme),
        ("데이터", check_clean_data),
        ("코드 문법", check_python_syntax),
        ("실행 증거", check_execution_evidence),
        ("틀린 사례", check_wrong_examples),
        ("비밀키", check_secrets),
        ("개인정보", check_personal_data),
        ("AI 기록", check_ai_log),
    )
    lines: list[str] = []
    failures = 0
    for number, (name, check) in enumerate(checks, start=1):
        passed = check()
        failures += not passed
        lines.append(f"{number}. {name}: {'PASS' if passed else 'FAIL'}")
    lines.append(f"FAIL {failures}개")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="제출 파일을 읽기 전용으로 점검합니다.")
    parser.add_argument("output", nargs="?", type=Path, help="결과를 복사할 파일 경로")
    args = parser.parse_args()

    lines = run_checks()
    report = "\n".join(lines) + "\n"
    print(report, end="")
    if args.output:
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
