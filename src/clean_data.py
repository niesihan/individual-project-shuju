"""清洗 data/raw_jobs.csv，写出 data/cleaned_jobs.csv。"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw_jobs.csv"
OUT_PATH = ROOT / "data" / "cleaned_jobs.csv"

SKILLS = ["SQL", "Python", "Excel", "Tableau", "Power BI", "机器学习", "统计学"]
EDU_LEVELS = ["硕士优先", "本科及以上", "大专及以上", "学历不限", "博士", "硕士", "本科", "大专"]

UNIT = {"千": 1000.0, "万": 10000.0, "k": 1000.0, "K": 1000.0}

RANGE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(千|万|[kK])?\s*[-~—至到]\s*(\d+(?:\.\d+)?)\s*(千|万|[kK])?"
)
SINGLE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(千|万|[kK])")
MONTHS_RE = re.compile(r"(\d+)\s*薪")


def _as_text(value) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return text


def _to_yuan(number: str, unit: str | None, inherited: str | None) -> float | None:
    use = unit or inherited
    if use not in UNIT:
        return None
    return float(number) * UNIT[use]


def parse_avg_salary(value) -> float:
    """把混合薪资文本折成月均工资（元）。面议或无法解析时返回 NaN。

    区间取两端中点。带「N薪」时按年总包再除以 12，换算成可比的月薪。
    """
    text = _as_text(value)
    if text is None or "面议" in text:
        return np.nan

    months = 12
    months_match = MONTHS_RE.search(text)
    if months_match:
        months = int(months_match.group(1))
        if months <= 0:
            return np.nan

    matched = RANGE_RE.search(text)
    if matched:
        left_num, left_unit, right_num, right_unit = matched.groups()
        low = _to_yuan(left_num, left_unit, right_unit)
        high = _to_yuan(right_num, right_unit, left_unit)
        if low is None or high is None:
            return np.nan
        if high < low:
            low, high = high, low
        monthly = (low + high) / 2.0
    else:
        single = SINGLE_RE.search(text)
        if not single:
            return np.nan
        monthly = _to_yuan(single.group(1), single.group(2), None)
        if monthly is None:
            return np.nan

    return round(monthly * months / 12.0, 2)


def extract_education(value):
    text = _as_text(value)
    if text is None:
        return np.nan
    for level in EDU_LEVELS:
        if level in text:
            return level
    return np.nan


def extract_skills(value) -> list:
    text = _as_text(value)
    if text is None:
        return []
    folded = text.lower()
    return [skill for skill in SKILLS if skill.lower() in folded]


def main() -> None:
    df = pd.read_csv(RAW_PATH, encoding="utf-8-sig")
    for col in ("workName", "companyName", "workCity", "salary", "job_desc"):
        if col not in df.columns:
            raise SystemExit("缺少列: {}".format(col))

    df["salary"] = df["salary"].replace(r"^\s*$", np.nan, regex=True)
    df["job_desc"] = df["job_desc"].replace(r"^\s*$", np.nan, regex=True)
    for col in ("workName", "companyName", "workCity"):
        df[col] = df[col].replace(r"^\s*$", np.nan, regex=True)

    df["avg_salary"] = df["salary"].map(parse_avg_salary)
    df["skills"] = df["job_desc"].map(extract_skills)
    df["education"] = df["job_desc"].map(extract_education)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    parsed = df["avg_salary"].notna().sum()
    print("已写入 {} 条 -> {}".format(len(df), OUT_PATH))
    print("avg_salary 成功解析 {} 条，空值 {} 条".format(parsed, df["avg_salary"].isna().sum()))
    print("avg_salary 中位数: {}".format(df["avg_salary"].median()))
    print(df[["salary", "avg_salary", "skills"]].head(6).to_string(index=False))


if __name__ == "__main__":
    main()
