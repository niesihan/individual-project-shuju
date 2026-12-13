"""数据分析岗求职导航看板。"""

import ast
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DATA_PATH = Path(__file__).resolve().parent / "data" / "cleaned_jobs.csv"
DETAIL_COLS = ["workName", "companyName", "workCity", "avg_salary"]
EDU_LEVELS = ["硕士优先", "本科及以上", "大专及以上", "学历不限", "博士", "硕士", "本科", "大专"]
EMPTY_COLUMNS = [
    "workName",
    "companyName",
    "workCity",
    "salary",
    "job_desc",
    "avg_salary",
    "skills",
    "education",
]
CHART_FONT = "Microsoft YaHei, SimHei, Arial, sans-serif"

st.set_page_config(page_title="数据分析岗求职导航看板", layout="wide")


def parse_skills(value):
    """把 CSV 里的列表文本还原成技能列表。缺失或解析失败时返回空列表。"""
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(parsed, (list, tuple)):
        return []
    return [str(item).strip() for item in parsed if str(item).strip()]


def extract_education(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NA
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return pd.NA
    for level in EDU_LEVELS:
        if level in text:
            return level
    return pd.NA


def blank_to_na(series):
    return series.replace(r"^\s*$", pd.NA, regex=True)


@st.cache_data
def load_jobs(csv_path: str) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        return pd.DataFrame(columns=EMPTY_COLUMNS)
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=EMPTY_COLUMNS)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="utf-8")

    if df.empty:
        return pd.DataFrame(columns=EMPTY_COLUMNS)

    if "avg_salary" in df.columns:
        df["avg_salary"] = pd.to_numeric(df["avg_salary"], errors="coerce")
    else:
        df["avg_salary"] = pd.NA

    for col in ("workName", "companyName", "workCity", "job_desc"):
        if col not in df.columns:
            df[col] = pd.NA
        else:
            df[col] = blank_to_na(df[col])

    if "education" not in df.columns:
        df["education"] = df["job_desc"].map(extract_education)
    else:
        df["education"] = blank_to_na(df["education"])

    if "skills" not in df.columns:
        df["skills"] = ""

    return df


def skill_counts(df: pd.DataFrame) -> pd.Series:
    if df.empty or "skills" not in df.columns:
        return pd.Series(dtype="int64")
    exploded = df["skills"].map(parse_skills).explode().dropna()
    exploded = exploded.astype(str).str.strip()
    exploded = exploded[exploded.ne("") & exploded.str.lower().ne("nan")]
    if exploded.empty:
        return pd.Series(dtype="int64")
    return exploded.value_counts().head(10)


def render_skill_chart(df: pd.DataFrame) -> None:
    counts = skill_counts(df)
    if counts.empty:
        st.info("当前筛选下没有可统计的技能。")
        return
    chart_df = counts.sort_values(ascending=True).rename("岗位数").reset_index()
    chart_df.columns = ["技能", "岗位数"]
    fig = px.bar(
        chart_df,
        x="岗位数",
        y="技能",
        orientation="h",
        title="技能需求 TOP10",
        text="岗位数",
    )
    fig.update_traces(marker_color="#2F6FED", textposition="outside", cliponaxis=False)
    fig.update_layout(
        font={"family": CHART_FONT},
        margin={"l": 10, "r": 40, "t": 50, "b": 10},
        height=480,
        xaxis_title="出现次数",
        yaxis_title="",
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")


def render_salary_chart(df: pd.DataFrame) -> None:
    if df.empty or "workCity" not in df.columns or "avg_salary" not in df.columns:
        st.info("当前筛选下没有可绘制的薪资数据。")
        return
    box_df = df.dropna(subset=["workCity", "avg_salary"])
    if box_df.empty:
        st.info("当前筛选下没有可绘制的薪资数据。")
        return
    fig = px.box(
        box_df,
        x="workCity",
        y="avg_salary",
        title="不同城市的薪资分布",
        points=False,
    )
    fig.update_traces(marker_color="#2F6FED", line_color="#1D4ED8")
    fig.update_layout(
        font={"family": CHART_FONT},
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        height=480,
        xaxis_title="城市",
        yaxis_title="月均薪资（元）",
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")


def main() -> None:
    st.title("数据分析岗求职导航看板")

    if not DATA_PATH.exists():
        st.error("找不到数据文件 data/cleaned_jobs.csv，请先运行清洗脚本。")
        st.stop()

    df = load_jobs(str(DATA_PATH))
    if df.empty:
        st.warning("清洗后的数据是空的，暂时无法展示看板。")
        st.stop()

    cities = sorted(df["workCity"].dropna().astype(str).unique().tolist())
    educations = sorted(df["education"].dropna().astype(str).unique().tolist())

    st.sidebar.header("筛选条件")
    if cities:
        selected_cities = st.sidebar.multiselect("选择城市", cities, default=cities)
    else:
        st.sidebar.warning("城市列没有可用选项。")
        selected_cities = []

    if educations:
        selected_educations = st.sidebar.multiselect("选择学历", educations, default=educations)
    else:
        st.sidebar.warning("学历列没有可用选项。")
        selected_educations = []

    filtered = df[
        df["workCity"].astype(str).isin(selected_cities)
        & df["education"].astype(str).isin(selected_educations)
    ].copy()

    st.caption("当前筛选结果：{} 条职位".format(len(filtered)))

    col1, col2 = st.columns(2)
    with col1:
        render_skill_chart(filtered)
    with col2:
        render_salary_chart(filtered)

    st.subheader("职位明细")
    if filtered.empty:
        st.info("当前筛选条件下没有职位，请在左侧重新选择城市或学历。")
    present_cols = [col for col in DETAIL_COLS if col in filtered.columns]
    st.dataframe(filtered[present_cols], width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
