import streamlit as st
import pandas as pd
import plotly.express as px
import ast
from pathlib import Path

st.set_page_config(page_title="数据分析岗求职导航看板", layout="wide")
st.title("📊 数据分析岗求职导航看板")
st.markdown("基于真实招聘数据的技能与薪资可视化分析")

DATA_PATH = Path(__file__).resolve().parent / "data" / "cleaned_jobs.csv"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    if 'skills' in df.columns:
        df['skills'] = df['skills'].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith('[') else []
        )
    return df

try:
    df = load_data()
except Exception as e:
    st.error(f"数据加载失败：{e}")
    st.stop()

# 侧边栏筛选
st.sidebar.header("筛选条件")
city_list = df['workCity'].dropna().unique() if 'workCity' in df.columns else []
city = st.sidebar.multiselect("选择城市", options=city_list)

edu_list = df['education'].dropna().unique() if 'education' in df.columns else []
edu = st.sidebar.multiselect("选择学历", options=edu_list)

filtered_df = df.copy()
if city:
    filtered_df = filtered_df[filtered_df['workCity'].isin(city)]
if edu:
    filtered_df = filtered_df[filtered_df['education'].isin(edu)]

st.markdown(f"**当前筛选结果：{len(filtered_df)} 条职位**")

# ================= 原有核心可视化 =================
col1, col2 = st.columns(2)

with col1:
    st.subheader("技能需求 TOP10")
    if 'skills' in filtered_df.columns:
        all_skills = filtered_df['skills'].explode().dropna()
        skill_counts = all_skills.value_counts().head(10).reset_index()
        skill_counts.columns = ['技能', '出现次数']
        fig1 = px.bar(skill_counts, x='出现次数', y='技能', orientation='h', color_discrete_sequence=['#1f77b4'])
        fig1.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.subheader("不同城市的薪资分布")
    if 'avg_salary' in filtered_df.columns:
        fig2 = px.box(filtered_df, x='workCity', y='avg_salary', color='workCity')
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.warning("未找到 avg_salary 字段")

# ================= 新增：深度建模分析 =================
st.divider()
st.subheader("📈 深度建模分析")

model_file = Path(__file__).resolve().parent / "data" / "model_coefficients.csv"
cluster_file = Path(__file__).resolve().parent / "data" / "cluster_summary.csv"

try:
    model_df = pd.read_csv(model_file)
    fig_model = px.bar(
        model_df.sort_values('impact_pct'),
        x='impact_pct',
        y='feature',
        orientation='h',
        color='impact_pct',
        color_continuous_scale='RdBu',
        title='各因素对薪资的量化影响（%）'
    )
    st.plotly_chart(fig_model, use_container_width=True)
except Exception as e:
    st.warning(f"建模结果暂未生成: {e}")

try:
    cluster_df = pd.read_csv(cluster_file)
    st.subheader("KMeans 岗位聚类薪资分布对比")
    st.dataframe(cluster_df, use_container_width=True)
    
    if 'cluster' in filtered_df.columns:
        fig_cluster = px.box(filtered_df, x='cluster', y='avg_salary', color='cluster', title='不同聚类群体的薪资分布')
        st.plotly_chart(fig_cluster, use_container_width=True)
except Exception as e:
    st.warning(f"聚类结果暂未生成: {e}")

# ================= 底部明细表 =================
st.subheader("📋 职位明细")
present_cols = [col for col in ['workName', 'companyName', 'workCity', 'avg_salary', 'cluster'] if col in filtered_df.columns]
st.dataframe(filtered_df[present_cols], use_container_width=True)