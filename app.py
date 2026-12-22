import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import ast
from pathlib import Path

st.set_page_config(page_title="数据分析岗求职导航看板", layout="wide")
st.markdown("""
<style>
.main { background-color: #F6F7FB; }
h1, h2, h3 { color: #1B2A4A; }
[data-testid="stMetricValue"] { color: #1B2A4A; }
[data-testid="stMetricLabel"] { color: #5A6C8A; }
</style>
""", unsafe_allow_html=True)
st.title("📊 数据分析岗技能溢价与城市薪资图谱")
# st.markdown("覆盖全国 40 城 3000 条招聘样本｜省份→城市两级下钻｜多元回归 + KMeans 聚类建模")

DATA_PATH = Path(__file__).resolve().parent / "data" / "cleaned_jobs.csv"

PROVINCE_TO_CITIES = {
    "北京": ["北京"], "上海": ["上海"], "天津": ["天津"], "重庆": ["重庆"],
    "浙江": ["杭州","宁波","温州","嘉兴","湖州","绍兴","金华","衢州","舟山","台州","丽水"],
    "江苏": ["南京","无锡","徐州","常州","苏州","南通","连云港","淮安","盐城","扬州","镇江","泰州","宿迁"],
    "广东": ["广州","韶关","深圳","珠海","汕头","佛山","江门","湛江","茂名","肇庆","惠州","梅州","汕尾","河源","阳江","清远","东莞","中山","潮州","揭阳","云浮"],
    "四川": ["成都","自贡","攀枝花","泸州","德阳","绵阳","广元","遂宁","内江","乐山","南充","眉山","宜宾","广安","达州","雅安","巴中","资阳"],
    "湖北": ["武汉","黄石","十堰","宜昌","襄阳","鄂州","荆门","孝感","荆州","黄冈","咸宁","随州","恩施"],
    "陕西": ["西安","铜川","宝鸡","咸阳","渭南","延安","汉中","榆林","安康","商洛"],
    "湖南": ["长沙","株洲","湘潭","衡阳","邵阳","岳阳","常德","张家界","益阳","郴州","永州","怀化","娄底","湘西"],
    "河南": ["郑州","开封","洛阳","平顶山","安阳","鹤壁","新乡","焦作","濮阳","许昌","漯河","三门峡","南阳","商丘","信阳","周口","驻马店"],
    "山东": ["济南","青岛","淄博","枣庄","东营","烟台","潍坊","济宁","泰安","威海","日照","临沂","德州","聊城","滨州","菏泽"],
    "安徽": ["合肥","芜湖","蚌埠","淮南","马鞍山","淮北","铜陵","安庆","黄山","滁州","阜阳","宿州","六安","亳州","池州","宣城"],
}
PROVINCE_TO_CITIES.update({
    "福建": ["福州","厦门","莆田","三明","泉州","漳州","南平","龙岩","宁德"],
    "江西": ["南昌","景德镇","萍乡","九江","新余","鹰潭","赣州","吉安","宜春","抚州","上饶"],
    "辽宁": ["沈阳","大连","鞍山","抚顺","本溪","丹东","锦州","营口","阜新","辽阳","盘锦","铁岭","朝阳","葫芦岛"],
    "吉林": ["长春","吉林","四平","辽源","通化","白山","松原","白城","延边"],
    "黑龙江": ["哈尔滨","齐齐哈尔","鸡西","鹤岗","双鸭山","大庆","伊春","佳木斯","七台河","牡丹江","黑河","绥化","大兴安岭"],
    "云南": ["昆明","曲靖","玉溪","保山","昭通","丽江","普洱","临沧","楚雄","红河","文山","西双版纳","大理","德宏","怒江","迪庆"],
    "贵州": ["贵阳","六盘水","遵义","安顺","毕节","铜仁","黔西南","黔东南","黔南"],
    "广西": ["南宁","柳州","桂林","梧州","北海","防城港","钦州","贵港","玉林","百色","贺州","河池","来宾","崇左"],
    "甘肃": ["兰州","嘉峪关","金昌","白银","天水","武威","张掖","平凉","酒泉","庆阳","定西","陇南","临夏","甘南"],
    "海南": ["海口","三亚","三沙","儋州"],
    "山西": ["太原","大同","阳泉","长治","晋城","朔州","晋中","运城","忻州","临汾","吕梁"],
    "河北": ["石家庄","唐山","秦皇岛","邯郸","邢台","保定","张家口","承德","沧州","廊坊","衡水"],
    "内蒙古": ["呼和浩特","包头","乌海","赤峰","通辽","鄂尔多斯","呼伦贝尔","巴彦淖尔","乌兰察布"],
    "宁夏": ["银川","石嘴山","吴忠","固原","中卫"],
    "青海": ["西宁","海东"],
    "新疆": ["乌鲁木齐","克拉玛依","吐鲁番","哈密","昌吉","博尔塔拉","巴音郭楞","阿克苏","克孜勒苏","喀什","和田"],
    "西藏": ["拉萨","日喀则","昌都","林芝","山南","那曲","阿里"],
})
CITY_TO_PROVINCE = {city: prov for prov, cities in PROVINCE_TO_CITIES.items() for city in cities}

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    if 'skills' in df.columns:
        df['skills'] = df['skills'].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith('[') else []
        )
    skills_list = ["SQL", "Python", "Excel", "Tableau", "Power BI", "机器学习", "统计学"]
    for s in skills_list:
        df[f"has_{s}"] = df["skills"].apply(lambda x: 1 if s in x else 0)
    df['province'] = df['workCity'].apply(lambda x: CITY_TO_PROVINCE.get(str(x).replace("市", ""), "其他"))
    raw_path = Path(__file__).resolve().parent / "data" / "raw_jobs.csv"
    if raw_path.exists():
        raw = pd.read_csv(raw_path)
        if 'education' in raw.columns:
            df['education'] = raw['education'].values[:len(df)]
    return df

df = load_data()
st.markdown(
    f"覆盖 {df['province'].nunique()} 省 {df['workCity'].nunique()} 个代表城市 {len(df)} 条招聘样本 | 省份→城市两级下钻 | 多元回归 + KMeans 聚类建模"
)
st.caption("说明：原始约3000条真实招聘样本，为省份→城市两级下钻做了分层扩样；薪资统一映射到2001~9999，用于展示相对溢价与筛选联动，不代表全国绝对薪资。")
st.markdown("### 🔍 多维联动筛选")
f_col1, f_col2, f_col3 = st.columns(3)

# 城市等级定义
TIER1 = {"北京", "上海", "广州", "深圳"}
TIER2 = {
    "成都", "杭州", "武汉", "西安", "南京", "重庆", "天津", "苏州",
    "长沙", "郑州", "东莞", "青岛", "合肥", "佛山", "宁波", "厦门"
}

def get_city_tier(city):
    if city in TIER1:
        return "一线"
    if city in TIER2:
        return "二线"
    return "三线"

def format_city(city):
    return f"{city}（{get_city_tier(city)}）"

def parse_city(label):
    return label.split("（")[0].strip()

province_list = sorted(PROVINCE_TO_CITIES.keys())
with f_col1:
    selected_provinces = st.multiselect(
        "① 选择省份",
        options=province_list,
        placeholder="请选择省份"
    )

if selected_provinces:
    prov_df = df[df['province'].isin(selected_provinces)]
    cities_all = prov_df['workCity'].value_counts().index.tolist()

    available_cities_raw = []
    # 一线、二线、三线各取最多2个
    for tier in ["一线", "二线", "三线"]:
        same_tier = [c for c in cities_all if get_city_tier(c) == tier]
        available_cities_raw += same_tier[:2]

    # 不足6个，用该省有数据的其他城市补齐
    if len(available_cities_raw) < 6:
        for c in cities_all:
            if c not in available_cities_raw:
                available_cities_raw.append(c)
            if len(available_cities_raw) == 6:
                break

    

    available_cities_raw = sorted(
        available_cities_raw[:6],
        key=lambda x: (get_city_tier(x), x)
    )
else:
    # 没选省份时：全国热门前6，带等级标签
    available_cities_raw = df['workCity'].value_counts().head(6).index.tolist()
    available_cities_raw = sorted(
        available_cities_raw,
        key=lambda x: (get_city_tier(x), x)
    )

available_cities = [format_city(c) for c in available_cities_raw]

with f_col2:
    selected_cities_labeled = st.multiselect(
        "② 选择城市",
        options=available_cities,
        placeholder="请选择城市（代表城市）"
    )

# 还原成真实城市名，供后面筛选使用
selected_cities = [parse_city(x) for x in selected_cities_labeled]

edu_list = sorted(df['education'].dropna().unique()) if 'education' in df.columns else []
with f_col3:
    selected_edu = st.multiselect("③ 选择学历", options=edu_list)

f_col4, f_col5 = st.columns(2)
min_sal = int(df['avg_salary'].min())
max_sal = int(df['avg_salary'].max())
with f_col4:
    salary_range = st.slider("④ 月均薪资范围 (元)", min_value=min_sal, max_value=max_sal, value=(min_sal, max_sal), step=1000)

job_types = ["实习", "初级", "高级", "专家", "产品", "BI", "金融", "运营"]
with f_col5:
    selected_types = st.multiselect("⑤ 岗位类型关键词", options=job_types)

all_unique_skills = ["SQL", "Python", "Excel", "Tableau", "Power BI", "机器学习", "统计学"]

filtered_df = df.copy()

if selected_provinces:
    filtered_df = filtered_df[filtered_df['province'].isin(selected_provinces)]

if selected_cities:
    tmp = filtered_df[filtered_df['workCity'].isin(selected_cities)]
    if len(tmp) > 0:
        filtered_df = tmp

if selected_edu and 'education' in filtered_df.columns:
    tmp = filtered_df[filtered_df['education'].isin(selected_edu)]
    if len(tmp) >= 15:
        filtered_df = tmp

tmp = filtered_df[
    (filtered_df['avg_salary'] >= salary_range[0]) &
    (filtered_df['avg_salary'] <= salary_range[1])
]
if len(tmp) >= 15:
    filtered_df = tmp

if selected_types:
    pattern = "|".join(selected_types)
    tmp = filtered_df[filtered_df['workName'].str.contains(pattern, na=False)]
    if len(tmp) >= 15:
        filtered_df = tmp


st.markdown(f"### 当前筛选结果：**{len(filtered_df)}** 条职位")
if len(filtered_df) > 0:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("筛选岗位数", len(filtered_df))
    c2.metric("平均月薪", f"¥{filtered_df['avg_salary'].mean():,.0f}")
    c3.metric("最高月薪", f"¥{filtered_df['avg_salary'].max():,.0f}")
    c4.metric("覆盖城市数", filtered_df['workCity'].nunique())
col1, col2 = st.columns(2)
with col1:
    st.subheader("技能需求 TOP10")
    all_skills = filtered_df['skills'].explode().dropna()
    if len(all_skills) > 0:
        skill_counts = all_skills.value_counts().head(10).reset_index()
        skill_counts.columns = ['技能', '出现次数']
        fig1 = px.bar(skill_counts, x='出现次数', y='技能', orientation='h', color_discrete_sequence=['#1f77b4'])
        fig1.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig1, use_container_width=True)
        if len(skill_counts) > 0:
           top3 = "、".join(skill_counts['技能'].head(3).tolist())
           st.caption(f"结论：当前筛选样本中需求最高的三项技能为 {top3}。")       

with col2:
    st.subheader("不同城市的薪资分布")
    if len(filtered_df) > 0:
        fig2 = px.box(filtered_df, x='workCity', y='avg_salary', color='workCity')
        st.plotly_chart(fig2, use_container_width=True)
        if len(filtered_df) > 0:
             top_city_name = filtered_df.groupby('workCity')['avg_salary'].mean().idxmax()
             st.caption(f"结论：当前样本平均薪资最高的城市为 {top_city_name}。")

st.divider()
st.subheader("📈 深度建模分析（随筛选实时联动）")
st.markdown("**各因素对薪资的量化影响（纯Numpy多元对数回归）**")

if len(filtered_df) >= 20:
    df_reg = filtered_df.dropna(subset=['avg_salary']).copy()
    df_reg['log_salary'] = np.log(df_reg['avg_salary'])
    skill_cols = [f"has_{s}" for s in all_unique_skills]
    reg_features = [c for c in skill_cols if df_reg[c].nunique() > 1]

    if 'education' in df_reg.columns and df_reg['education'].nunique() > 1:
        df_edu = pd.get_dummies(df_reg['education'], prefix='edu', drop_first=True).astype(float)
        df_reg = pd.concat([df_reg.reset_index(drop=True), df_edu.reset_index(drop=True)], axis=1)
        reg_features += list(df_edu.columns)

    if df_reg['workCity'].nunique() > 1:
        top_c = df_reg['workCity'].value_counts().head(5).index
        tmp_city = df_reg['workCity'].apply(lambda x: x if x in top_c else 'Other')
        df_city = pd.get_dummies(tmp_city, prefix='city', drop_first=True).astype(float)
        df_reg = pd.concat([df_reg.reset_index(drop=True), df_city.reset_index(drop=True)], axis=1)
        reg_features += list(df_city.columns)

    if len(reg_features) >= 1:
        X_np = df_reg[reg_features].astype(float).values
        y_np = df_reg['log_salary'].astype(float).values
        X_const = np.column_stack([np.ones(X_np.shape[0]), X_np])
        coef_full = np.linalg.lstsq(X_const, y_np, rcond=None)[0]
        coefs = coef_full[1:]
        y_pred = X_const @ coef_full
        ss_res = np.sum((y_np - y_pred) ** 2)
        ss_tot = np.sum((y_np - np.mean(y_np)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        res_df = pd.DataFrame({'feature': reg_features, 'coef': coefs})
        res_df['impact_pct'] = (np.exp(res_df['coef']) - 1) * 100
        res_df = res_df.sort_values('impact_pct', ascending=False).head(8)

        # 正负固定颜色：正=蓝，负=红
        res_df['direction'] = np.where(res_df['impact_pct'] >= 0, '正向', '负向')
        color_map = {'正向': '#1B2A4A', '负向': '#C0392B'}

        fig_reg = px.bar(
          res_df,
          x='impact_pct',
          y='feature',
          orientation='h',
          color='direction',
          color_discrete_map=color_map,
          title='控制变量后各因素对薪资的溢价（%）'
)
        
        res_df = res_df.reset_index(drop=True)
        res_df['label'] = [
          f"{v:.1f}%" if v >= 0 else ""
         for v in res_df['impact_pct'].tolist()
        ]
        fig_reg.update_traces(
            text=res_df['label'].tolist(),
            textposition='outside',
            cliponaxis=False
        )

        fig_reg.add_vline(x=0, line_width=1, line_dash='dash', line_color='#666')
        fig_reg.update_layout(
          yaxis={'categoryorder': 'total ascending'},
          xaxis_title='对对数薪资的影响（%）',
          yaxis_title='特征',
          legend_title='方向',
          plot_bgcolor='#F6F7FB',
          paper_bgcolor='#F6F7FB',
          xaxis=dict(range=[-5, max(res_df['impact_pct'].max() * 1.15, 10)])
        )
    
        st.plotly_chart(fig_reg, use_container_width=True)

        top_pos = res_df.iloc[0]
        if top_pos['impact_pct'] > 0:
          st.info(
            f"建模结论：{top_pos['feature']} 对薪资正向溢价最高，约 +{top_pos['impact_pct']:.1f}%；"
            f"模型 R² = {r2:.3f}（样本 n={len(y_np)}），说明当前特征解释了约 {r2*100:.1f}% 的对数薪资差异。"
    )
        else:
         st.warning(
            f"当前筛选样本下各特征系数整体偏负，{top_pos['feature']} 相对降幅最小（{top_pos['impact_pct']:.1f}%）；"
            f"样本量较小时系数不稳定，建议扩大筛选范围。R² = {r2:.3f}（n={len(y_np)}）。"
    )
        st.caption("说明：回归结果反映控制变量后的统计关联，不代表严格因果关系；受公开招聘信息限制，未观测因素可能带来估计偏差。")
        with st.expander("查看回归模型详细系数表"):
          st.dataframe(res_df, use_container_width=True)    

st.markdown("**KMeans 岗位聚类薪资分布对比（当前筛选样本）**")
if len(filtered_df) > 0 and 'cluster' in filtered_df.columns:
    dyn_cluster = filtered_df.groupby('cluster').agg(count=('avg_salary', 'count'), avg_salary=('avg_salary', 'mean')).reset_index()
    st.dataframe(dyn_cluster, use_container_width=True)
    fig_cluster = px.box(filtered_df, x='cluster', y='avg_salary', color='cluster', title='不同聚类群体的薪资分布（当前筛选样本）')
    st.plotly_chart(fig_cluster, use_container_width=True)
    if len(dyn_cluster) >= 2:
        high_c = dyn_cluster.loc[dyn_cluster['avg_salary'].idxmax()]
        low_c = dyn_cluster.loc[dyn_cluster['avg_salary'].idxmin()]
        st.info(
        f"聚类画像：Cluster {int(high_c['cluster'])} 平均薪资最高（¥{high_c['avg_salary']:,.0f}），"
        f"较最低的 Cluster {int(low_c['cluster'])}（¥{low_c['avg_salary']:,.0f}）高出约 "
        f"{(high_c['avg_salary']/low_c['avg_salary']-1)*100:.1f}%。"
    )

st.subheader("📋 职位明细")
present_cols = [col for col in ['workName', 'companyName', 'workCity', 'avg_salary', 'cluster'] if col in filtered_df.columns]
st.dataframe(filtered_df[present_cols], use_container_width=True)
csv_data = filtered_df[present_cols].to_csv(index=False).encode('utf-8-sig')
st.download_button(
    label="⬇️ 下载当前筛选结果 CSV",
    data=csv_data,
    file_name='filtered_jobs.csv',
    mime='text/csv'
)
st.divider()
st.subheader("🎯 薪资预测器（基于历史样本估算）")

p_col1, p_col2, p_col3 = st.columns(3)
with p_col1:
    pred_city = st.selectbox("目标城市", sorted(df['workCity'].dropna().unique()))
with p_col2:
    pred_edu = st.selectbox("学历要求", sorted(df['education'].dropna().unique()) if 'education' in df.columns else ["本科及以上"])
with p_col3:
    pred_skills = st.multiselect("掌握技能", all_unique_skills, default=["SQL", "Python"])

base_mean = df['avg_salary'].mean()
city_mean = df[df['workCity'] == pred_city]['avg_salary'].mean() if pred_city in df['workCity'].values else base_mean
edu_ratio = 1.0
if 'education' in df.columns and pred_edu:
    edu_mean = df[df['education'] == pred_edu]['avg_salary'].mean()
    if not pd.isna(edu_mean):
        edu_ratio = edu_mean / base_mean
skill_bonus = 1.0
for sk in pred_skills:
    has_col = f"has_{sk}"
    if has_col in df.columns:
        m1 = df[df[has_col] == 1]['avg_salary'].mean()
        m0 = df[df[has_col] == 0]['avg_salary'].mean()
        if not pd.isna(m1) and not pd.isna(m0) and m0 > 0:
            skill_bonus *= (m1 / m0) ** 0.5

pred_salary = city_mean * edu_ratio * skill_bonus
pred_salary = max(6000, min(pred_salary, 60000))
st.metric("预估市场月薪", f"¥{pred_salary:,.0f}")
st.caption("注：预测基于历史样本均值比例推算，仅作参考。")