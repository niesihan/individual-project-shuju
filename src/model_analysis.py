import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.cluster import KMeans

# 1. 读取数据
df = pd.read_csv("data/cleaned_jobs.csv")
df = df.dropna(subset=["avg_salary"]).copy()
df["log_salary"] = np.log(df["avg_salary"])

# 2. 展开技能特征
skills_list = ["SQL", "Python", "Excel", "Tableau", "Power BI", "机器学习", "统计学"]
for skill in skills_list:
    col_name = f"has_{skill}"
    if "skills" in df.columns:
        df[col_name] = df["skills"].apply(
            lambda x: 1 if (isinstance(x, list) and skill in x) or (isinstance(x, str) and skill in x) else 0
        )
    else:
        df[col_name] = 0

skill_cols = [f"has_{s}" for s in skills_list]

# 3. 分类变量独热编码
df_encoded = pd.get_dummies(df, columns=["workCity", "education"], drop_first=True)

# 选择特征列：技能 + 城市 + 学历
feature_cols = skill_cols + [c for c in df_encoded.columns if c.startswith("workCity_") or c.startswith("education_")]
X = df_encoded[feature_cols].astype(float)
X = sm.add_constant(X)
y = df_encoded["log_salary"].astype(float)

# 拟合OLS回归
model = sm.OLS(y, X).fit()

# 提取结果
res_df = pd.DataFrame({
    "feature": X.columns,
    "coef": model.params,
    "p_value": model.pvalues
})
res_df = res_df[res_df["feature"] != "const"]
res_df["impact_pct"] = (np.exp(res_df["coef"]) - 1) * 100
res_df = res_df.sort_values("p_value").head(10).sort_values("impact_pct", ascending=False)
res_df.to_csv("data/model_coefficients.csv", index=False)
print("回归模型系数已保存，显著特征数量：", len(res_df))

# 4. KMeans 聚类
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(df[skill_cols].astype(float))
df.to_csv("data/cleaned_jobs.csv", index=False)

# 5. 聚类汇总
cluster_summary = df.groupby("cluster").agg(
    count=("avg_salary", "count"),
    avg_salary=("avg_salary", "mean")
).reset_index()
cluster_summary.to_csv("data/cluster_summary.csv", index=False)
print("聚类汇总已保存：")
print(cluster_summary)
