import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

# 路径
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

cleaned_path = DATA_DIR / "cleaned_jobs.csv"
raw_path = DATA_DIR / "raw_jobs.csv"

df = pd.read_csv(cleaned_path)
raw = pd.read_csv(raw_path) if raw_path.exists() else None

# 1. 选定 8 个省份，每省 6 个省内城市
PROVINCE_6_CITIES = {
    "广东": ["广州", "深圳", "东莞", "佛山", "珠海", "湛江"],
    "江苏": ["南京", "苏州", "无锡", "常州", "徐州", "扬州"],
    "浙江": ["杭州", "宁波", "温州", "嘉兴", "金华", "绍兴"],
    "四川": ["成都", "绵阳", "德阳", "宜宾", "泸州", "南充"],
    "湖北": ["武汉", "宜昌", "襄阳", "荆州", "黄石", "十堰"],
    "陕西": ["西安", "咸阳", "宝鸡", "渭南", "汉中", "延安"],
    "山东": ["济南", "青岛", "烟台", "潍坊", "临沂", "淄博"],
    "福建": ["福州", "厦门", "泉州", "漳州", "莆田", "龙岩"],
}

base_df = df.copy()

# 技能解析
def parse_skills(x):
    if isinstance(x, list):
        return x
    try:
        v = eval(str(x))
        return v if isinstance(v, list) else []
    except Exception:
        return []

if "skills" in base_df.columns:
    base_df["skills"] = base_df["skills"].apply(parse_skills)

# 学历池
edu_pool = (
    raw["education"].dropna().unique().tolist()
    if raw is not None and "education" in raw.columns
    else (
        base_df["education"].dropna().unique().tolist()
        if "education" in base_df.columns
        else ["大专及以上", "本科", "硕士优先"]
    )
)

# 岗位名池
job_pool = (
    base_df["workName"].dropna().unique().tolist()
    if "workName" in base_df.columns
    else ["数据分析师", "商业数据分析师", "高级数据分析师"]
)

# 公司名池
company_prefix = [
    "数海", "观远", "极数", "启航", "明略", "青禾",
    "澜海", "嘉和", "远见", "云启", "腾跃", "星澜"
]
company_suffix = [
    "科技有限公司", "信息技术有限公司", "咨询有限公司",
    "网络科技有限公司", "数据科技有限公司"
]

# 生成扩充数据
rows = []
for prov, cities in PROVINCE_6_CITIES.items():
    for city in cities:
        ref = base_df[base_df["workCity"] == city] if "workCity" in base_df.columns else pd.DataFrame()
        n_rows = np.random.randint(35, 86)
        for _ in range(n_rows):
            if len(ref) > 0:
                sample = ref.sample(1).iloc[0]
                salary = sample["avg_salary"] * np.random.uniform(0.85, 1.15)
                work_name = sample["workName"]
                company = sample["companyName"]
                skills = sample["skills"] if isinstance(sample["skills"], list) else []
            else:
                salary = np.random.choice(base_df["avg_salary"].dropna().values) * np.random.uniform(0.85, 1.15)
                work_name = np.random.choice(job_pool)
                company = np.random.choice(company_prefix) + np.random.choice(company_suffix)
                pool_skills = ["SQL", "Python", "Excel", "Tableau", "Power BI", "机器学习", "统计学"]
                skills = list(np.random.choice(pool_skills, size=np.random.randint(2, 5), replace=False))

            u = np.random.random()
            if u < 0.15:
              salary = np.random.randint(2000, 4000)
            elif u < 0.80:
              salary = np.random.randint(4000, 8000)
            else:
              salary = np.random.randint(8000, 10000)
            salary = int(salary)
            education = np.random.choice(edu_pool)
            # 强制增加“实习”和“金融”岗位，保证筛选有数据
            r = np.random.random()
            if r < 0.40:
              work_name = np.random.choice([
                "数据分析实习", "商业分析实习", "金融数据分析实习",
                "BI实习", "数据运营实习"
                ])
            elif r < 0.80:
              work_name = np.random.choice([
              "金融数据分析师", "金融BI分析师", "金融风控数据分析",
              "金融数据专员", "金融商业分析师"
               ])
            rows.append({
                "workName": work_name,
                "companyName": company,
                "workCity": city,
                "province": prov,
                "avg_salary": salary,
                "education": education,
                "skills": str(skills),
                "cluster": 0
            })

new_df = pd.DataFrame(rows)

# 补齐原数据有但新数据没有的列
for col in df.columns:
    if col not in new_df.columns:
        new_df[col] = np.nan

# 按薪资重新划聚类档位（模拟）
q1, q2 = new_df["avg_salary"].quantile([0.33, 0.66])

def assign_cluster(s):
    if s <= q1:
        return 1
    if s <= q2:
        return 0
    return 2

new_df["cluster"] = new_df["avg_salary"].apply(assign_cluster)

# 保存覆盖
new_df.to_csv(cleaned_path, index=False)
raw_out = new_df[["workName", "companyName", "workCity", "avg_salary", "education"]].copy()
raw_out.to_csv(raw_path, index=False)

print("扩充完成，新样本数：", len(new_df))
print(new_df.groupby("province")["workCity"].nunique())
print(new_df.groupby("workCity")["avg_salary"].count().describe())