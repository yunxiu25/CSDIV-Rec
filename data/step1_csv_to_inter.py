import os
import json
import pandas as pd
import numpy as np

# ================= 配置区域 =================
CSV_DIR = "./NYC"               # NYC 数据集原始 CSV 文件所在目录
OUTPUT_DIR = "./NYC"            # 输出目录
DATASET_NAME = "NYC"

MIN_USER_CHECKINS = 10          # 单向 10-core 过滤阈值：User 签到数 >= 10 (仅过滤 User)
MAX_SEQ_LEN = 30                # 历史序列最大长度
# ============================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
POI_MAP_PATH = os.path.join(OUTPUT_DIR, "poi2id.json")

# 1. 扫描并自动合并 NYC 目录下的原始 CSV 文件 (自动排除生成文件)
csv_files = []
for f in os.listdir(CSV_DIR):
    if f.endswith('.csv') and not f.endswith('_filtered_meta.csv') and not f.endswith('_cleaned.csv'):
        csv_files.append(os.path.join(CSV_DIR, f))

if not csv_files:
    raise FileNotFoundError(f"❌ 在 {CSV_DIR} 目录下未找到任何原始 CSV 数据文件！")

dfs = [pd.read_csv(f) for f in csv_files]
full_df = pd.concat(dfs, ignore_index=True)

print(
    f"1️⃣ 读取 NYC 原始数据完成: 签到数 {len(full_df)}, User 数 {full_df['user_id'].nunique()}, POI 数 {full_df['POI_id'].nunique()}"
)

# 2. 执行单向 User 10-core 过滤 (取消 POI 过滤与 while 循环)
print(f"\n2️⃣ 正在执行单向 User 10-core 过滤 (仅保留 User 签到数 >= {MIN_USER_CHECKINS})...")

user_counts = full_df['user_id'].value_counts()
valid_users = user_counts[user_counts >= MIN_USER_CHECKINS].index
df_clean = full_df[full_df['user_id'].isin(valid_users)].copy()

# 3. 统计过滤后的数据集指标与论文基准对账
num_users = df_clean['user_id'].nunique()
num_pois = df_clean['POI_id'].nunique()
num_checkins = len(df_clean)
avg_seq_len = num_checkins / num_users if num_users > 0 else 0.0
density = num_checkins / (num_users * num_pois) if (num_users * num_pois) > 0 else 0.0

print("\n" + "=" * 65)
print("📊 【NYC 单向 User 10-core 过滤后关键指标对账】")
print("=" * 65)
print(f"  👤 用户总数  (#User)      : {num_users:<10} | (EffiPOI 论文标杆: 1,084)")
print(f"  📍 POI 总数   (#POI)       : {num_pois:<10} | (EffiPOI 论文标杆: 4,639)")
print(f"  📌 总签到数  (#Check-In)  : {num_checkins:<10} | (EffiPOI 论文标杆: 114,916)")
print(f"  📏 平均序列长 (Seq-Length) : {avg_seq_len:<10.3f} | (EffiPOI 论文标杆: 106.108)")
print(f"  🌐 数据密度   (Density)    : {density:<10.5f} | (EffiPOI 论文标杆: 0.02285)")
print("=" * 65)

# 4. 建立 0 ~ N-1 POI 映射字典 (按字符串升序排序)
clean_pois = sorted(df_clean['POI_id'].unique().tolist(), key=lambda x: str(x))
poi2id = {str(pid): idx for idx, pid in enumerate(clean_pois)}

with open(POI_MAP_PATH, "w", encoding="utf-8") as f:
    json.dump(poi2id, f, indent=4)

print(f"\n✅ 已保存 POI 映射字典至: {POI_MAP_PATH} (映射范围: 0 ~ {num_pois - 1})")

# 保存过滤后的元数据供 Step 2 (特征生成) 使用
df_clean.to_csv(os.path.join(OUTPUT_DIR, "nyc_filtered_meta.csv"), index=False)

# 5. 按用户时间线进行 LOO (留一法) 切分
print("\n3️⃣ 开始按标准 LOO (留一法) 切分并导出 .inter 文件...")

train_rows, valid_rows, test_rows = [], [], []

# NYC 时间列适配：优先使用 UTC_time，备用 local_time
if 'UTC_time' in df_clean.columns:
    time_col = 'UTC_time'
elif 'local_time' in df_clean.columns:
    time_col = 'local_time'
else:
    time_col = df_clean.columns[0]

df_clean = df_clean.sort_values(by=['user_id', time_col])

for user_id, group in df_clean.groupby('user_id', sort=False):
    mapped_pois = [str(poi2id[str(pid)]) for pid in group['POI_id']]

    if len(mapped_pois) < 3:
        continue

    # Test 集 (倒数第 1 个 POI 做 Target)
    test_target = mapped_pois[-1]
    test_seq = " ".join(mapped_pois[-1 - MAX_SEQ_LEN: -1])
    test_rows.append({
        'user_id:token': str(user_id),
        'item_id_list:token_seq': test_seq,
        'item_id:token': test_target
    })

    # Valid 集 (倒数第 2 个 POI 做 Target)
    valid_target = mapped_pois[-2]
    valid_seq = " ".join(mapped_pois[-2 - MAX_SEQ_LEN: -2])
    valid_rows.append({
        'user_id:token': str(user_id),
        'item_id_list:token_seq': valid_seq,
        'item_id:token': valid_target
    })

    # Train 集 (其余历史轨迹做训练)
    train_pois = mapped_pois[:-2]
    for i in range(1, len(train_pois)):
        target = train_pois[i]
        start_idx = max(0, i - MAX_SEQ_LEN)
        seq = " ".join(train_pois[start_idx:i])
        train_rows.append({
            'user_id:token': str(user_id),
            'item_id_list:token_seq': seq,
            'item_id:token': target
        })

# 导出 TSV 格式 .inter 文件
pd.DataFrame(train_rows).to_csv(os.path.join(OUTPUT_DIR, f"{DATASET_NAME}.train.inter"), sep='\t', index=False)
pd.DataFrame(valid_rows).to_csv(os.path.join(OUTPUT_DIR, f"{DATASET_NAME}.valid.inter"), sep='\t', index=False)
pd.DataFrame(test_rows).to_csv(os.path.join(OUTPUT_DIR, f"{DATASET_NAME}.test.inter"), sep='\t', index=False)

print(f"\n🎉 [{DATASET_NAME}] 标准 LOO 交互文件生成完毕！导出路径: {OUTPUT_DIR}/")
print(f"   - {DATASET_NAME}.train.inter : {len(train_rows)} 条训练轨迹")
print(f"   - {DATASET_NAME}.valid.inter : {len(valid_rows)} 条验证轨迹")
print(f"   - {DATASET_NAME}.test.inter  : {len(test_rows)} 条测试轨迹")