import os
import json
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

# ================= 配置区域 =================
OUTPUT_DIR = "./NYC"                         # 输出目录
DATASET_NAME = "NYC"
POI_MAP_PATH = os.path.join(OUTPUT_DIR, "poi2id.json")
FILTERED_META_PATH = os.path.join(OUTPUT_DIR, "nyc_filtered_meta.csv")
OUTPUT_FEAT_PATH = os.path.join(OUTPUT_DIR, f"{DATASET_NAME}.feat1CLS")
MODEL_PATH = "./all-mpnet-base-v2/all-mpnet-base-v2"

# 多模态范数校准系数 (可根据试验微调，默认沿用 EffiPOI 架构参数)
GEO_NORM_SCALE = 8.22                        # 空间范数缩放值
TIME_NORM_SCALE = 1.06                       # 时间范数缩放值
# ============================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"⚡ 计算设备设为: {device}")

# 1. 加载 Step 1 生成的 ID 映射字典
if not os.path.exists(POI_MAP_PATH):
    raise FileNotFoundError(f"❌ 找不到 ID 映射字典: {POI_MAP_PATH}，请先运行 Step 1！")

with open(POI_MAP_PATH, "r", encoding="utf-8") as f:
    poi2id = json.load(f)

num_pois = len(poi2id)  # 清洗后的独立 POI 总数 N (当前为 5086)

# 保持与 TKY / Gowalla-CA 相同的物理格式：[N, 1664]，Row 0 存储 mapped_id = 0 的真实特征
feat_matrix = torch.zeros((num_pois, 1664), dtype=torch.float32)
print(f"1️⃣ 目标 [{DATASET_NAME}] 特征矩阵 Shape: [{num_pois}, 1664]")

# 2. 加载 MPNet 文本模型
print("   正在加载 MPNet 文本编码模型...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
mpnet_model = AutoModel.from_pretrained(MODEL_PATH).to(device)
mpnet_model.eval()


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


# 3. 读取 Step 1 导出的 NYC 过滤后元数据
if not os.path.exists(FILTERED_META_PATH):
    raise FileNotFoundError(f"❌ 未找到过滤后的元数据文件: {FILTERED_META_PATH}！")

all_df = pd.read_csv(FILTERED_META_PATH)

lat_mean, lat_std = all_df['latitude'].mean(), all_df['latitude'].std()
lon_mean, lon_std = all_df['longitude'].mean(), all_df['longitude'].std()

# 匹配日内归一化时间列 (具备自动适配与解析容错)
time_cols = [c for c in all_df.columns if 'norm_in_day' in c or 'norm_in_d' in c]
if time_cols:
    time_col = time_cols[0]
    all_df['norm_time_val'] = all_df[time_col]
else:
    # Fallback: 从 UTC_time 或 local_time 动态计算日内 0.0 ~ 1.0 的时间比例
    if 'UTC_time' in all_df.columns:
        dt_series = pd.to_datetime(all_df['UTC_time'])
        all_df['norm_time_val'] = (dt_series.dt.hour * 3600 + dt_series.dt.minute * 60 + dt_series.dt.second) / 86400.0
    elif 'local_time' in all_df.columns:
        dt_series = pd.to_datetime(all_df['local_time'])
        all_df['norm_time_val'] = (dt_series.dt.hour * 3600 + dt_series.dt.minute * 60 + dt_series.dt.second) / 86400.0
    else:
        all_df['norm_time_val'] = 0.5

# 4. 聚合每个 POI 的空间、时间与文本元数据
poi_meta = {}
for old_id, group in all_df.groupby('POI_id'):
    mapped_id = poi2id.get(str(old_id))
    if mapped_id is None:
        continue

    norm_lat = (group['latitude'].mean() - lat_mean) / (lat_std + 1e-8)
    norm_lon = (group['longitude'].mean() - lon_mean) / (lon_std + 1e-8)

    # NYC 类别文本读取与清洗
    if 'POI_catname' in group.columns:
        raw_cat = group['POI_catname'].iloc[0]
    elif 'category_name' in group.columns:
        raw_cat = group['category_name'].iloc[0]
    else:
        raw_cat = 'point of interest'

    cat_text = str(raw_cat).strip() if pd.notna(raw_cat) and str(raw_cat).strip() != '' else "point of interest"

    # 48 维时间槽位频率统计
    time_slots = np.zeros(48)
    times = group['norm_time_val'].values
    slot_indices = (times * 48).astype(int) % 48
    for idx in slot_indices:
        time_slots[idx] += 1
    total_cnt = time_slots.sum()
    time_slots = time_slots / total_cnt if total_cnt > 0 else np.ones(48) / 48

    poi_meta[mapped_id] = {
        'geo': [norm_lat, norm_lon],
        'cat_text': cat_text,
        'time_slots': time_slots
    }

# 5. 初始化固定高斯/卡方投影层
torch.manual_seed(42)
geo_proj = nn.Linear(2, 64).to(device)
time_proj = nn.Linear(48, 64).to(device)
nn.init.kaiming_normal_(geo_proj.weight)
nn.init.kaiming_normal_(time_proj.weight)

text_cache = {}

print("2️⃣ 正在提取多模态特征并按 mapped_id 填充至 feat_matrix...")
with torch.no_grad():
    for mapped_id in range(0, num_pois):
        meta = poi_meta.get(mapped_id, {
            'geo': [0.0, 0.0],
            'cat_text': 'point of interest',
            'time_slots': np.ones(48) / 48
        })

        # 空间特征 64d (Norm 强校准)
        geo_tensor = torch.tensor(meta['geo'], dtype=torch.float32, device=device)
        h_g = geo_proj(geo_tensor)
        h_g = (h_g / (torch.norm(h_g) + 1e-8)) * GEO_NORM_SCALE

        # 时间特征 64d (Norm 强校准)
        time_tensor = torch.tensor(meta['time_slots'], dtype=torch.float32, device=device)
        h_t = time_proj(time_tensor)
        h_t = (h_t / (torch.norm(h_t) + 1e-8)) * TIME_NORM_SCALE

        # 文本特征 768d (MPNet)
        cat_str = meta['cat_text']
        if cat_str not in text_cache:
            inputs = tokenizer(cat_str, padding=True, truncation=True, max_length=32, return_tensors="pt").to(device)
            outputs = mpnet_model(**inputs)
            h_c = mean_pooling(outputs, inputs['attention_mask']).squeeze(0)
            text_cache[cat_str] = h_c
        else:
            h_c = text_cache[cat_str]

        # 残差文本特征 768d
        h_r = h_c.clone()

        # 拼接 1664 维向量
        full_vec = torch.cat([h_g, h_t, h_c, h_r], dim=-1).cpu()
        feat_matrix[mapped_id] = full_vec

# 6. 导出 raw binary (.feat1CLS) 文件
feat_matrix.numpy().astype(np.float32).tofile(OUTPUT_FEAT_PATH)

file_bytes = os.path.getsize(OUTPUT_FEAT_PATH)

print("\n" + "=" * 65)
print(f"🎉 [{DATASET_NAME}] 1664d 多模态特征生成成功！已保存至: {OUTPUT_FEAT_PATH}")
print("=" * 65)
print(f"  - 矩阵 Shape       : {feat_matrix.shape} (总行数: {feat_matrix.shape[0]})")
print(f"  - 映射索引范围     : 0 ~ {num_pois - 1}")
print(f"  - Row 0 前5维数值  : {feat_matrix[0][:5].numpy()}")
print(f"  - Row {num_pois-1} 前5维数值: {feat_matrix[-1][:5].numpy()}")
print(f"  - 磁盘文件字节大小 : {file_bytes} Bytes ({file_bytes / (1024*1024):.2f} MB)")
print("=" * 65)