r"""Step 3: 离线构造空间工具变量特征 (Spatial IV Features).

计量经济学依据 (空间计量经济学的空间滞后工具, shift-share / Bartik 风格):
    对每个 POI i, 工具 Z_i = [坐标编码, 多带宽空间滞后暴露, 局部密度, 近邻距离统计].
    其中空间滞后暴露 lag_sigma(i) = sum_{j != i} exp(-d_ij / sigma) * pop_j,
    pop_j 仅由训练集统计 (其他用户在 j 的聚合签到强度), 满足:
      (1) 相关性: 邻域热度强预测个体对 i 的暴露概率;
      (2) 排他性: 其他用户的邻域签到不直接影响该用户对 i 的偏好,
          只通过改变其可及/可见性 (处理) 作用于下一次访问 (结果).

输出: {dataset}.spatialiv  (float32 二进制, [N_poi, 9], 行号 = poi2id.json 的原始 ID)
      9 维特征: [sin(lat), cos(lat), sin(lon), cos(lon),
                 log_lag_500m, log_lag_2km, log_lag_10km,
                 log_density_1km, log_knn5_dist]  (全列 z-score 标准化)

运行: python data/step3_generate_spatial_iv.py --dataset NYC   (TKY / Gowalla-CA 同理)
"""

import os
import json
import glob
import argparse
import numpy as np
import pandas as pd

EARTH_R = 6371000.0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='NYC', help='NYC / TKY / Gowalla-CA')
    parser.add_argument('--data_root', type=str, default='./data')
    parser.add_argument('--knn_k', type=int, default=5, help='近邻距离统计的 K')
    parser.add_argument('--bandwidths', type=str, default='500,2000,10000',
                        help='空间滞后的距离衰减带宽 (米), 逗号分隔')
    parser.add_argument('--chunk', type=int, default=1024, help='距离矩阵分块行数')
    return parser.parse_args()


def haversine_block(lat1, lon1, lat2, lon2):
    """lat1: [B,1] lon1: [B,1] lat2: [1,N] lon2: [1,N] -> [B,N] 米"""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = phi2 - phi1
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_poi_coords(ds_dir, poi2id):
    """从过滤后的 meta CSV 读取每个 POI 的坐标 (POI 坐标固定, 多条签到取均值鲁棒化)."""
    meta_candidates = glob.glob(os.path.join(ds_dir, '*_filtered_meta.csv'))
    if not meta_candidates:
        raise FileNotFoundError(
            f'在 {ds_dir} 未找到 *_filtered_meta.csv (该数据集缺少坐标信息, '
            f'无法构造空间工具变量; 训练时会自动回退为 PLM-PCA 伪工具)')
    df = pd.read_csv(meta_candidates[0], usecols=['POI_id', 'latitude', 'longitude'])
    coords = df.groupby('POI_id')[['latitude', 'longitude']].mean()
    # 归一化索引为字符串: 兼容 NYC/TKY (哈希串) 与 Gowalla (整数 ID) 两种格式
    coords.index = coords.index.map(lambda x: str(int(x)) if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x))

    n_poi = len(poi2id)
    lat = np.zeros(n_poi, dtype=np.float64)
    lon = np.zeros(n_poi, dtype=np.float64)
    hit = 0
    for pid, idx in poi2id.items():
        if pid in coords.index:
            lat[idx], lon[idx] = coords.loc[pid, 'latitude'], coords.loc[pid, 'longitude']
            hit += 1
    print(f'  坐标匹配: {hit}/{n_poi} POI')
    return lat, lon


def load_train_popularity(ds_dir, ds_name, n_poi):
    """仅用训练交互统计 POI 热度 (严防测试泄漏): 目标列 + 序列列共同计数."""
    pop = np.zeros(n_poi, dtype=np.float64)
    inter_path = os.path.join(ds_dir, f'{ds_name}.train.inter')
    with open(inter_path, 'r', encoding='utf-8') as f:
        f.readline()  # header
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            seq_str, tgt_str = parts[1], parts[2]
            for tok in tgt_str.split(' '):
                if tok:
                    pop[int(tok)] += 1.0
            for tok in seq_str.split(' '):
                if tok:
                    pop[int(tok)] += 1.0
    return pop


def main():
    args = parse_args()
    bandwidths = [float(x) for x in args.bandwidths.split(',')]
    ds_dir = os.path.join(args.data_root, args.dataset)

    print(f'=== Step3: 构造空间工具变量 [{args.dataset}] ===')

    # 1. POI 映射与坐标
    with open(os.path.join(ds_dir, 'poi2id.json'), 'r', encoding='utf-8') as f:
        poi2id = json.load(f)
    n_poi = len(poi2id)
    print(f'  POI 总数: {n_poi}')
    lat, lon = load_poi_coords(ds_dir, poi2id)

    # 2. 训练集热度 (其他用户的聚合签到强度)
    print('  统计训练集 POI 热度 ...')
    pop = load_train_popularity(ds_dir, args.dataset, n_poi)
    print(f'  热度: mean={pop.mean():.2f}, max={pop.max():.0f}')

    # 3. 分块计算全量成对距离 -> 空间滞后暴露 / 密度 / KNN 距离
    print('  计算空间滞后工具 (分块 haversine) ...')
    lags = np.zeros((n_poi, len(bandwidths)), dtype=np.float64)
    density = np.zeros(n_poi, dtype=np.float64)
    knn_sum = np.zeros(n_poi, dtype=np.float64)
    knn_cnt = np.zeros(n_poi, dtype=np.float64)
    k = args.knn_k

    lat_col = lat.reshape(-1, 1)
    lon_col = lon.reshape(-1, 1)
    lat_row = lat.reshape(1, -1)
    lon_row = lon.reshape(1, -1)

    for start in range(0, n_poi, args.chunk):
        end = min(start + args.chunk, n_poi)
        dist = haversine_block(lat_col[start:end], lon_col[start:end], lat_row, lon_row)

        # 空间滞后暴露: W_sigma @ pop, 对角线 (自身) 置零
        for bi, sigma in enumerate(bandwidths):
            w = np.exp(-dist / sigma)
            block_rows = np.arange(end - start)
            w[block_rows, block_rows + start] = 0.0  # 对角线 (自身) 置零
            lags[start:end, bi] = w @ pop

        # 局部密度: 1km 内 POI 数 (不含自身)
        density[start:end] = ((dist < 1000.0) & (dist > 0)).sum(axis=1)

        # KNN 距离: 每行排序取前 k+1 (含自身 0 距离)
        dpart = np.partition(dist, k, axis=1)[:, 1:k + 1]  # 跳过自身 0
        knn_sum[start:end] = dpart.sum(axis=1)
        knn_cnt[start:end] = (dpart > 0).sum(axis=1)

    knn_dist = knn_sum / np.maximum(knn_cnt, 1.0)

    # 4. 拼装 9 维特征
    rad_lat = np.radians(lat)
    rad_lon = np.radians(lon)
    feat = np.stack([
        np.sin(rad_lat), np.cos(rad_lat),
        np.sin(rad_lon), np.cos(rad_lon),
        np.log1p(lags[:, 0]),
        np.log1p(lags[:, 1]),
        np.log1p(lags[:, 2]),
        np.log1p(density),
        np.log1p(knn_dist),
    ], axis=1)

    # 5. 全列 z-score 标准化
    mean = feat.mean(axis=0, keepdims=True)
    std = feat.std(axis=0, keepdims=True) + 1e-8
    feat = (feat - mean) / std
    feat = feat.astype(np.float32)

    out_path = os.path.join(ds_dir, f'{args.dataset}.spatialiv')
    feat.tofile(out_path)
    print(f'  保存: {out_path}  shape={feat.shape}')

    # 附带保存标准化参数 (可复现/调试)
    np.savez(os.path.join(ds_dir, f'{args.dataset}.spatialiv_stats.npz'),
             mean=mean.astype(np.float32), std=std.astype(np.float32))
    print('=== 完成 ===')


if __name__ == '__main__':
    main()
