r"""方向 A: 地理分层反事实评估 (geography-stratified evaluation).

动机: 聚合 HR/NDCG 测不出"模型推荐的是偏好还是邻近"。把测试集按
ground-truth POI 到用户历史签到重心的距离分层:
  - 近桶: 访问可被地理暴露解释 (顺路) —— 基线的舒适区
  - 远桶: 只能由偏好解释 —— 去混杂模型的机制性证据
若 SDIV 在远桶显著占优而近桶不劣, 即"因果净化有效"的可测量签名。

用法:
  python eval_geo_strata.py --dataset Gowalla-CA --ckpt saved/StuRec-xxx.pth --tag sdiv
  python eval_geo_strata.py --dataset Gowalla-CA --ckpt saved/StuRec-yyy.pth --tag plain
  python eval_geo_strata.py --compare out_sdiv.json out_plain.json

输出: 语义桶 (0-500m / 500m-2km / 2-10km / >10km) + 十分位的 hit@5/10/20, ndcg@10。
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, '.')

from recbole.config import Config
from recbole.data import data_preparation
from student import StuRec
from data.dataset import StuRecDataset

EARTH_R = 6371000.0
SEM_BINS = [0, 500, 2000, 10000, np.inf]
SEM_LABELS = ['<0.5km', '0.5-2km', '2-10km', '>10km']


def haversine_np(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def load_coords(config, dataset):
    r"""内部 item id -> (lat, lon); 坐标来自 filtered meta (与 step3 同源).

    注意: RecBole 的 item token 是 poi2id.json 的行号, 需先反查原始 POI_id 再对 meta。
    """
    import json as _json
    ds_dir = os.path.join(config['data_path'])
    meta = glob.glob(os.path.join(ds_dir, '*_filtered_meta.csv'))[0]
    df = pd.read_csv(meta, usecols=['POI_id', 'latitude', 'longitude'])
    df['POI_id'] = df['POI_id'].astype(str)
    coords = df.groupby('POI_id')[['latitude', 'longitude']].mean()
    with open(os.path.join(ds_dir, 'poi2id.json'), encoding='utf-8') as f:
        id2poi = {v: k for k, v in _json.load(f).items()}
    n = dataset.item_num
    lat = np.full(n, np.nan)
    lon = np.full(n, np.nan)
    hit = 0
    for i, tok in enumerate(dataset.field2id_token['item_id']):
        if tok == '[PAD]':
            continue
        pid = id2poi.get(int(tok)) if str(tok).lstrip('-').isdigit() else str(tok)
        if pid is not None and str(pid) in coords.index:
            lat[i], lon[i] = coords.loc[str(pid), 'latitude'], coords.loc[str(pid), 'longitude']
            hit += 1
    print(f'坐标匹配: {hit}/{n - 1}')
    if hit == 0:
        raise SystemExit('坐标匹配为 0 — poi2id.json 与 meta 的 POI_id 格式不一致, 把两者的前几个键发我')
    return lat, lon


@torch.no_grad()
def evaluate_strata(args):
    state = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    fcd = state['config'].final_config_dict
    # 从 ckpt 恢复量化/结构配置, 防止 x4/x8/plain 串配
    inherit = {}
    for k in ['code_dim', 'index_suffix', 'student_plain', 'kd_decomposed',
              'route_score_weight', 'route_tau', 'geo_score_weight', 'lambda_iv']:
        if k in fcd:
            inherit[k] = fcd[k]
    print(f'[{args.tag}] 继承配置: {inherit}')

    config = Config(model=StuRec, dataset=args.dataset,
                    config_file_list=['props/StuRec.yaml', 'props/finetune.yaml'],
                    config_dict={'show_progress': False, 'gpu_id': args.gpu, **inherit})
    ds = StuRecDataset(config)
    _, _, test_data = data_preparation(config, ds)
    model = StuRec(config, test_data.dataset).to(config['device'])
    model.load_state_dict(state['state_dict'], strict=True)
    model.eval()
    model.pq_codes = model.pq_codes.to(config['device'])

    lat, lon = load_coords(config, test_data.dataset)

    TOPK = [5, 10, 20]
    ranks_all, dist_all = [], []
    for batch in test_data:
        inter = batch[0] if isinstance(batch, tuple) else batch
        inter = inter.to(config['device'])
        seq = inter[model.ITEM_SEQ].cpu().numpy()          # [B, L]
        lens = inter[model.ITEM_SEQ_LEN].cpu().numpy()     # [B]
        gt = inter[model.POS_ITEM_ID].cpu().numpy()        # [B]
        scores = model.full_sort_predict(inter)            # [B, N]
        # 每样本 gt 的排名 (0-based, 降序)
        s_gt = scores.gather(1, torch.from_numpy(gt).to(scores.device).unsqueeze(1))
        rank = (scores > s_gt).sum(dim=1).cpu().numpy()
        ranks_all.append(rank)
        # 历史重心 (中位数) 到 gt 的距离
        for b in range(len(gt)):
            h = seq[b, :lens[b]]
            h = h[h > 0]
            if len(h) == 0 or np.isnan(lat[gt[b]]):
                dist_all.append(np.nan)
                continue
            hlat, hlon = lat[h], lon[h]
            m = np.isfinite(hlat)
            if m.sum() == 0:
                dist_all.append(np.nan)
                continue
            d = haversine_np(np.median(hlat[m]), np.median(hlon[m]), lat[gt[b]], lon[gt[b]])
            dist_all.append(d)
    ranks = np.concatenate(ranks_all)
    dist = np.array(dist_all, dtype=float)

    valid = np.isfinite(dist)
    print(f'样本: {len(ranks)}, 有坐标可分层: {valid.sum()} ({valid.mean():.1%})')

    def bucket_metrics(mask):
        r = ranks[mask]
        n = len(r)
        if n == 0:
            return None
        out = {'n': int(n)}
        for k in TOPK:
            out[f'hit@{k}'] = float((r < k).mean())
        ndcg = np.where(r < 10, 1.0 / np.log2(r + 2), 0.0)
        out['ndcg@10'] = float(ndcg.mean())
        return out

    result = {'dataset': args.dataset, 'tag': args.tag, 'ckpt': args.ckpt,
              'overall': bucket_metrics(np.ones(len(ranks), bool)), 'semantic': {}, 'decile': {}}
    print('\n== 语义距离桶 ==')
    print(f"{'桶':<10}{'n':>7}{'hit@5':>9}{'hit@10':>9}{'hit@20':>9}{'ndcg@10':>9}")
    for lo, hi, lab in zip(SEM_BINS[:-1], SEM_BINS[1:], SEM_LABELS):
        m = valid & (dist >= lo) & (dist < hi)
        bm = bucket_metrics(m)
        if bm:
            result['semantic'][lab] = bm
            print(f"{lab:<10}{bm['n']:>7}{bm['hit@5']:>9.4f}{bm['hit@10']:>9.4f}{bm['hit@20']:>9.4f}{bm['ndcg@10']:>9.4f}")
    print('\n== 距离十分位桶 ==')
    qs = np.quantile(dist[valid], np.linspace(0, 1, 11))
    for i in range(10):
        lo, hi = qs[i], qs[i + 1]
        m = valid & (dist >= lo) & (dist <= hi if i == 9 else dist < hi)
        bm = bucket_metrics(m)
        if bm:
            lab = f'D{i + 1}'
            result['decile'][lab] = bm
            print(f"{lab} ({lo:,.0f}-{hi:,.0f}m){'':<3}{bm['n']:>6}{bm['hit@5']:>9.4f}{bm['hit@10']:>9.4f}{bm['hit@20']:>9.4f}{bm['ndcg@10']:>9.4f}")

    out_path = args.save or f'geo_strata_{args.dataset}_{args.tag}.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f'\n已保存: {out_path}')


def compare(path_a, path_b):
    a = json.load(open(path_a, encoding='utf-8'))
    b = json.load(open(path_b, encoding='utf-8'))
    print(f"A = {a['tag']} ({a['ckpt']})\nB = {b['tag']} ({b['ckpt']})\n")
    print(f"{'桶':<12}{'n':>7}{'A hit@10':>10}{'B hit@10':>10}{'Δ(A-B)':>9}{'A ndcg':>9}{'B ndcg':>9}{'Δ':>8}")
    for section in ['semantic', 'decile']:
        print(f'-- {section} --')
        for lab in a.get(section, {}):
            if lab not in b.get(section, {}):
                continue
            ra, rb = a[section][lab], b[section][lab]
            d1 = ra['hit@10'] - rb['hit@10']
            d2 = ra['ndcg@10'] - rb['ndcg@10']
            print(f"{lab:<12}{ra['n']:>7}{ra['hit@10']:>10.4f}{rb['hit@10']:>10.4f}{d1:>+9.4f}{ra['ndcg@10']:>9.4f}{rb['ndcg@10']:>9.4f}{d2:>+8.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='Gowalla-CA')
    parser.add_argument('--ckpt', type=str, default=None)
    parser.add_argument('--tag', type=str, default='model')
    parser.add_argument('--save', type=str, default=None)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--compare', nargs=2, default=None, metavar=('A.json', 'B.json'))
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        evaluate_strata(args)
