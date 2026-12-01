r"""一阶段工具强度诊断 (只读, 不改任何文件/模型).

对已训教师计算计量经济学的弱工具检验:
  - First-stage R^2: Z 对序列表示 X 的解释力 (逐隐维平均)
  - 部分 F 统计量 (weak IV test, Stock-Yogo 经验阈 F<10 为弱工具)
  - 排他性代理: cos^2(X_hat, V)
运行: python check_iv_strength.py
"""
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, '.')
from recbole.config import Config
from recbole.data import data_preparation
from teacher import TeaRec
from data.dataset import TeaRecDataset


def first_stage(ds, ckpt):
    cfg = Config(model=TeaRec, dataset=ds, config_file_list=['props/TeaRec.yaml', 'props/finetune.yaml'],
                 config_dict={'show_progress': False, 'gpu_id': 0, 'use_graph_refiner': False})
    d = TeaRecDataset(cfg)
    _, valid_data, _ = data_preparation(cfg, d)
    m = TeaRec(cfg, valid_data.dataset).to(cfg['device'])
    m.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict'])
    m.eval()
    sdiv = m.sdiv
    n_sample, r2_sum, f_sum, orth_sum = 0, 0.0, 0.0, 0.0
    with torch.no_grad():
        for batch in valid_data:
            b = batch[0] if isinstance(batch, tuple) else batch
            b = b.to(cfg['device'])
            seq, ln = b[m.ITEM_SEQ], b[m.ITEM_SEQ_LEN]
            B, L = seq.shape
            pos = torch.arange(L, device=seq.device).unsqueeze(0).expand_as(seq)
            emb = m.moe_adaptor(m.plm_embedding(seq)) + m.position_embedding(pos)
            if m.train_stage == 'transductive_ft' and m.item_embedding is not None:
                emb = emb + m.item_embedding(seq)
            emb = m.dropout(m.LayerNorm(emb))
            X = m.trm_encoder(emb, m.get_attention_mask(seq), output_all_encoded_layers=True)[-1]
            z = sdiv.iv_encoder(m.iv_feats[seq]) + sdiv.position_embedding(pos)
            x_hat = sdiv.stage1_norm(z + sdiv.stage1_net(z))
            V = X - x_hat
            mask = (torch.arange(L, device=seq.device).unsqueeze(0) < ln.unsqueeze(-1)).float().unsqueeze(-1)
            nm = int(mask.sum().item())
            sse = (((X - x_hat) ** 2) * mask).sum().item()
            mu = (X * mask).sum((0, 1)) / max(nm, 1)
            sst = (((X - mu) ** 2) * mask).sum().item()
            r2 = 1 - sse / max(sst, 1e-8)
            # 部分 F: R^2/(1-R^2) * (n - k_z - 1)/k_z, k_z=9 (工具维数)
            n_eff = nm * X.shape[-1] / X.shape[-1] + nm  # 有效样本 = 有效 token 数
            f = (r2 / max(1 - r2, 1e-8)) * ((n_eff - 10) / 9) if n_eff > 20 else float('nan')
            cos = (((F.normalize(x_hat, -1) * F.normalize(V, -1)).sum(-1)) ** 2 * mask.squeeze(-1)).sum().item()
            r2_sum += r2 * nm; f_sum += f * nm; orth_sum += cos; n_sample += nm
    print(f'{ds}: 一阶段 R2 = {r2_sum/n_sample:.4f} | 部分 F = {f_sum/n_sample:.1f} '
          f'(F>10 强工具) | 排他性代理 cos2 = {orth_sum/n_sample:.4f} | 有效token {n_sample}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='Gowalla-CA')
    parser.add_argument('--ckpt', type=str, required=True)
    args, _ = parser.parse_known_args()
    first_stage(args.dataset, args.ckpt)
