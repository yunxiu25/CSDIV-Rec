import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from recbole.model.sequential_recommender.sasrec import SASRec
from spatial_iv import SpatialIVModule, CausalGraphRefiner


class MoEAdaptorLayer(nn.Module):
    def __init__(self, n_exps, layers, dropout=0.0, noise=True):
        super().__init__()
        self.n_exps = n_exps
        self.noisy_gating = noise
        self.experts = nn.ModuleList([nn.Linear(layers[0], layers[1], dropout) for i in range(n_exps)])
        self.w_gate = nn.Parameter(torch.zeros(layers[0], n_exps), requires_grad=True)
        self.w_noise = nn.Parameter(torch.zeros(layers[0], n_exps), requires_grad=True)

    def noisy_top_k_gating(self, x, apply_noise, noise_epsilon=1e-2):
        clean_logits = x @ self.w_gate
        # 支持显式关闭噪音, 拯救目标候选池的坐标崩溃
        if self.noisy_gating and apply_noise:
            raw_noise_stddev = x @ self.w_noise
            noise_stddev = ((F.softplus(raw_noise_stddev) + noise_epsilon))
            noisy_logits = clean_logits + (torch.randn_like(clean_logits).to(x.device) * noise_stddev)
            logits = noisy_logits
        else:
            logits = clean_logits
        return F.softmax(logits, dim=-1)

    def forward(self, x, apply_noise=None):
        if apply_noise is None:
            apply_noise = self.training
        gates = self.noisy_top_k_gating(x, apply_noise)
        expert_outputs = [self.experts[i](x).unsqueeze(-2) for i in range(self.n_exps)]
        expert_outputs = torch.cat(expert_outputs, dim=-2)
        multiple_outputs = gates.unsqueeze(-1) * expert_outputs
        return multiple_outputs.sum(dim=-2)


class TeaRec(SASRec):
    r"""教师模型: SASRec 主干 + 空间深度工具变量 (SDIV) 因果净化 + 净化图推理 (SDIV-G).

    因果框架 (计量经济学两阶段 IV):
        Stage-1 暴露网络: X_hat = E[X|Z] (Z = 空间滞后暴露工具)
        控制函数残差:     V = X - sg(X_hat)  去混杂偏好信号
        Stage-2 结构函数: score = <g_pref(V), e> + beta * <g_geo(X_hat), e>

    SDIV-G 融合 (嫁接 MLCE-GCGR [Pu et al., TKDE 2026] 的优点):
        在去混杂残差 V 上做序列内全局图推理 (语义先验边 + 多轮门控精炼),
        零初始化安全门保证初始化时与纯 SDIV 完全等价 (use_graph_refiner 可消融).
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.train_stage = config['train_stage']
        self.temperature = config['temperature']
        self.lam = config['lambda']
        self.item_embedding = nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)

        if self.train_stage in ['inductive_ft']:
            self.item_embedding = None
        if self.train_stage in ['transductive_ft']:
            self.plm_embedding = copy.deepcopy(dataset.plm_embedding)

        self.moe_adaptor = MoEAdaptorLayer(config['n_exps'], config['adaptor_layers'], config['adaptor_dropout_prob'])

        # === 空间深度工具变量模块 ===
        iv_feats = getattr(dataset, 'spatial_iv_features', None)
        if iv_feats is None:
            iv_feats = torch.zeros(self.n_items, 9)
        self.register_buffer('iv_feats', iv_feats.float())
        self.sdiv = SpatialIVModule(config, self.iv_feats.shape[-1], self.hidden_size)
        self.lambda_iv = config['lambda_iv'] if 'lambda_iv' in config else 0.1
        self.lambda_orth = config['lambda_orth'] if 'lambda_orth' in config else 0.05

        # === SDIV-G: GCGR 优点的净化移植 (序列内全局图推理, 作用于 IV 净化残差) ===
        # use_graph_refiner=False 时退化为纯 SDIV (消融/基线开关)
        self.use_graph_refiner = config['use_graph_refiner'] if 'use_graph_refiner' in config else True
        prior_emb = getattr(dataset, 'semantic_prior_emb', None)
        if self.use_graph_refiner and prior_emb is not None:
            self.register_buffer('prior_emb', prior_emb.float())
            self.graph_refiner = CausalGraphRefiner(config, self.hidden_size)
        else:
            self.prior_emb = None
            self.graph_refiner = None
            self.use_graph_refiner = False

    def _get_all_item_emb_fused(self):
        # 稳定的目标候选商品特征池 (强行关闭 MoE 抖动噪音)
        all_item_emb = self.plm_embedding.weight
        all_item_emb_fused = self.moe_adaptor(all_item_emb, apply_noise=False)
        if self.train_stage == 'transductive_ft' and self.item_embedding is not None:
            all_item_emb_fused = all_item_emb_fused + self.item_embedding.weight
        return all_item_emb_fused

    def get_causal_candidate_scores(self, item_seq, item_seq_len):
        r"""SDIV 两阶段打分: 去混杂偏好效应 + 受控空间语境效应."""
        B, L = item_seq.shape
        position_ids = torch.arange(L, dtype=torch.long, device=item_seq.device).unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)

        item_emb_list = self.moe_adaptor(self.plm_embedding(item_seq))
        input_emb = item_emb_list + position_embedding
        if self.train_stage == 'transductive_ft' and self.item_embedding is not None:
            input_emb = input_emb + self.item_embedding(item_seq)
        input_emb = self.dropout(self.LayerNorm(input_emb))

        extended_attention_mask = self.get_attention_mask(item_seq)
        # 处理变量 X: Transformer 序列表示 (内生, 含地理暴露混杂)
        treat_feats = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)[-1]

        # 两阶段 IV: 一阶段暴露预测 + 控制函数残差 + 结构头
        h_pref, h_geo, iv_losses, v_resid = self.sdiv(
            treat_feats, self.iv_feats[item_seq], item_seq_len, return_resid=True)

        # SDIV-G: 在净化残差上做 GCGR 式序列内全局图推理 (gamma 零初始化, 不影响基线)
        if self.use_graph_refiner:
            v_resid = self.graph_refiner(v_resid, self.prior_emb[item_seq], item_seq_len)
            h_pref = self.sdiv.pref_head(v_resid)

        all_item_emb_fused = self._get_all_item_emb_fused()
        all_item_emb_norm = F.normalize(all_item_emb_fused, dim=-1, eps=1e-8)
        h_pref_norm = F.normalize(h_pref, dim=-1, eps=1e-8)
        h_geo_norm = F.normalize(h_geo, dim=-1, eps=1e-8)

        last_pref = self.gather_indexes(h_pref_norm, item_seq_len - 1)
        last_geo = self.gather_indexes(h_geo_norm, item_seq_len - 1)

        base_scores = torch.matmul(last_pref, all_item_emb_norm.transpose(0, 1))
        geo_scores = torch.matmul(last_geo, all_item_emb_norm.transpose(0, 1))
        scores_raw = base_scores + self.sdiv.geo_score_weight * geo_scores

        return scores_raw, h_pref_norm, all_item_emb_norm, iv_losses

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        pos_items = interaction[self.POS_ITEM_ID]
        scores_raw, _, _, iv_losses = self.get_causal_candidate_scores(item_seq, item_seq_len)
        logits = scores_raw / self.temperature if self.temperature > 0 else scores_raw
        ce_loss = self.loss_fct(logits, pos_items)
        # CE + 一阶段矩条件 + 正交性惩罚
        return ce_loss + self.lambda_iv * iv_losses['iv'] + self.lambda_orth * iv_losses['orth']

    def get_teacher_outputs(self, interaction, raw=False):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        scores_raw, h_pref_norm, all_item_emb_norm, _ = self.get_causal_candidate_scores(item_seq, item_seq_len)

        if raw:
            # oral 范式消融: 对齐教师未经 SDIV 净化的原始序列输出
            B, L = item_seq.shape
            position_ids = torch.arange(L, dtype=torch.long, device=item_seq.device).unsqueeze(0).expand_as(item_seq)
            item_emb_list = self.moe_adaptor(self.plm_embedding(item_seq))
            input_emb = item_emb_list + self.position_embedding(position_ids)
            if self.train_stage == 'transductive_ft' and self.item_embedding is not None:
                input_emb = input_emb + self.item_embedding(item_seq)
            input_emb = self.LayerNorm(input_emb)
            extended_attention_mask = self.get_attention_mask(item_seq)
            treat_feats = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)[-1]
            last_raw = self.gather_indexes(F.normalize(treat_feats, dim=-1, eps=1e-8), item_seq_len - 1)
            return scores_raw.detach(), last_raw.detach()

        # 蒸馏表征目标: 教师最后位置的去混杂偏好状态 (与学生最后位置同构对齐,
        # oral 版 EffiPOI 范式 —— 池化输出模长过小会导致对齐损失数值塌缩)
        last_pref = self.gather_indexes(h_pref_norm, item_seq_len - 1)

        return scores_raw.detach(), last_pref.detach()

    def get_teacher_decomposed(self, interaction):
        r"""分解蒸馏接口 (2026-10-01): 分别返回教师 base/geo 双头的打分.

        混合总分布 KL 会让双头各自的知识在求和中互相淹没 (plain 学生只能
        学到教师的 84%); 分解后学生双头获得各自独立的监督信号.
        """
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        B, L = item_seq.shape
        position_ids = torch.arange(L, dtype=torch.long, device=item_seq.device).unsqueeze(0).expand_as(item_seq)
        item_emb_list = self.moe_adaptor(self.plm_embedding(item_seq))
        input_emb = item_emb_list + self.position_embedding(position_ids)
        if self.train_stage == 'transductive_ft' and self.item_embedding is not None:
            input_emb = input_emb + self.item_embedding(item_seq)
        input_emb = self.LayerNorm(input_emb)
        extended_attention_mask = self.get_attention_mask(item_seq)
        treat_feats = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)[-1]
        h_pref, h_geo, _, v_resid = self.sdiv(treat_feats, self.iv_feats[item_seq], item_seq_len, return_resid=True)
        if self.use_graph_refiner:
            v_resid = self.graph_refiner(v_resid, self.prior_emb[item_seq], item_seq_len)
            h_pref = self.sdiv.pref_head(v_resid)

        all_item_emb_norm = F.normalize(self._get_all_item_emb_fused(), dim=-1, eps=1e-8)
        h_pref_norm = F.normalize(h_pref, dim=-1, eps=1e-8)
        h_geo_norm = F.normalize(h_geo, dim=-1, eps=1e-8)
        last_pref = self.gather_indexes(h_pref_norm, item_seq_len - 1)
        last_geo = self.gather_indexes(h_geo_norm, item_seq_len - 1)
        base_scores = torch.matmul(last_pref, all_item_emb_norm.transpose(0, 1))
        geo_scores = torch.matmul(last_geo, all_item_emb_norm.transpose(0, 1))
        return base_scores.detach(), geo_scores.detach(), last_pref.detach()

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        scores_raw, _, _, _ = self.get_causal_candidate_scores(item_seq, item_seq_len)
        return scores_raw
