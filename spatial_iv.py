import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialIVModule(nn.Module):
    r"""Spatial Deep Instrumental Variables module (SDIV, 空间深度工具变量模块).

    计量经济学设定 (借鉴 DeepIV [Hartford et al., ICML 2017], DFIV [Xu et al., ICLR 2021]
    与空间计量经济学的空间滞后工具 W·X 构造):

        Y  (结果变量)   : 用户下一个访问的 POI
        X  (处理变量)   : 历史交互序列的 Transformer 表示 (内生: 混入地理暴露偏差)
        U  (未观测混杂) : 用户未观测的空间语境 (同时决定历史暴露与未来访问)
        Z  (工具变量)   : 每个 POI 的空间滞后暴露 —— 其他用户在其地理邻域内的
                          聚合签到强度 (多带宽距离衰减), 外生于该用户偏好

    两阶段估计 (Deep IV + 控制函数 2SRI):
        Stage-1 (暴露网络)  : X_hat = f1(Z)              预测 E[X|Z], 工具可解释的地理成分
        控制函数残差        : V = X - sg(X_hat)          去混杂后的偏好信号
        Stage-2 (结构函数)  : score = <g_pref(V), e> + beta * <g_geo(X_hat), e>
        矩条件代理惩罚      : cos(X_hat, V)^2 -> 0       E[V|Z]=0 的代理约束

    工具变量为 POI 级特征, 与商品 ID 表无关, 因此在学生的 PQ 量化表征上同样适用
    (因果净化不依赖 ID 嵌入, 与高效推荐的量化框架天然兼容).
    """

    def __init__(self, config, iv_feat_dim, hidden_size):
        super(SpatialIVModule, self).__init__()
        self.hidden_size = hidden_size
        self.max_seq_length = config['max_item_list_length'] if 'max_item_list_length' in config else 50
        self.iv_dropout_prob = config['iv_dropout'] if 'iv_dropout' in config else 0.1
        self.iv_hidden_size = config['iv_hidden_size'] if 'iv_hidden_size' in config else 128
        # beta: 受控空间语境效应的权重 (消融开关: 设为 0 即纯偏好效应)
        self.geo_score_weight = config['geo_score_weight'] if 'geo_score_weight' in config else 0.3
        self.iv_feat_dim = iv_feat_dim

        # 工具变量编码器: 原始空间特征 -> 工具嵌入
        self.iv_encoder = nn.Sequential(
            nn.Linear(iv_feat_dim, self.iv_hidden_size),
            nn.GELU(),
            nn.Dropout(self.iv_dropout_prob),
            nn.Linear(self.iv_hidden_size, hidden_size),
        )

        # Stage-1 暴露网络: 仅凭空间工具 (含次序信息) 预测处理表示 E[X|Z]
        self.position_embedding = nn.Embedding(self.max_seq_length, hidden_size)
        self.stage1_net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(self.iv_dropout_prob),
            nn.Linear(hidden_size, hidden_size),
        )
        self.stage1_norm = nn.LayerNorm(hidden_size)

        # Stage-2 结构头: 去混杂偏好路径 + 可观测空间语境路径
        self.pref_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.geo_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )

    @staticmethod
    def _length_mask(item_seq_len, max_len):
        # item_seq_len: [B], 返回 [B, L] bool, 位置 < len 为有效
        pos = torch.arange(max_len, device=item_seq_len.device).unsqueeze(0)
        return pos < item_seq_len.unsqueeze(-1)

    def forward(self, treat_feats, iv_feats_seq, item_seq_len, return_resid=False):
        r"""执行两阶段 IV 估计.

        Args:
            treat_feats:  [B, L, H]  处理变量 X (Transformer 序列输出)
            iv_feats_seq: [B, L, D]  逐 POI 的空间工具原始特征
            item_seq_len: [B]        各样本的真实序列长度
            return_resid: 若为 True, 额外返回控制函数残差 v_resid (供 SDIV-G 图精炼使用)

        Returns:
            h_pref:   [B, L, H] 去混杂偏好状态 (控制函数残差的非线性投影)
            h_geo:    [B, L, H] 工具可解释的空间语境状态
            iv_losses: dict  {'iv': 一阶段矩条件损失, 'orth': 正交性惩罚}
            (return_resid=True 时) v_resid: [B, L, H] 控制函数残差
        """
        B, L, H = treat_feats.shape
        valid_mask = self._length_mask(item_seq_len, L).float()  # [B, L]

        pos_ids = torch.arange(L, device=treat_feats.device).unsqueeze(0).expand(B, L)
        z = self.iv_encoder(iv_feats_seq) + self.position_embedding(pos_ids)

        # Stage-1: X_hat = E[X|Z]
        x_hat = self.stage1_norm(z + self.stage1_net(z))

        # 控制函数残差: 对 X_hat 停梯度, 防止一阶段被二阶段梯度污染
        v_resid = treat_feats - x_hat.detach()

        # 一阶段矩条件: E[X|Z] 逼近 X (对 X 停梯度)
        diff = ((x_hat - treat_feats.detach()) ** 2).mean(dim=-1) * valid_mask
        loss_iv = diff.sum() / (valid_mask.sum() + 1e-8)

        # 正交性代理惩罚: cos(X_hat, V)^2, E[V|Z]=0 的可微近似
        xh_norm = F.normalize(x_hat, dim=-1, eps=1e-8)
        v_norm = F.normalize(v_resid, dim=-1, eps=1e-8)
        cos_sq = (((xh_norm * v_norm).sum(dim=-1)) ** 2) * valid_mask
        loss_orth = cos_sq.sum() / (valid_mask.sum() + 1e-8)

        h_pref = self.pref_head(v_resid)
        h_geo = self.geo_head(x_hat)

        if return_resid:
            return h_pref, h_geo, {'iv': loss_iv, 'orth': loss_orth}, v_resid
        return h_pref, h_geo, {'iv': loss_iv, 'orth': loss_orth}

    def step_attention_pooling(self, h_states, pos_item_emb, item_seq_len, tau=0.1):
        r"""按目标 POI 对各步状态做注意力池化, 提取目标条件化的序列表示.

        Args:
            h_states:     [B, L, H] 逐步状态 (通常为 h_pref)
            pos_item_emb: [B, H]    目标 POI 嵌入 (已归一化)
            item_seq_len: [B]
        Returns:
            [B, H] 池化后的目标条件状态
        """
        B, L, H = h_states.shape
        valid = self._length_mask(item_seq_len, L)
        step_logits = torch.einsum('blh,bh->bl', h_states, pos_item_emb) / tau
        step_logits = step_logits.masked_fill(~valid, -1e9)
        alpha = F.softmax(step_logits, dim=-1)
        return torch.einsum('blh,bl->bh', h_states, alpha)


class CausalGraphRefiner(nn.Module):
    r"""GCGR 优点的净化移植: 在 IV 去混杂残差上做序列内全局因果图推理 (SDIV-G).

    借鉴 MLCE-GCGR (Pu et al., TKDE 2026) 的三个优点:
        1) 序列内全局图推理: 语义相关的 POI 互相交换信息 (全局依赖建模)
        2) 多轮迭代精炼 (LI=2, 模拟人类多遍阅读式推理)
        3) 门控消息传递: mention-context 与 event-context 的门控融合

    与旧 GCGR 适配的关键区别 (也是 SDIV 侧的修正):
        - 图推理发生在 IV 净化残差 V 上, 而非混杂的原始特征: 语义先验只提供
          "边结构"知识, 消息内容来自去混杂表示, 避免把相关性当因果固化
        - 边权为可学习混合: (1-s)*cos(V_i,V_j) + s*cos(E_i,E_j), E 为 PLM 语义先验
        - 仅序列内 [B,L,L], 无全表 [B,L,N] 路由、无 .cpu() 同步 —— 效率保留
        - 有界安全门 gamma = gamma_max*tanh(gamma_raw): 初始输出恒等于输入 (退化为纯
          SDIV), 且 |gamma| <= gamma_max 保证图精炼扰动有界; 模型总可将 gamma 推回
          0 精确恢复纯 SDIV, 构成结构性的"融合不降低"保证
    """

    def __init__(self, config, hidden_size):
        super(CausalGraphRefiner, self).__init__()
        self.hidden_size = hidden_size
        self.n_turns = config['n_reason_turns'] if 'n_reason_turns' in config else 2
        self.tau = config['graph_prior_tau'] if 'graph_prior_tau' in config else 0.1
        # 语义先验 vs 净化相似度的可学习混合比, 带上限约束:
        # s = prior_mix_max * sigmoid(logit), 先验最多贡献 prior_mix_max 的边权 logits.
        # (v1 实测: 无上限时 s -> 0.95, 语义先验重新主导 = 在 SDIV 内部复现 GCGR 捷径,
        #  导致 hit@10/20 轻微下滑; 上限约束强制净化表示为边权主体)
        self.prior_mix_max = config['prior_mix_max'] if 'prior_mix_max' in config else 0.3
        self.prior_mix_logit = nn.Parameter(torch.zeros(1))
        # 多轮门控消息传递 (GCGR 结构)
        self.W_m = nn.Linear(hidden_size, hidden_size)
        self.W_e = nn.Linear(hidden_size, hidden_size)
        self.gate = nn.Linear(hidden_size * 2, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        # 有界安全门: gamma = gamma_max * tanh(gamma_raw / gamma_max)
        # (多种子实测: 无界 gamma 在部分种子冲到 ~0.8 导致性能下降; 有界化后
        #  |gamma| <= gamma_max, 且模型总可将 gamma 推回 0 精确恢复纯 SDIV,
        #  构成结构性的"融合不降低"保证)
        self.gamma_max = config['refiner_gamma_max'] if 'refiner_gamma_max' in config else 0.2
        self.gamma_raw = nn.Parameter(torch.zeros(1))

    def forward(self, v_resid, prior_emb_seq, item_seq_len):
        r"""
        Args:
            v_resid:       [B, L, H]  IV 控制函数残差 (净化后的偏好信号)
            prior_emb_seq: [B, L, Dp] 逐 POI 的 PLM 语义先验嵌入 (已归一化)
            item_seq_len:  [B]
        Returns:
            [B, L, H] 图推理精炼后的残差表示 (gamma=0 时恒等于 v_resid)
        """
        B, L, H = v_resid.shape
        valid = SpatialIVModule._length_mask(item_seq_len, L)  # [B, L]

        v_n = F.normalize(v_resid, dim=-1, eps=1e-8)
        e_n = F.normalize(prior_emb_seq, dim=-1, eps=1e-8)
        s = self.prior_mix_max * torch.sigmoid(self.prior_mix_logit)
        # 混合边权: 净化表示相似度 (可学习) + 语义先验相似度 (知识)
        logits = (1.0 - s) * torch.bmm(v_n, v_n.transpose(1, 2)) \
            + s * torch.bmm(e_n, e_n.transpose(1, 2))
        # 因果掩码 (只能从历史位置获取消息) + padding 掩码 (消息来源必须有效)
        causal = torch.tril(torch.ones(L, L, device=v_resid.device, dtype=torch.bool))
        src_valid = valid.unsqueeze(1).expand(B, L, L)
        logits = logits.masked_fill(~(causal.unsqueeze(0) & src_valid), -1e9)
        adj = F.softmax(logits / self.tau, dim=-1)

        # 多轮门控消息传递 (GCGR 迭代精炼)
        state = v_resid
        for _ in range(self.n_turns):
            msg = torch.bmm(adj, self.W_m(state))              # mention-level 上下文
            evt = self.W_e(state)                              # event-level 上下文
            g = torch.sigmoid(self.gate(torch.cat([msg, evt], dim=-1)))
            state = self.layer_norm(state + g * msg)

        # 有界残差门: |gamma| <= gamma_max, gamma=0 时输出恒等于输入
        gamma = self.gamma_max * torch.tanh(self.gamma_raw / self.gamma_max)
        return v_resid + gamma * (state - v_resid)
