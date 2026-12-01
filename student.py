import torch
import torch.nn as nn
import torch.nn.functional as F
from recbole.model.layers import TransformerEncoder
from recbole.model.abstract_recommender import SequentialRecommender
from spatial_iv import SpatialIVModule


class StuRec(SequentialRecommender):
    r"""学生模型: PQ 量化编码 + Transformer 主干 + 空间深度工具变量 (SDIV) 因果净化.

    工具变量为 POI 级空间特征, 与商品 ID 表解耦, 因此在量化 (PQ) 表征上依然成立:
    因果净化不依赖 ID 嵌入, 与高效推荐框架天然兼容.
    蒸馏目标对齐教师的"去混杂偏好状态" (控制函数残差路径), 而非含地理混杂的原始表示.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.code_dim = config['code_dim']
        self.code_cap = config['code_cap']
        self.temperature = config['temperature']
        self.fake_idx_ratio = config['fake_idx_ratio']
        self.train_stage = config['train_stage']

        # 设备安全注册: 利用 Buffer 自动绑定硬件生命周期, 无感随网络同步迁移 GPU
        self.register_buffer('pq_codes', dataset.pq_codes)

        self.item_drop_ratio = config['item_drop_ratio'] if 'item_drop_ratio' in config else 0.2

        self.n_layers = config['n_layers']
        self.n_heads = config['n_heads']
        self.hidden_size = config['hidden_size']
        self.inner_size = config['inner_size']
        self.hidden_dropout_prob = config['hidden_dropout_prob']
        self.attn_dropout_prob = config['attn_dropout_prob']
        self.hidden_act = config['hidden_act']
        self.layer_norm_eps = config['layer_norm_eps']
        self.initializer_range = config['initializer_range']
        self.loss_type = config['loss_type']

        self.item_embedding = nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)
        self.pq_code_embedding = nn.Embedding(self.code_dim * (1 + self.code_cap), self.hidden_size, padding_idx=0)
        self.position_embedding = nn.Embedding(self.max_seq_length, self.hidden_size)
        self.trm_encoder = TransformerEncoder(
            n_layers=self.n_layers, n_heads=self.n_heads, hidden_size=self.hidden_size,
            inner_size=self.inner_size, hidden_dropout_prob=self.hidden_dropout_prob,
            attn_dropout_prob=self.attn_dropout_prob, hidden_act=self.hidden_act, layer_norm_eps=self.layer_norm_eps
        )

        # === 空间深度工具变量模块 (与学生量化表征共用同一套 POI 级工具) ===
        iv_feats = getattr(dataset, 'spatial_iv_features', None)
        if iv_feats is None:
            iv_feats = torch.zeros(self.n_items, 9)
        self.register_buffer('iv_feats', iv_feats.float())
        self.sdiv = SpatialIVModule(config, self.iv_feats.shape[-1], self.hidden_size)
        self.lambda_iv = config['lambda_iv'] if 'lambda_iv' in config else 0.1
        self.lambda_orth = config['lambda_orth'] if 'lambda_orth' in config else 0.05
        # KD 超参 (可配置; 默认配方对齐 oral 版 EffiPOI 蒸馏范式, 2026-09-30 二次诊断修正):
        # 此前自研配方 (CE1.0/KL0.5+T_kd=2/cos0.5/池化对齐) 三重失效:
        #   温度叠用 (logits/0.07 再 /T_kd) 使分布过锐, 暗知识丢失;
        #   池化对池化对齐目标不同构; 辅助项权重喧宾夺主挤压 CE.
        # oral 配方: 0.7*CE + 0.3*KL(直接) + 0.1*MSE(最后位置对最后位置) + 0.01*CL
        self.ce_weight = config['ce_weight'] if 'ce_weight' in config else 0.7
        self.kd_weight = config['kd_weight'] if 'kd_weight' in config else 0.3
        self.kd_temperature = config['kd_temperature'] if 'kd_temperature' in config else 1.0
        self.mse_weight = config['mse_weight'] if 'mse_weight' in config else 0.1
        # 分解蒸馏开关: 教师 base/geo 双头分别 KL (2026-10-01 plain 消融确诊
        # 混合 KL 中双头知识互相淹没); kd_geo_ratio 为 geo 头 KL 的相对权重
        self.kd_decomposed = bool(config['kd_decomposed']) if 'kd_decomposed' in config else True
        self.kd_geo_ratio = config['kd_geo_ratio'] if 'kd_geo_ratio' in config else 0.3
        # 多步路由打分: 候选由历史各步去混杂状态按相似度投票 (2026-09-30 CA 诊断:
        # 仅用最后位置状态打分在稀疏数据集上信息瓶颈, test 卡 0.37;
        # 原始 EffiPOI 学生同款 routed_scores 结构, 此处用净化状态自相似度替代语义图)
        self.route_score_weight = config['route_score_weight'] if 'route_score_weight' in config else 0.5
        self.route_tau = config['route_tau'] if 'route_tau' in config else 0.1
        # 路由打分工程参数: 候选分块大小 / 是否训练时梯度检查点.
        # 梯度检查点以双倍前向换显存 (~省3GB); embedding_bag 修复后 8GB 卡通常可关闭提速.
        self.route_chunk = config['route_chunk'] if 'route_chunk' in config else 2048
        self.route_grad_checkpoint = bool(config['route_grad_checkpoint']) if 'route_grad_checkpoint' in config else True
        # 消融开关: student_plain=1 时学生退化为 oral 版 EffiPOI 同款
        # (Transformer 原始输出 + 纯余弦打分, 绕过 SDIV 通路与 IV 辅助损失),
        # 用于定位"学生 SDIV 表征通路"是否为蒸馏瓶颈 (2026-09-30 消融实验)
        self.student_plain = bool(config['student_plain']) if 'student_plain' in config else False
        # 消融开关: sdiv_off=1 仅旁路 SDIV 净化 (h_pref=原始 Transformer 输出,
        # IV 损失置零), 保留 dec-KD/geo 通道/路由等其余配方 —— 与 student_plain
        # 的区别: 隔离"净化表示"本身的净贡献 (h_geo 全零 -> geo 项自然消失)
        self.sdiv_off = bool(config['sdiv_off']) if 'sdiv_off' in config else False

        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)
        self.loss_fct = nn.CrossEntropyLoss()
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def _pq_embed_mean(self, codes):
        r"""内存高效的 PQ 码嵌入均值: F.embedding_bag(mode='mean') 与
        embedding(codes).mean(-2) 数值等价, 但不物化 [.., code_dim, H] 中间张量
        (x8 下 B=2048 时该张量约 15.7GB, 是显存挤爆/被迫开梯度检查点的根源).
        padding_idx=0 与码表定义一致 (码值恒 >=1, 全零包仅出现在 pad item 行, 输出 0).
        """
        shape = codes.shape
        flat = codes.reshape(-1)
        d = shape[-1]
        offsets = torch.arange(0, flat.numel(), d, device=codes.device, dtype=torch.long)
        bag = F.embedding_bag(flat, self.pq_code_embedding.weight, offsets=offsets,
                              mode='mean', padding_idx=0)
        return bag.view(*shape[:-1], -1)

    def forward_full_seq(self, item_seq):
        r"""前向: PQ 量化编码 -> Transformer -> SDIV 两阶段净化."""
        B, L = item_seq.shape
        position_ids = torch.arange(L, dtype=torch.long, device=item_seq.device).unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)

        pq_code_seq = self.pq_codes[item_seq]
        pq_code_emb = self._pq_embed_mean(pq_code_seq)

        input_emb = pq_code_emb + position_embedding

        input_emb = self.dropout(self.LayerNorm(input_emb))
        extended_attention_mask = self.get_attention_mask(item_seq)
        # 处理变量 X: 量化表征上的 Transformer 序列输出
        treat_feats = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)[-1]
        return treat_feats

    def get_sdiv_states(self, item_seq, item_seq_len):
        r"""执行 SDIV: 返回去混杂偏好态 / 空间语境态 / IV 损失.

        student_plain 模式下绕过 SDIV 通路, 直接返回 Transformer 原始输出.
        """
        treat_feats = self.forward_full_seq(item_seq)
        if self.student_plain or self.sdiv_off:
            zero = treat_feats.new_zeros(())
            return treat_feats, torch.zeros_like(treat_feats), {'iv': zero, 'orth': zero}
        h_pref, h_geo, iv_losses = self.sdiv(treat_feats, self.iv_feats[item_seq], item_seq_len)
        return h_pref, h_geo, iv_losses

    def _routed_chunk(self, h_pref_norm, e, valid):
        r"""单个候选块的路由打分 (供梯度检查点重算, 内部无 dropout)."""
        sim = torch.einsum('blh,ch->blc', h_pref_norm, e)        # [B, L, C]
        logits = (sim / self.route_tau).masked_fill(~valid.unsqueeze(-1), -1e9)
        alpha = torch.softmax(logits, dim=1)
        return (sim * alpha).sum(dim=1)                          # [B, C]

    def _routed_scores(self, h_pref_norm, test_item_emb, item_seq_len, chunk=1024):
        r"""多步路由打分 (分块 + 梯度检查点, 控制 8GB 显存).

        对每个候选 POI: alpha_l = softmax_l(<h_pref_l, e_n>/tau),
        routed_n = sum_l alpha_l * <h_pref_l, e_n> —— 历史各步去混杂状态
        按与候选的相似度投票, 候选好当且仅当存在强匹配的历史步
        (对量化噪声鲁棒, 缓解最后位置单点压缩的信息瓶颈).
        """
        B, L, H = h_pref_norm.shape
        N = test_item_emb.shape[0]
        pos = torch.arange(L, device=item_seq_len.device).unsqueeze(0)
        valid = pos < item_seq_len.unsqueeze(-1)  # [B, L]
        outs = []
        for n0 in range(0, N, self.route_chunk):
            e = test_item_emb[n0:n0 + self.route_chunk]           # [C, H]
            if self.training and self.route_grad_checkpoint:
                # 训练时用梯度检查点: 前向只存输入, 反向按块重算 (省 ~3GB 显存)
                outs.append(torch.utils.checkpoint.checkpoint(
                    self._routed_chunk, h_pref_norm, e, valid, use_reentrant=False))
            else:
                outs.append(self._routed_chunk(h_pref_norm, e, valid))
        return torch.cat(outs, dim=1)                            # [B, N]

    def get_scoring_components(self, item_seq, item_seq_len):
        r"""打分组件全集 (供分解蒸馏与推理共用)."""
        h_pref, h_geo, iv_losses = self.get_sdiv_states(item_seq, item_seq_len)
        h_pref_norm = F.normalize(h_pref, dim=-1, eps=1e-8)
        h_geo_norm = F.normalize(h_geo, dim=-1, eps=1e-8)
        test_item_emb = F.normalize(self.calculate_item_emb(), dim=-1, eps=1e-8)
        last_pref = self.gather_indexes(h_pref_norm, item_seq_len - 1)
        last_geo = self.gather_indexes(h_geo_norm, item_seq_len - 1)
        base_scores = torch.matmul(last_pref, test_item_emb.transpose(0, 1))
        if self.student_plain:
            return dict(scores_raw=base_scores, base_scores=base_scores, geo_scores=None,
                        h_pref_norm=h_pref_norm, test_item_emb=test_item_emb,
                        iv_losses=iv_losses, last_pref=last_pref)
        geo_scores = torch.matmul(last_geo, test_item_emb.transpose(0, 1))
        routed_scores = self._routed_scores(h_pref_norm, test_item_emb, item_seq_len)
        scores_raw = (base_scores + self.sdiv.geo_score_weight * geo_scores
                      + self.route_score_weight * routed_scores)
        return dict(scores_raw=scores_raw, base_scores=base_scores, geo_scores=geo_scores,
                    h_pref_norm=h_pref_norm, test_item_emb=test_item_emb,
                    iv_losses=iv_losses, last_pref=last_pref)

    def get_candidate_dependent_scores(self, item_seq, item_seq_len):
        r"""SDIV 两阶段打分: 去混杂偏好效应 + 受控空间语境效应 + 多步路由效应."""
        c = self.get_scoring_components(item_seq, item_seq_len)
        return c['scores_raw'], c['h_pref_norm'], c['test_item_emb'], c['iv_losses']

    def calculate_item_emb(self):
        base_emb = self._pq_embed_mean(self.pq_codes)
        return base_emb

    def generate_fake_neg_item_emb(self, item_index):
        rand_idx = torch.randint_like(input=item_index, high=self.code_cap)
        base_id = (torch.arange(self.code_dim).to(item_index.device) * (self.code_cap + 1)).unsqueeze(0)
        rand_idx = rand_idx + base_id + 1
        mask = torch.bernoulli(torch.full_like(item_index, self.fake_idx_ratio, dtype=torch.float))
        fake_item_idx = torch.where(mask > 0, rand_idx, item_index)
        return self._pq_embed_mean(fake_item_idx)

    def seq_item_contrastive_task(self, seq_output, same_pos_id, interaction):
        pos_id = interaction['item_id']
        pos_pq_code = self.pq_codes[pos_id]
        pos_items_emb = self._pq_embed_mean(pos_pq_code)
        pos_items_emb = F.normalize(pos_items_emb, dim=1, eps=1e-8)

        pos_logits = torch.exp((seq_output * pos_items_emb).sum(dim=1, keepdim=True) / self.temperature)
        neg_logits = torch.matmul(seq_output, pos_items_emb.transpose(0, 1)) / self.temperature
        neg_logits = torch.where(same_pos_id, torch.tensor([-1e9], dtype=torch.float, device=same_pos_id.device), neg_logits)
        neg_logits = torch.exp(neg_logits).sum(dim=1).reshape(-1, 1)

        fake_item_emb = self.generate_fake_neg_item_emb(pos_pq_code)
        fake_item_emb = F.normalize(fake_item_emb, dim=-1, eps=1e-8)
        fake_logits = torch.exp((seq_output * fake_item_emb).sum(dim=1, keepdim=True) / self.temperature)

        return -torch.log(pos_logits / (neg_logits + fake_logits + 1e-8)).mean()

    def PredLoss(self, score_student, score_teacher, T_kd=2.0):
        soft_student = F.log_softmax(score_student / T_kd, dim=1)
        soft_teacher = F.softmax(score_teacher / T_kd, dim=1)
        return F.kl_div(soft_student, soft_teacher, reduction='batchmean') * (T_kd ** 2)

    def forward(self, item_seq, item_seq_len):
        h_pref, _, _ = self.get_sdiv_states(item_seq, item_seq_len)
        return self.gather_indexes(h_pref, item_seq_len - 1)

    def calculate_loss(self, interaction, teacher=None):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        pos_items = interaction[self.POS_ITEM_ID]

        c = self.get_scoring_components(item_seq, item_seq_len)
        student_logits_raw = c['scores_raw']
        h_pref_norm = c['h_pref_norm']
        iv_losses = c['iv_losses']
        student_logits_rec = student_logits_raw / self.temperature if self.temperature > 0 else student_logits_raw
        student_loss = self.loss_fct(student_logits_rec, pos_items)

        # IV 损失: 一阶段矩条件 + 正交性惩罚 (无论是否有教师均生效)
        iv_loss = self.lambda_iv * iv_losses['iv'] + self.lambda_orth * iv_losses['orth']

        if teacher is None:
            return student_loss + iv_loss

        # 学生最后位置去混杂状态 (与教师最后位置输出同构, 用于表征对齐 + 对比学习)
        stu_last = c['last_pref']

        if self.kd_decomposed and not self.student_plain:
            # 分解蒸馏: 教师 base/geo 双头分别 KL, 学生双头获得独立监督
            # (混合总分布 KL 中双头知识互相淹没 —— 2026-10-01 plain 消融确诊)
            t_base, t_geo, teacher_last = teacher.get_teacher_decomposed(interaction)
            tau = self.temperature if self.temperature > 0 else 1.0
            distill_loss = (self.PredLoss(c['base_scores'] / tau, t_base / tau, T_kd=self.kd_temperature)
                            + self.kd_geo_ratio * self.PredLoss(c['geo_scores'] / tau, t_geo / tau, T_kd=self.kd_temperature))
        else:
            teacher_logits_raw, teacher_last = teacher.get_teacher_outputs(interaction, raw=self.student_plain)
            teacher_logits_rec = teacher_logits_raw / self.temperature if self.temperature > 0 else teacher_logits_raw
            # oral 范式: logits/0.07 后直接 KL (kd_temperature=1.0 无叠温, 保留暗知识)
            distill_loss = self.PredLoss(student_logits_rec, teacher_logits_rec, T_kd=self.kd_temperature)

        # 表征对齐: 最后位置对最后位置 MSE (归一化向量, 数值量级健康; oral 范式权重 0.1)
        mse_loss = F.mse_loss(stu_last, teacher_last)

        pos_id = interaction['item_id']
        same_pos_id = (pos_id.unsqueeze(1) == pos_id.unsqueeze(0))
        same_pos_id = torch.logical_xor(same_pos_id, torch.eye(pos_id.shape[0], dtype=torch.bool, device=pos_id.device))
        contrastive_loss = self.seq_item_contrastive_task(stu_last, same_pos_id, interaction)

        loss = (self.ce_weight * student_loss + self.kd_weight * distill_loss
                + self.mse_weight * mse_loss + 0.01 * contrastive_loss + iv_loss)
        return loss

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        scores_raw, _, _, _ = self.get_candidate_dependent_scores(item_seq, item_seq_len)
        return scores_raw
