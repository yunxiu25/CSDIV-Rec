import os
import os.path as osp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from recbole.data.dataset import SequentialDataset


class TeaRecDataset(SequentialDataset):
    def __init__(self, config):
        super().__init__(config)
        self.plm_size = config['plm_size']
        self.plm_suffix = config['plm_suffix']

        plm_embedding_weight = self.load_plm_embedding()
        self.plm_embedding = self.weight2emb(plm_embedding_weight)

        # === 空间深度工具变量 (SDIV): 加载空间工具特征, 缺失时回退 PLM-PCA 伪工具 ===
        self.spatial_iv_features = self.load_spatial_iv_features(plm_embedding_weight)

        # === SDIV-G: 语义先验嵌入 (归一化 PLM, [N, plm_size], 供 CausalGraphRefiner
        #     在批内即时计算序列级语义边权; 不实例化 N×N 矩阵, 无额外显存压力) ===
        self.semantic_prior_emb = self._build_semantic_prior_emb(plm_embedding_weight)

    def _build_semantic_prior_emb(self, plm_embedding_weight):
        plm_tensor = torch.from_numpy(plm_embedding_weight).float()
        plm_tensor_norm = F.normalize(plm_tensor, dim=-1)
        # PCA 降维 (1664 -> prior_pca_dim): 仅用于序列内边权 logits, 低秩投影保留余弦结构,
        # 将 CausalGraphRefiner 的 gather/bmm 开销降低约 6 倍
        pca_dim = self.config['prior_pca_dim'] if 'prior_pca_dim' in self.config else 256
        if pca_dim and plm_tensor_norm.shape[1] > pca_dim:
            centered = plm_tensor_norm - plm_tensor_norm.mean(dim=0, keepdim=True)
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
            proj = centered @ vh[:pca_dim].transpose(0, 1)
            plm_tensor_norm = F.normalize(proj, dim=-1)
        return plm_tensor_norm

    def load_plm_embedding(self):
        feat_path = osp.join(self.config['data_path'], f'{self.dataset_name}.{self.plm_suffix}')
        loaded_feat = np.fromfile(feat_path, dtype=np.float32).reshape(-1, self.plm_size)
        mapped_feat = np.zeros((self.item_num, self.plm_size), dtype=np.float32)
        for i, token in enumerate(self.field2id_token['item_id']):
            if token == '[PAD]': continue
            mapped_feat[i] = loaded_feat[int(token)]
        return mapped_feat

    def load_spatial_iv_features(self, plm_embedding_weight):
        r"""加载离线生成的空间工具变量特征 ({dataset}.spatialiv, 由 step3_generate_spatial_iv.py 产出).

        文件缺失时 (如 PH 无坐标), 回退为 PLM 嵌入的 PCA 主成分作为伪工具,
        仅保证前向可运行, 不具备空间因果识别能力.
        """
        iv_path = osp.join(self.config['data_path'], f'{self.dataset_name}.spatialiv')
        if os.path.exists(iv_path):
            raw = np.fromfile(iv_path, dtype=np.float32)
            # 与 step3 脚本约定的 9 维保持一致
            d_iv = 9
            n_rows = raw.size // d_iv
            raw = raw.reshape(n_rows, d_iv)
            mapped = np.zeros((self.item_num, d_iv), dtype=np.float32)
            for i, token in enumerate(self.field2id_token['item_id']):
                if token == '[PAD]': continue
                oid = int(token)
                if oid < n_rows:
                    mapped[i] = raw[oid]
            print(f'[SDIV] Loaded spatial IV features from {iv_path}, dim={d_iv}')
            return torch.from_numpy(mapped).float()

        # ---- 回退: PLM 嵌入 PCA 伪工具 (无空间识别能力, 仅保证可运行) ----
        print(f'[SDIV] WARNING: {iv_path} not found. '
              f'Fallback to PLM-PCA pseudo instruments (no spatial identification). '
              f'Run data/step3_generate_spatial_iv.py to build real spatial IVs.')
        emb = torch.from_numpy(plm_embedding_weight[1:]).float()  # 跳过 padding 行
        emb = emb - emb.mean(dim=0, keepdim=True)
        # 确定性 PCA (SVD), 取前 32 主成分; 投影行 j 对应 RecBole 内部 ID j+1
        _, _, vh = torch.linalg.svd(emb, full_matrices=False)
        n_comp = min(32, vh.shape[0])
        proj = (emb @ vh[:n_comp].transpose(0, 1)).numpy().astype(np.float32)
        d_iv = proj.shape[1]
        mapped = np.zeros((self.item_num, d_iv), dtype=np.float32)
        if self.item_num - 1 <= proj.shape[0]:
            mapped[1:] = proj[:self.item_num - 1]
        return torch.from_numpy(mapped).float()

    def weight2emb(self, weight):
        plm_embedding = nn.Embedding(self.item_num, self.plm_size, padding_idx=0)
        plm_embedding.weight.requires_grad = False
        plm_embedding.weight.data.copy_(torch.from_numpy(weight))
        return plm_embedding


class StuRecDataset(SequentialDataset):
    def __init__(self, config):
        super().__init__(config)
        self.code_dim = config['code_dim']
        self.code_cap = config['code_cap']
        self.index_suffix = config['index_suffix']

        self.plm_size = config['plm_size']
        self.plm_suffix = config['plm_suffix']

        self.pq_codes = self.load_index()

        plm_embedding_weight = self.load_plm_embedding()
        self.plm_embedding = self.weight2emb(plm_embedding_weight)

        # === 空间深度工具变量 (SDIV): 学生端同步加载 (工具为 POI 级特征, 量化后依然可用) ===
        self.spatial_iv_features = self.load_spatial_iv_features(plm_embedding_weight)

        # === SDIV-G: 语义先验嵌入 (仅蒸馏侧 TeaRec 教师在 use_graph_refiner=True 时使用;
        #     StuRec 学生自身不读取, 主线 SDIV 不受任何影响; 与 TeaRecDataset 同口径) ===
        self.semantic_prior_emb = self._build_semantic_prior_emb(plm_embedding_weight)

    def load_plm_embedding(self):
        feat_path = osp.join(self.config['data_path'], f'{self.dataset_name}.{self.plm_suffix}')
        loaded_feat = np.fromfile(feat_path, dtype=np.float32).reshape(-1, self.plm_size)
        mapped_feat = np.zeros((self.item_num, self.plm_size))
        for i, token in enumerate(self.field2id_token['item_id']):
            if token == '[PAD]': continue
            mapped_feat[i] = loaded_feat[int(token)]
        return mapped_feat

    def load_spatial_iv_features(self, plm_embedding_weight):
        r"""同 TeaRecDataset: 加载空间工具特征, 缺失时回退 PLM-PCA 伪工具."""
        iv_path = osp.join(self.config['data_path'], f'{self.dataset_name}.spatialiv')
        if os.path.exists(iv_path):
            raw = np.fromfile(iv_path, dtype=np.float32)
            d_iv = 9
            n_rows = raw.size // d_iv
            raw = raw.reshape(n_rows, d_iv)
            mapped = np.zeros((self.item_num, d_iv), dtype=np.float32)
            for i, token in enumerate(self.field2id_token['item_id']):
                if token == '[PAD]': continue
                oid = int(token)
                if oid < n_rows:
                    mapped[i] = raw[oid]
            print(f'[SDIV] Loaded spatial IV features from {iv_path}, dim={d_iv}')
            return torch.from_numpy(mapped).float()

        print(f'[SDIV] WARNING: {iv_path} not found. '
              f'Fallback to PLM-PCA pseudo instruments (no spatial identification). '
              f'Run data/step3_generate_spatial_iv.py to build real spatial IVs.')
        emb = torch.from_numpy(plm_embedding_weight[1:]).float()
        emb = emb - emb.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(emb, full_matrices=False)
        n_comp = min(32, vh.shape[0])
        proj = (emb @ vh[:n_comp].transpose(0, 1)).numpy().astype(np.float32)
        d_iv = proj.shape[1]
        mapped = np.zeros((self.item_num, d_iv), dtype=np.float32)
        if self.item_num - 1 <= proj.shape[0]:
            mapped[1:] = proj[:self.item_num - 1]
        return torch.from_numpy(mapped).float()

    def weight2emb(self, weight):
        plm_embedding = nn.Embedding(self.item_num, self.plm_size, padding_idx=0)
        plm_embedding.weight.requires_grad = False
        plm_embedding.weight.data.copy_(torch.from_numpy(weight))
        return plm_embedding

    def _build_semantic_prior_emb(self, plm_embedding_weight):
        r"""语义先验嵌入: 与 TeaRecDataset 完全同口径 (归一化 PLM + 确定性 PCA 降维)."""
        plm_tensor = torch.from_numpy(plm_embedding_weight).float()
        plm_tensor_norm = F.normalize(plm_tensor, dim=-1)
        pca_dim = self.config['prior_pca_dim'] if 'prior_pca_dim' in self.config else 256
        if pca_dim and plm_tensor_norm.shape[1] > pca_dim:
            centered = plm_tensor_norm - plm_tensor_norm.mean(dim=0, keepdim=True)
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
            proj = centered @ vh[:pca_dim].transpose(0, 1)
            plm_tensor_norm = F.normalize(proj, dim=-1)
        return plm_tensor_norm

    def load_index(self):
        import faiss  # 惰性导入: 仅学生端 PQ 流程需要
        from utils import parse_faiss_index
        if self.config['index_pretrain_dataset'] is not None:
            index_dataset = self.config['index_pretrain_dataset']
        else:
            index_dataset = self.dataset_name
        index_path = os.path.join(self.config['index_path'], index_dataset, f'{index_dataset}.{self.index_suffix}')
        uni_index = faiss.read_index(index_path)
        old_pq_codes, _, _, _ = parse_faiss_index(uni_index)
        old_code_num = old_pq_codes.shape[0]

        feat_path = os.path.join(self.config['data_path'], f'{self.dataset_name}.{self.plm_suffix}')
        loaded_feat = np.fromfile(feat_path, dtype=np.float32).reshape(-1, self.plm_size)

        uni_index.add(loaded_feat)
        all_pq_codes, centroid_embeds, coarse_embeds, opq_transform = parse_faiss_index(uni_index)
        pq_codes = all_pq_codes[old_code_num:]

        pq_codes = pq_codes.astype(np.int32) + 1
        base_id = 0
        for i in range(self.code_dim):
            pq_codes[:, i] += base_id
            base_id += self.code_cap + 1

        mapped_codes = np.zeros((self.item_num, self.code_dim), dtype=np.int32)
        for i, token in enumerate(self.field2id_token['item_id']):
            if token == '[PAD]': continue
            mapped_codes[i] = pq_codes[int(token)]

        self.plm_embedding = torch.FloatTensor(loaded_feat)
        return torch.LongTensor(mapped_codes)
