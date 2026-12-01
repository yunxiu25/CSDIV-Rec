import importlib
from recbole.data.utils import create_dataset as create_recbole_dataset
import sys
import copy
import random
import shutil
import subprocess
import numpy as np
from collections import defaultdict
from operator import itemgetter


def parse_faiss_index(pq_index):
    """
    【TKDE 终极重构】：多级倒排量化索引全自动、跨平台安全解耦器
    自适应遍历所有倒排桶，根据真实的商品 ID 完美归位拼接离散编码，同时兼容 IVF1 与 IVF256_HNSW32！
    """
    import faiss  # 惰性导入: 仅学生端 PQ 流程需要, 教师端测试无需安装

    # 1. 提取第一级 OPQ 空间正交旋转矩阵
    vt = faiss.downcast_VectorTransform(pq_index.chain.at(0))
    assert isinstance(vt, faiss.LinearTransform)
    opq_transform = faiss.vector_to_array(vt.A).reshape(vt.d_out, vt.d_in)

    # 2. 下投解耦出底层的 IVF 倒排链
    ivf_index = faiss.downcast_index(pq_index.index)
    invlists = faiss.extract_index_ivf(ivf_index).invlists
    nlist = ivf_index.nlist
    code_size = ivf_index.code_size
    total_items = ivf_index.ntotal

    # 为全量量化编码分配全局标准内存矩阵
    pq_codes = np.zeros((total_items, code_size), dtype=np.uint8)

    # === 【核心数理修复】：循环遍历所有桶，凭借真实 C++ ID 归位，斩断多桶残差混淆与乱序 ===
    for i in range(nlist):
        list_size = invlists.list_size(i)
        if list_size == 0:
            continue

        # 提取当前分桶内所有商品的全局原始真实 ID
        ids_ptr = invlists.get_ids(i)
        ids = faiss.rev_swig_ptr(ids_ptr, list_size)

        # 提取当前分桶内对应的乘积量化 PQ 编码块
        codes_ptr = invlists.get_codes(i)
        codes = faiss.rev_swig_ptr(codes_ptr, list_size * code_size).reshape(list_size, code_size)

        # 精准按 ID 写入矩阵对应的索引行，完美向下兼容 IVF1 与 IVF256
        valid_mask = (ids >= 0) & (ids < total_items)
        if valid_mask.any():
            pq_codes[ids[valid_mask]] = codes[valid_mask]

    # 3. 提取精细残差空间内的乘积量化质心
    centroid_embeds = faiss.vector_to_array(ivf_index.pq.centroids)
    centroid_embeds = centroid_embeds.reshape(ivf_index.pq.M, ivf_index.pq.ksub, ivf_index.pq.dsub)

    # 4. 安全打捞粗聚类导航嵌入
    coarse_quantizer = faiss.downcast_index(ivf_index.quantizer)
    if hasattr(coarse_quantizer, 'get_xb'):
        try:
            coarse_embeds = faiss.rev_swig_ptr(coarse_quantizer.get_xb(), coarse_quantizer.ntotal * coarse_quantizer.d)
            coarse_embeds = coarse_embeds.reshape(-1)
        except:
            coarse_embeds = np.zeros(1)
    else:
        coarse_embeds = np.zeros(1)

    return pq_codes, centroid_embeds, coarse_embeds, opq_transform


def create_dataset(config):
    dataset_module = importlib.import_module('data.dataset')
    if hasattr(dataset_module, config['model'] + 'Dataset'):
        return getattr(dataset_module, config['model'] + 'Dataset')(config)
    else:
        return create_recbole_dataset(config)


import os
import torch


def check_path(path):
    if not os.path.exists(path):
        os.makedirs(path)


def set_device(gpu_id):
    if gpu_id == -1:
        return torch.device('cpu')
    else:
        return torch.device(
            'cuda:' + str(gpu_id) if torch.cuda.is_available() else 'cpu')


def load_plm(model_name):
    from transformers import AutoModel, AutoTokenizer  # 惰性导入: 仅 PLM 重编码流程需要
    local_model_path = '/data/PengChengMei/all-mpnet-base-v2'
    tokenizer = AutoTokenizer.from_pretrained(local_model_path)
    model = AutoModel.from_pretrained(local_model_path)
    return tokenizer, model


amazon_dataset2fullname = {
    'NYC': 'NYC',
    'TKY': 'TKY',
    'GB': 'GB'
}

class GPUMonitor:
    r"""轻量 GPU 使用监控: 后台线程定期通过 nvidia-smi 采样利用率与显存, 写入日志.

    用法:
        mon = GPUMonitor(interval=30, gpu_id=0)   # 每 30 秒采样一次
        mon.start()
        ... 训练 ...
        mon.stop()

    无 nvidia-smi / CPU 模式时自动禁用, 不影响训练.
    """

    def __init__(self, interval=30, gpu_id=0, logger=None):
        import logging
        self.interval = max(5, int(interval))
        self.gpu_id = int(gpu_id)
        self.logger = logger or logging.getLogger()
        self._stop = None
        self._thread = None
        self.peak_mem_mb = 0
        self.enabled = shutil.which('nvidia-smi') is not None
        if not self.enabled:
            self.logger.info('[GPU monitor] nvidia-smi 不可用, 监控禁用')

    def _sample(self):
        try:
            out = subprocess.run(
                ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
                 '--format=csv,noheader,nounits', '-i', str(self.gpu_id)],
                capture_output=True, text=True, timeout=10)
            util, used, total = [int(x.strip()) for x in out.stdout.strip().split('\n')[0].split(',')]
            self.peak_mem_mb = max(self.peak_mem_mb, used)
            self.logger.info(f'[GPU] util={util}%  mem={used}/{total}MB ({used * 100 // max(total, 1)}%)')
        except Exception:
            pass  # 采样失败静默跳过 (如驱动繁忙), 不干扰训练

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self):
        if not self.enabled or self._thread is not None:
            return
        import threading
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name='gpu-monitor')
        self._thread.start()
        self._sample()  # 启动时立即采样一次

    def stop(self):
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=5)
        self._thread = None
        self.logger.info(f'[GPU] 监控结束, 采样期峰值显存 {self.peak_mem_mb}MB')
