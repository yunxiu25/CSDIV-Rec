r"""sdivg 学生蒸馏就绪检查 (run_sdivg_night.sh 的前置关卡), 双向验证:

  [A] sdivg 路径: 显式 use_graph_refiner=True 时, student_main 构建的 KD 教师
      必须能挂载 CausalGraphRefiner (数据集 semantic_prior_emb 就绪);
  [B] 主线路径: 不加覆盖时 (finetune.yaml 默认), 教师必须保持 use_graph_refiner
      =False / graph_refiner=None —— 证明补丁对主线 SDIV 学生零影响.

背景: student_main.py 用 StuRecDataset 构建蒸馏侧教师, CausalGraphRefiner
依赖 dataset.semantic_prior_emb (原仅 TeaRecDataset 构建, 2026-10-12 已补齐)。
"""
import sys

from recbole.config import Config
from recbole.data import data_preparation
from recbole.utils import init_seed

from teacher import TeaRec
from student import StuRec
from data.dataset import StuRecDataset

DS = 'NYC'
PROPS = ['props/StuRec.yaml', 'props/finetune.yaml']


def build_teacher(overrides):
    cfg = Config(model=StuRec, dataset=DS, config_file_list=PROPS,
                 config_dict={'show_progress': False, **overrides})
    init_seed(cfg['seed'], cfg['reproducibility'])
    ds = StuRecDataset(cfg)
    _, _, test_data = data_preparation(cfg, ds)
    return TeaRec(cfg, test_data.dataset)


ok = True

# [A] sdivg 路径
tea_g = build_teacher({'use_graph_refiner': True})
a_ok = tea_g.use_graph_refiner and tea_g.graph_refiner is not None
print(f"[A] sdivg 路径  use_graph_refiner={tea_g.use_graph_refiner} "
      f"graph_refiner={'built' if tea_g.graph_refiner is not None else 'None'} "
      f"=> {'OK' if a_ok else 'FAIL'}")
ok &= a_ok

# [B] 主线路径 (无覆盖, finetune.yaml 默认)
tea_m = build_teacher({})
b_ok = (not tea_m.use_graph_refiner) and tea_m.graph_refiner is None
print(f"[B] 主线路径    use_graph_refiner={tea_m.use_graph_refiner} "
      f"graph_refiner={'None' if tea_m.graph_refiner is None else 'built'} "
      f"=> {'OK (主线不受影响)' if b_ok else 'FAIL (主线被污染!)'}")
ok &= b_ok

if ok:
    print('[PRECHECK] ALL OK — sdivg 学生就绪, 且主线 SDIV 行为不变')
    sys.exit(0)
print('[PRECHECK] FAIL — 见上方 [A]/[B] 标记')
sys.exit(1)
