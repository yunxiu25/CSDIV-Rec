r"""学生模型训练入口（StuRec: PQ 量化 + 教师 KD 蒸馏）。

前置条件:
    1) PQ 索引已生成: python pq.py --dataset <name>
    2) 教师 checkpoint 已训练: python teacher_main.py --arch sdiv -d <name>

典型用法:

    # 主线蒸馏（NYC, 教师路径直接用代码内 TEACHER_CKPT 常量, 无需 -p）
    python student_main.py -d NYC

    # 临时换教师路径时仍可用 -p 覆盖
    python student_main.py -d NYC -p saved/TeaRec-<时间戳>.pth

    # 任意 config 覆盖（key=value 透传, 与 teacher_main 一致）
    python student_main.py -d NYC -p saved/TeaRec-<时间戳>.pth n_exps=4 kd_weight=0.5
"""
import argparse
import ast
import os
from logging import getLogger

import torch
from recbole.config import Config
from recbole.data import data_preparation
from recbole.utils import init_seed, init_logger, set_color

from teacher import TeaRec
from student import StuRec
from data.dataset import StuRecDataset
from trainer import StuRecTrainer

# ====== 在这里直接指定教师模型路径 (命令行 -p 可覆盖) ======
TEACHER_CKPT = r'saved/TeaRec-Oct-04-2026_01-11-58.pth'  # NYC 主线教师 (hit@10=0.5898)


def run_student(model_name, dataset, pretrained_file, seed=None, gpu_id=0, no_progress=False, gpu_interval=0, extra=None):
    r"""学生蒸馏训练主流程.

    Args:
        model_name: 'StuRec' (PQ 量化学生)
        pretrained_file: 教师 TeaRec checkpoint 路径 (必需)
        no_progress: True 时关闭 tqdm 进度条 (重定向日志时用)
        gpu_interval: GPU 监控采样间隔秒数 (0 = 关闭监控)
        extra: 额外的 recbole config 覆盖 dict
    """
    if not pretrained_file or not os.path.exists(pretrained_file):
        raise SystemExit(f'教师 checkpoint 不存在: "{pretrained_file}" — '
                         f'请检查 student_main.py 顶部的 TEACHER_CKPT 或命令行 -p')
    if model_name != 'StuRec':
        raise SystemExit(f'未知学生模型: {model_name} (当前仅支持 StuRec)')

    props = [f'props/{model_name}.yaml', 'props/finetune.yaml']
    overrides = {'gpu_id': gpu_id, 'show_progress': not no_progress}
    if seed is not None:
        overrides['seed'] = seed
    if extra:
        overrides.update(extra)

    config = Config(model=StuRec, dataset=dataset, config_file_list=props, config_dict=overrides)
    init_seed(config['seed'], config['reproducibility'])
    init_logger(config)
    logger = getLogger()
    logger.info(f'==== STUDENT RUN model={model_name} dataset={dataset} '
                f'teacher={pretrained_file} seed={config["seed"]} ====')
    logger.info(config)

    # 数据集构建 / 切分
    ds = StuRecDataset(config)
    logger.info(str(ds))
    train_data, valid_data, test_data = data_preparation(config, ds)

    # 学生模型初始化
    model = StuRec(config, train_data.dataset).to(config['device'])
    model.pq_codes = model.pq_codes.to(config['device'])

    # 加载教师模型 (与教师同配置构建, 权重从 checkpoint 恢复)
    state = torch.load(pretrained_file, map_location='cpu', weights_only=False)
    teacher = TeaRec(config, train_data.dataset).to(config['device'])
    missing, unexpected = teacher.load_state_dict(state['state_dict'], strict=False)
    logger = getLogger()
    logger.info(f'teacher loaded from {pretrained_file} (missing={len(missing)}, unexpected={len(unexpected)})')
    if missing:
        logger.warning(f'teacher missing keys (前 5 个): {list(missing)[:5]}')

    # GPU 使用监控: 每 gpu_interval 秒采样利用率/显存写入日志 (CPU 模式自动禁用)
    gpu_mon = None
    if torch.cuda.is_available() and str(config['device']) != 'cpu' and gpu_interval > 0:
        from utils import GPUMonitor
        gpu_mon = GPUMonitor(interval=gpu_interval, gpu_id=config['gpu_id'], logger=logger)
        logger.info(f'GPU monitor: 采样间隔 {gpu_interval}s (设备 {torch.cuda.get_device_name(0)})')
        gpu_mon.start()

    # KD 蒸馏训练
    trainer = StuRecTrainer(config, model, teacher=teacher)
    try:
        best_valid_score, best_valid_result = trainer.fit(
            train_data, valid_data, saved=True, show_progress=config['show_progress']
        )
    finally:
        if gpu_mon:
            gpu_mon.stop()
    if torch.cuda.is_available():
        logger.info(f'peak CUDA memory (本进程): '
                    f'{torch.cuda.max_memory_allocated() / 1024 / 1024:.0f}MB')
    test_result = trainer.evaluate(test_data, load_best_model=True, show_progress=config['show_progress'])

    print('==== [STUDENT] TEST RESULT ====')
    logger.info(set_color('best valid ', 'yellow') + f': {best_valid_result}')
    logger.info(set_color('test result', 'yellow') + f': {test_result}')
    print(f'{test_result}')
    return test_result


def parse_overrides(unparsed):
    r"""解析 key=value 形式的任意 config 覆盖 (ast.literal_eval 自动转类型)."""
    overrides = {}
    for token in unparsed:
        if '=' not in token:
            continue
        key, value = token.split('=', 1)
        try:
            overrides[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[key] = value
    return overrides


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='StuRec 学生蒸馏训练 (PQ 量化 + 教师 KD), 全部参数见 -h',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-m', '--model', type=str, default='StuRec', help='学生模型名')
    parser.add_argument('-d', '--dataset', type=str, default='NYC',
                        help='数据集: NYC / TKY / Gowalla-CA')
    parser.add_argument('-p', '--pretrained', type=str, default=None,
                        help='教师 TeaRec checkpoint 路径 (默认用代码内 TEACHER_CKPT)')
    parser.add_argument('--seed', type=int, default=3407, help='随机种子 (默认用 yaml 配置)')
    parser.add_argument('--gpu', type=int, default=0, help='GPU id')
    parser.add_argument('--no_progress', action='store_true',
                        help='关闭 tqdm 进度条 (默认开启; 重定向日志到文件时建议加此参数)')
    parser.add_argument('--gpu_interval', type=int, default=0,
                        help='GPU 利用率/显存监控采样间隔秒数 (0 = 关闭监控, 默认关闭)')
    args, unparsed = parser.parse_known_args()

    # 教师路径: 命令行 -p 优先, 否则用代码内 TEACHER_CKPT
    teacher_ckpt = args.pretrained if args.pretrained else TEACHER_CKPT

    extra = parse_overrides(unparsed)
    if extra:
        print(f'extra config overrides: {extra}')


    run_student(args.model, args.dataset, teacher_ckpt,
                seed=args.seed, gpu_id=args.gpu, no_progress=args.no_progress,
                gpu_interval=args.gpu_interval, extra=extra)
