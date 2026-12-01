r"""教师模型训练入口（TeaRec: SASRec 主干 + SDIV 空间深度工具变量）。

统一入口，包含全部可调参数。典型用法:

    # 1) 主线训练（纯 SDIV, 服务器同预算: seq50/batch2048/epochs300/patience10）
    python teacher_main.py --arch sdiv -d NYC

    # 2) SDIV-G 图精炼变体（GCGR 优点融合, 消融开关 use_graph_refiner=True）
    python teacher_main.py --arch sdivg -d NYC

    # 3) 多种子 / 参数调整
    python teacher_main.py --arch sdiv -d NYC --seed 111 --epochs 100 --batch 512 --seq_len 30

    # 4) 跨数据集迁移微调（加载已有 checkpoint, 冻结编码器）
    python teacher_main.py --arch sdiv -d Gowalla-CA -p saved/TeaRec-<时间戳>.pth

    # 5) 任意 config 覆盖（key=value 透传, 与 student_main 一致）
    python teacher_main.py --arch sdiv -d NYC geo_score_weight=0.0 lambda_iv=0.2

产出的 checkpoint 保存在 saved/TeaRec-<时间戳>.pth, 供 student_main.py 蒸馏使用。
注: --arch gcgr（旧 PLM 语义图基线）的 teacher_gcgr.py 已删除, 需先恢复该文件。
"""
import argparse
import ast
import time
from logging import getLogger

import torch
from recbole.config import Config
from recbole.data import data_preparation
from recbole.utils import init_seed, init_logger, set_color

from trainer import TeaRecTrainer


def load_model_class(arch):
    if arch == 'gcgr':
        try:
            import teacher_gcgr as M
        except ImportError:
            raise SystemExit('teacher_gcgr.py 已删除: 旧 GCGR 基线需先恢复该文件再运行')
    else:
        import teacher as M
    return M.TeaRec


def run_teacher(arch, dataset, pretrained_file='', fix_enc=True,
                epochs=300, batch_size=2048, seq_len=50, seed=2020, patience=10,
                no_progress=False, gpu_interval=0, extra=None):
    r"""教师训练主流程.

    Args:
        arch: 'sdiv' (纯 SDIV 主线) / 'sdivg' (SDIV-G 图精炼变体) / 'gcgr' (旧基线)
        pretrained_file: 非空时为迁移微调模式 (加载 checkpoint, 可冻结编码器)
        no_progress: True 时关闭 tqdm 进度条 (重定向日志时用)
        gpu_interval: GPU 监控采样间隔秒数 (0 = 关闭监控)
        extra: 额外的 recbole config 覆盖 dict
    """
    model_class = load_model_class(arch)

    props = ['props/TeaRec.yaml', 'props/finetune.yaml']
    overrides = {
        # sdivg 与 sdiv 共用 sdiv 数据管线, 仅图精炼开关不同
        'causal_mode': 'sdiv' if arch == 'sdivg' else arch,
        'use_graph_refiner': arch == 'sdivg',
        'show_progress': not no_progress,
        'epochs': epochs,
        'train_batch_size': batch_size,
        'eval_batch_size': 256,
        'max_item_list_length': seq_len,
        'stopping_step': patience,
        'eval_step': 1,
        'seed': seed,
        'gpu_id': 0,
    }
    if extra:
        overrides.update(extra)

    config = Config(model=model_class, dataset=dataset, config_file_list=props, config_dict=overrides)
    init_seed(config['seed'], config['reproducibility'])
    init_logger(config)
    logger = getLogger()
    logger.info(f'==== TEACHER RUN arch={arch} dataset={dataset} epochs={epochs} '
                f'batch={batch_size} seq_len={seq_len} seed={seed} patience={patience} ====')
    logger.info(config)

    # dataset 构建 / 切分
    from data.dataset import TeaRecDataset
    ds = TeaRecDataset(config)
    logger.info(str(ds))
    train_data, valid_data, test_data = data_preparation(config, ds)

    # 模型初始化
    model = model_class(config, train_data.dataset).to(config['device'])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'trainable params: {n_params}')

    # 迁移微调模式: 加载预训练 checkpoint
    if pretrained_file:
        checkpoint = torch.load(pretrained_file, map_location='cpu', weights_only=False)
        logger.info(f'Loading from {pretrained_file}')
        if 'config' in checkpoint:
            logger.info(f'Transfer [{checkpoint["config"]["dataset"]}] -> [{dataset}]')
        model.load_state_dict(checkpoint['state_dict'], strict=False)
        if fix_enc:
            logger.info('Fix encoder parameters.')
            for p in model.position_embedding.parameters():
                p.requires_grad = False
            for p in model.trm_encoder.parameters():
                p.requires_grad = False

    # GPU 使用监控: 每 gpu_interval 秒采样利用率/显存写入日志 (CPU 模式自动禁用)
    gpu_mon = None
    if torch.cuda.is_available() and str(config['device']) != 'cpu' and gpu_interval > 0:
        from utils import GPUMonitor
        gpu_mon = GPUMonitor(interval=gpu_interval, gpu_id=config['gpu_id'], logger=logger)
        logger.info(f'GPU monitor: 采样间隔 {gpu_interval}s (设备 {torch.cuda.get_device_name(0)})')
        gpu_mon.start()

    # 训练 (与 student_main 同款显示: 每 epoch 进度条 + 对齐的 valid result 输出)
    trainer = TeaRecTrainer(config, model)
    t0 = time.time()
    try:
        best_valid_score, best_valid_result = trainer.fit(
            train_data, valid_data, saved=True, show_progress=config['show_progress']
        )
    finally:
        if gpu_mon:
            gpu_mon.stop()
    train_time = time.time() - t0
    if torch.cuda.is_available():
        logger.info(f'peak CUDA memory (本进程): '
                    f'{torch.cuda.max_memory_allocated() / 1024 / 1024:.0f}MB')

    # 测试
    test_result = trainer.evaluate(test_data, load_best_model=True, show_progress=config['show_progress'])

    print('==== [TEACHER] TEST RESULT ====')
    print(f'train time: {train_time:.1f}s')
    logger.info(f'[TEACHER {arch}] train time (s): {train_time:.1f}')
    logger.info(set_color('best valid ', 'yellow') + f': {best_valid_result}')
    logger.info(set_color('test result', 'yellow') + f': {test_result}')
    print(f'{test_result}')

    ckpt_path = getattr(trainer, 'best_model_file', None) or \
        f'saved/{config["model"]}-{dataset}.pth'
    print(f'best checkpoint: {ckpt_path}')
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
        description='TeaRec 教师训练 (SDIV / SDIV-G), 全部参数见 -h',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--arch', type=str, default='sdivg', choices=['sdiv', 'sdivg', 'gcgr'],
                        help='因果架构: sdiv=纯 SDIV 主线, sdivg=图精炼变体, gcgr=旧基线(需恢复文件)')
    parser.add_argument('-d', '--dataset', type=str, default='NYC',
                        help='数据集: NYC / TKY / Gowalla-CA')
    parser.add_argument('--epochs', type=int, default=300, help='最大训练轮数')
    parser.add_argument('--batch', type=int, default=2048, help='训练 batch size')
    parser.add_argument('--seq_len', type=int, default=50, help='max_item_list_length')
    parser.add_argument('--seed', type=int, default=3407, help='随机种子,3407')
    parser.add_argument('--patience', type=int, default=10, help='早停耐心 (stopping_step)')
    parser.add_argument('--no_progress', action='store_true',
                        help='关闭 tqdm 进度条 (默认开启; 重定向日志到文件时建议加此参数)')
    parser.add_argument('--gpu_interval', type=int, default=0,
                        help='GPU 利用率/显存监控采样间隔秒数 (0 = 关闭监控)')
    parser.add_argument('-p', '--pretrained', type=str, default='',
                        help='预训练 checkpoint 路径 (非空 = 迁移微调模式)')
    parser.add_argument('--no_fix_enc', action='store_true',
                        help='微调时不冻结 Transformer 编码器 (默认冻结)')
    args, unparsed = parser.parse_known_args()

    extra = parse_overrides(unparsed)
    if extra:
        print(f'extra config overrides: {extra}')

    run_teacher(arch=args.arch, dataset=args.dataset,
                pretrained_file=args.pretrained, fix_enc=not args.no_fix_enc,
                epochs=args.epochs, batch_size=args.batch, seq_len=args.seq_len,
                seed=args.seed, patience=args.patience, no_progress=args.no_progress,
                gpu_interval=args.gpu_interval, extra=extra)
