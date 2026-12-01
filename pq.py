r"""PQ 乘积量化索引生成入口（学生端 StuRec 的检索索引）。

流水线位置: teacher_main.py 训练教师 → pq.py 生成索引 → student_main.py 蒸馏学生。
对 {dataset}.feat1CLS 的 PLM 嵌入构建 OPQ+PQ 索引（PH 用 IVF256_HNSW32, 其余用 IVF1）,
strict 模式仅对训练集出现过的 POI 建索引。

典型用法:
    python pq.py --dataset NYC
    python pq.py --dataset Gowalla-CA --subvector_num 128 --n_bits 4
"""
import os
import argparse
import numpy as np
import faiss


def parse_args():
    # Basic
    parser = argparse.ArgumentParser(
        description='PQ 索引生成 (OPQ+PQ), 产出 {dataset}.<factory>.index',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dataset', type=str, default='NYC', help='TKY / NYC / Gowalla-CA')
    parser.add_argument('--input_path', type=str, default='./data/')
    parser.add_argument('--output_path', type=str, default='./data/')
    parser.add_argument('--gpu_id', type=int, default=0, help='ID of running GPU')
    parser.add_argument('--suffix', type=str, default='feat1CLS')
    parser.add_argument('--plm_size', type=int, default=1664)

    # PQ参数
    parser.add_argument("--subvector_num", type=int, default=128, help='32/64/128')
    parser.add_argument("--n_bits", type=int, default=8, help='每子码比特数, 质心数=2^n_bits (默认8=256质心; 3=复现EffiPOI论文138.7x配置)')
    parser.add_argument("--use_gpu", type=int, default=None)
    parser.add_argument("--strict", type=int, default=1, help='1=仅训练集 POI 建索引, 0=全部')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    print(args)

    feat_path = os.path.join(args.input_path, args.dataset, f'{args.dataset}.{args.suffix}')
    loaded_feat = np.fromfile(feat_path, dtype=np.float32).reshape(-1, args.plm_size)
    print(f'Load {loaded_feat.shape} from {feat_path}.')

    if args.strict:
        item_set = set()
        inter_path = os.path.join(args.input_path, args.dataset, f'{args.dataset}.train.inter')
        with open(inter_path, 'r', encoding='utf-8') as file:
            file.readline()
            for line in file:
                user_id, item_seq, item_id = line.strip().split('\t')
                item_seq = item_seq.split(' ')
                for idx in item_seq + [item_id]:
                    item_set.add(int(idx))
        filter_id = np.array(sorted(list(item_set)))
        filtered_feat = loaded_feat[filter_id]
    else:
        filtered_feat = loaded_feat
    print(f'strict: {args.strict}', filtered_feat.shape, loaded_feat.shape)

    factory_string = f"OPQ{args.subvector_num},IVF1,PQ{args.subvector_num}x{args.n_bits}"

    print(f"Building Advanced Index Structure: {factory_string}")

    # 文件路径随工厂字符串动态自适应对齐
    save_index_path = os.path.join(
        args.output_path,
        args.dataset,
        f"{args.dataset}.{factory_string}{'.strict' if args.strict else ''}.index")

    if args.use_gpu:
        res = faiss.StandardGpuResources()
        res.setTempMemory(1024 * 1024 * 512)
        co = faiss.GpuClonerOptions()
        co.useFloat16 = args.subvector_num >= 56
    faiss.omp_set_num_threads(32)

    index = faiss.index_factory(args.plm_size, factory_string, faiss.METRIC_INNER_PRODUCT)
    index.verbose = True

    if args.use_gpu:
        index = faiss.index_cpu_to_gpu(res, args.gpu_id, index, co)

    index.train(filtered_feat)
    index.add(filtered_feat)

    if args.use_gpu:
        index = faiss.index_gpu_to_cpu(index)

    faiss.write_index(index, save_index_path)
    print(f"Successfully saved adaptive index to {save_index_path}")