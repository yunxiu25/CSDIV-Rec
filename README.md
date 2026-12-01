# CSDIV-Rec

Official code for *"Causal Spatial Deconfounding via Deep Instrumental Variables for Efficient Next-POI Recommendation"*.

CSDIV-Rec is a teacher–student framework for efficient next-POI recommendation. The teacher injects a **Spatial Deep Instrumental Variables (SDIV)** module — a two-stage residual-inclusion (2SRI) control function that separates *geographic exposure* from *personal preference* inside sequential representations. Exposure is identified by POI-level spatial instruments: multi-bandwidth (500 m / 2 km / 10 km) spatial-lag exposure over training-set popularity, together with local POI density and nearest-neighbour distance statistics. The student replaces the item-embedding table with product-quantized codes (128 bytes per POI) and is trained by mixed cross-entropy + KL distillation, yielding large per-prediction speed-ups at a small accuracy cost.

## Requirements

```
recbole==1.0.1
faiss-gpu==1.7.2
torch>=1.11.0
transformers
numpy, pandas, tqdm
```

## Data preparation

We evaluate on NYC, TKY and Gowalla-CA. The preprocessed interaction files (`.inter`) and POI metadata follow the [EffiPOI splits](https://drive.google.com/drive/folders/1ACPj3y2IKWlHcabvHNJ9RCYzlU7vlKhE?usp=sharing). Place each dataset under `./data/<NAME>/` (i.e., `<NAME>.train/valid/test.inter`, `*_filtered_meta.csv`), then generate the auxiliary artifacts:

1. **Interactions** (only when starting from raw check-in CSVs): edit the config block at the top of `data/step1_csv_to_inter.py` (`CSV_DIR`, `OUTPUT_DIR`, `DATASET_NAME`) and run it. It applies the user 10-core filter and writes the `.inter` files plus `poi2id.json`.
2. **Semantic features**: edit the config block at the top of `data/step2_generate_feat.py` (point `MODEL_PATH` to a local copy of `all-mpnet-base-v2`) and run it. Produces `<NAME>.feat1CLS`.
3. **Spatial instruments** — the 9-dim IV table used by SDIV:

```bash
python data/step3_generate_spatial_iv.py --dataset NYC    # also: TKY, Gowalla-CA
```

## Training

```bash
# 1) Teacher (SDIV; the configuration used for the paper's main results)
python teacher_main.py --arch sdiv -d NYC --no_progress

# 2) PQ index (OPQ + PQ over feat1CLS; 128 sub-vectors x 8 bits = 128 bytes per POI)
python pq.py --dataset NYC

# 3) Student (distillation from the teacher checkpoint)
python student_main.py -d NYC -p saved/<teacher_ckpt>.pth --no_progress
```

Hyper-parameters live in `props/TeaRec.yaml`, `props/StuRec.yaml` and `props/finetune.yaml`, and can be overridden on the command line in RecBole `key=value` form (e.g. `geo_score_weight=0.3`, `seed=3407`). `--arch sdivg` switches the teacher to the causal-graph-refinement variant. Final test metrics (HR@{1,5,10,20}, NDCG@{1,5,10,20}) are printed at the end of each run.

## Evaluation

Distance-stratified evaluation over ground-truth next-check-in travel distances (exposure-driven regimes):

```bash
python eval_geo_strata.py --dataset NYC --ckpt saved/<student_ckpt>.pth --tag csdiv --save nyc.json
```

## Citation

If you find this code useful, please cite our paper.
