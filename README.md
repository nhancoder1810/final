# BraTS20 3D Segmentation: Baseline vs Contrastive Pretrain

pip install gdown
gdown 17zSUKeFJzTWh64OQz74ufzavdA0vl-Ps -O data.zip

apt-get install p7zip-full
7z x data.zip -o data -mmt=on

Complete pipeline for paper-style comparison on BraTS20:

- Baseline 3D segmentation (train from scratch)
- Contrastive pretraining (SimCLR-style, 3D)
- Fine-tuning with pretrained encoder
- Checkpointing (`best` + `last`)
- Reproducibility (`seed`)
- Qualitative exports (input/GT/pred comparison images)
- Quantitative report (Dice/HD95 CSV + JSON summary)

Data split policy (paper-style):

- Fixed `train/val/test` split with seed
- Split is persisted to JSON (`outputs\splits\...`)
- Baseline/fine-tune select model on `val`
- Final comparison reports only on independent `test`

## 1) Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2) Prepare BraTS20 data

Expected structure (example):

```text
BraTS20/
  MICCAI_BraTS2020_TrainingData/
    BraTS20_Training_001/
      BraTS20_Training_001_flair.nii.gz
      BraTS20_Training_001_t1.nii.gz
      BraTS20_Training_001_t1ce.nii.gz
      BraTS20_Training_001_t2.nii.gz
      BraTS20_Training_001_seg.nii.gz
    ...
```

## 3) Configure experiments

Edit paths in:

- `configs\baseline.yaml`
- `configs\pretrain_simclr.yaml`
- `configs\finetune_from_pretrain.yaml`

Important fields in `data`:

- `val_ratio` and `test_ratio` (e.g., `0.1` and `0.2`)
- `split_file` (shared across all runs for exact reproducibility)

## 4) Run

Pretrain encoder:

```bash
python scripts\run_pretrain.py --config configs\pretrain_simclr.yaml
```

Train baseline:

```bash
python scripts\run_train.py --config configs\baseline.yaml
```

Fine-tune from pretrained:

```bash
python scripts\run_finetune.py --config configs\finetune_from_pretrain.yaml
```

Evaluate and compare:

```bash
python scripts\run_compare.py --config configs\compare.yaml
```

## 5) Outputs

- Checkpoints: `outputs\<exp_name>\checkpoints\`
- Logs/metrics: `outputs\<exp_name>\logs\`
- Comparison figures: `outputs\comparison\figures\`
- Summary tables: `outputs\comparison\metrics_summary.csv`, `outputs\comparison\summary.json`
- Fixed split file: `outputs\splits\brats20_split_seed42.json`

## Notes for stronger pretrained performance

- Use sufficient SSL epochs (e.g., 100-300) if compute allows.
- Fine-tune with lower LR than baseline and optional encoder LR multiplier.
- Match training budget by reporting performance vs epochs (or wall-time) to show faster convergence.
