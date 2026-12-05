# DAMSM-Inspired Image–Text Semantic Alignment (CUB-200-2011)

**Independent implementation (2026-11-12)** inspired by:

- AttnGAN (Xu et al., 2018)
- Deep Attentional Multimodal Similarity Model (DAMSM)
- Contrastive learning for text-to-image synthesis (Tao et al., 2021)

This repository is **not** a reproduction of AttnGAN, **not** connected to the original authors’ codebases, and **does not** report metrics identical to the paper’s R-precision. See `ARCHITECTURE.md` for simplifications.

**Related publication (co-authored):** *Advancements in Text-to-Image Generation: An Augmented GAN Approach* — full augmented AttnGAN pipeline (generation, R-precision, FID). **This repo is a separate matching/retrieval study**; see [PROJECT_REPORT.md](PROJECT_REPORT.md).

## What ships in this GitHub repo

| Included | Not included (by design) |
|----------|---------------------------|
| Source, configs, scripts, tests | CUB images, captions, GloVe (~GB) |
| `outputs/*/retrieval_metrics.json` (A–D results) | Model checkpoints (train locally) |
| `PROJECT_REPORT.md`, `ARCHITECTURE.md` | Virtualenv, caches, training logs |

Dataset instructions: **[data/DATA_SETUP.md](data/DATA_SETUP.md)**

## Research motivation

Bird fine-grained recognition with free-form captions requires aligning visual regions with words. DAMSM uses word-level attention over image regions plus global sentence matching. We study whether adding attention and contrastive losses improves **retrieval** on CUB.

## Quick start (smoke test, no dataset)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/
python scripts/train.py --config configs/base.yaml configs/experiment_a.yaml --synthetic --epochs 1
```

## Full reproduction (CUB + captions + GloVe)

### 1. Dataset

Follow **[data/DATA_SETUP.md](data/DATA_SETUP.md)** (CUB under `archive/`, build `data/captions/cub_icml.pkl`, GloVe under `data/glove/`).

### 2. Optional feature cache

```bash
python scripts/cache_features.py --config configs/base.yaml
```

### 3. Train experiments A–D

```bash
python scripts/run_experiments.py --epochs 30
# or individually:
python scripts/train.py --config configs/base.yaml configs/experiment_c.yaml
```

### 4. Evaluate retrieval

```bash
python scripts/evaluate.py \
  --config configs/base.yaml configs/experiment_c.yaml \
  --checkpoint checkpoints/experiment_c_word_attention/last.pt
```

### 5. Plots

```bash
python scripts/plot_results.py --outputs outputs
```

## Repository layout

```
src/
  datasets/      # CUB loader, split filtering
  encoders/      # Inception-v3 + BiLSTM
  attention/     # word–region attention
  models/        # DAMSMMatcher + experiment modes
  losses/        # global/local/contrastive objectives
  training/      # trainer, checkpoints
  evaluation/    # Recall@K, MRR, similarity stats
  visualization/ # attention heatmaps
  utils/         # config, device, vocab, transforms
configs/         # base + experiment_a … d
scripts/         # train, eval, cache, run_all
tests/
outputs/         # logs, metrics (gitignored)
checkpoints/     # weights (gitignored)
```

## Evaluation methodology

- **Image→text** and **text→image** on the official **test** split.
- All **10 captions** per test image in the gallery.
- Metrics: Recall@1/5/10, MRR, mean rank; positive vs negative cosine diagnostics.
- These are **standard retrieval** metrics, **not** AttnGAN R-precision.

## Experiment configurations

| Script config | Mode | Description |
|---------------|------|-------------|
| `experiment_a.yaml` | A | Global image + sentence |
| `experiment_b.yaml` | B | Spatial mean-pool + sentence |
| `experiment_c.yaml` | C | Word-level attention + local loss |
| `experiment_d.yaml` | D | C + NT-Xent global contrastive |

Shared hyperparameters: `configs/base.yaml` (batch size 8, lr 2e-4, embed_dim 256, frozen Inception).

## Hardware

- PyTorch **MPS** (Apple Silicon), **CUDA**, or **CPU** via `device: auto` in config.
- Start with frozen backbone and cached features if memory is tight.

## Full project report

See **[PROJECT_REPORT.md](PROJECT_REPORT.md)** for narrative, full result tables, challenges faced, and relation to the in-repo Augmented GAN paper.

## Limitations

- No GAN / image generation branch.
- Inception not fine-tuned on CUB unless you change `freeze_backbone`.
- Local DAMSM loss is a simplified batch contrastive variant.
- Results are valid only after you run experiments locally; this README does not quote fabricated numbers.

## Citations

```bibtex
@inproceedings{xu2018attngan,
  title={AttnGAN: Fine-Grained Text to Image Generation with Attentional Generative Adversarial Networks},
  author={Tao Xu and Pengchuan Zhang and Qiuyuan Huang and Han Zhang and Zhe Gan and Xiaolei Huang and Xiaodong He},
  booktitle={CVPR},
  year={2018}
}
@inproceedings{tao2021contrastive,
  title={Improving Text-to-Image Synthesis Using Contrastive Learning},
  author={Tao Xu and Han Zhang and Zhe Gan and Xiaolei Huang and Xiaodong He},
  booktitle={AAAI},
  year={2021}
}
@techreport{wah2011cub,
  title={The Caltech-UCSD Birds-200-2011 Dataset},
  author={Catherine Wah and Steve Branson and Peter Welinder and Pietro Perona and Serge Belongie},
  year={2011}
}
```

## Integrity statement

This is a standalone research exercise. Implementation and experiment dates are recorded in configs (`implementation_date`) and run artifacts. Do not attribute this code to the AttnGAN / DAMSM authors.
