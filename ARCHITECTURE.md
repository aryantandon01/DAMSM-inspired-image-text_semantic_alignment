# Architecture & Execution Plan

**Implementation date:** 2026-11-12  
**Status:** Independent research code inspired by DAMSM / AttnGAN — not affiliated with original authors.

## Research question

Can **word-level attention** and **contrastive image–text matching** improve semantic alignment between CUB bird images and natural-language captions, compared to global sentence-level matching alone?

## High-level pipeline

```mermaid
flowchart LR
  subgraph Image
    IN[Inception-v3 frozen] --> SG[Global 2048 pool]
    IN --> SP[Spatial 8x8x2048]
    SG --> PG[Linear to d]
    SP --> PS[1x1 conv to d]
  end
  subgraph Text
    GL[GloVe] --> BI[BiLSTM]
    BI --> WS[Word states]
    BI --> SS[Sentence state]
    WS --> PW[Linear to d]
    SS --> PS2[Linear to d]
  end
  PS --> ATT[Word-Image Attention]
  PW --> ATT
  ATT --> LOC[Local matching]
  PG --> GLOB[Global matching]
  PS2 --> GLOB
```

## Experiment matrix

| Exp | Image representation | Text representation | Local attention | Contrastive global |
|-----|---------------------|---------------------|-----------------|-------------------|
| A | Global pooled | Sentence BiLSTM | No | CE over batch |
| B | Spatial mean-pool | Sentence BiLSTM | No | CE over batch |
| C | Global + spatial attn | Words + sentence | Yes | CE over batch |
| D | Same as C | Same as C | Yes | NT-Xent |

Hyperparameters, splits, batch size (8), epochs, and optimizers are fixed via `configs/base.yaml`; only `experiment.mode` and loss flags change.

## DAMSM simplifications (documented)

1. **Backbone:** torchvision Inception-v3 ImageNet weights — not AttnGAN fine-tuned encoder.
2. **Local loss:** Max-over-words cosine with batch contrastive CE — not full bidirectional DAMSM with DAMSM-smoothed triplet over all region-word pairs.
3. **No R-precision training metric** — retrieval uses standard Recall@K / MRR.
4. **No GAN / generation stack** — matching and retrieval only.
5. **Single caption per step** during training (random 1 of 10); all 10 used in test gallery.

## Execution order (implemented)

1. Dataset loader + official split filter (`src/datasets/cub.py`)
2. Image encoder + optional cache (`src/encoders/image_encoder.py`, `scripts/cache_features.py`)
3. Text encoder (`src/encoders/text_encoder.py`)
4. Attention (`src/attention/word_image_attention.py`)
5. Losses (`src/losses/matching.py`)
6. Retrieval eval (`src/evaluation/retrieval.py`)
7. Tests (`tests/`)
8. Experiments (`scripts/run_experiments.py`) — run after data download
9. Report — generate only after experiments complete (`outputs/`)

## Data layout

```
data/
  CUB_200_2011/          # official download
  captions/cub_icml.pkl  # AttnGAN-style 10 captions / image
  glove/glove.6B.300d.txt
```

## Hardware

- `device: auto` → MPS (Apple Silicon) → CUDA → CPU
- Frozen Inception + small projections: target batch size 8 on 16GB class machines
- `num_workers: 0` default for MPS stability

## Reproducibility artifacts

Per experiment under `outputs/<experiment_name>/`:

- `config.yaml`, `train_losses.jsonl`, `experiment_metadata.json`
- `retrieval_metrics.json` (after `scripts/evaluate.py`)
- Checkpoints under `checkpoints/<experiment_name>/`
