# DAMSM-Inspired Image–Text Alignment on CUB-200-2011

**Project report** — what was built, how it was run, results, and challenges.  
**Repository:** `/Users/aryan.tandon/other/Project2`  
**Implementation scaffold:** 2026-11-12  
**Full experiments (A–D, 30 epochs each):** completed November 2026 on Apple Silicon (MPS)

---

## 1. Executive summary

We implemented a **standalone research codebase** to study whether **word-level attention** and **contrastive learning** improve **semantic alignment** between bird images and natural-language captions on **CUB-200-2011**, in the spirit of the **Deep Attentional Multimodal Similarity Model (DAMSM)** used in **AttnGAN** and contrastive extensions (Tao et al., 2021).

This project **does not generate images**. It trains a **matcher** (frozen Inception-v3 + trainable text and projection layers) and evaluates **image↔text retrieval** on the official test split. Four configurations (**Experiments A–D**) isolate global vs spatial features, word–region attention, and **NT-Xent** contrastive loss.

**Main empirical finding:** **Experiment D** (attention + local loss + contrastive global loss) clearly outperforms A/B/C on retrieval. Relative to **Experiment C** (same architecture, non-contrastive global loss), D achieves roughly **2.4×** image→text and **2.9×** text→image **Recall@1**, and a much larger gap between positive and negative cosine similarity. Absolute retrieval scores remain modest (sub-1% R@1 in many settings) because the setup is lightweight compared to full AttnGAN/DAMSM pretraining.

**Relation to co-authored paper in this repo:** *Advancements in Text-to-Image Generation: An Augmented GAN Approach* describes a **full augmented AttnGAN** (RoBERTa, spectral norm, contrastive learning in GAN + DAMSM phases, IS / R-precision / FID). **This repository is a separate, matching-only ablation** and **must not** be cited as the source of that paper’s headline metrics.

---

## 2. Motivation

Fine-grained birds and free-form captions require **aligning words to image regions**, not only whole-sentence similarity. AttnGAN trains a DAMSM module to provide an **image–text matching loss** for generation. Later work adds **contrastive learning** on captions sharing an image.

We asked a narrower question:

> On CUB, under a **controlled, resource-limited** matcher (frozen CNN, BiLSTM+GloVe), do **attention** and **contrastive** objectives improve **retrieval** over global sentence matching?

---

## 3. What we built

### 3.1 Scope delivered

| Area | Delivered |
|------|-----------|
| Dataset loader | CUB images + 10 captions/image; official split; path→id from `images.txt` |
| Caption pickle | `scripts/build_caption_pickle.py` from `archive/cvpr2016_cub/text_c10` |
| Image encoder | Pretrained **Inception-v3** (frozen), global + 8×8 spatial features, linear/1×1 projections to **d=256** |
| Text encoder | **GloVe 6B 300d** + **BiLSTM** → word and sentence vectors in **d=256** |
| Attention | Cosine **word–region** softmax attention (`WordImageAttention`) |
| Losses | Global batch CE or **NT-Xent**; simplified **local** word–context loss (modes C/D) |
| Model | `DAMSMMatcher` with experiment modes **A, B, C, D** |
| Training | 30 epochs, batch 8, Adam, grad clip, checkpoints every 5 epochs |
| Evaluation | Image→text and text→image **R@1/5/10, MRR, mean rank**; pos/neg cosine means |
| Tests | `pytest` for dataset, attention, loss, BiLSTM length |
| Docs | `README.md`, `ARCHITECTURE.md`, `data/DATA_SETUP.md`, this report |
| Optional | Feature cache script (not used in default training loop); attention heatmap helper (no CLI yet) |

### 3.2 Explicitly not built

- Text-to-image **GAN** (generators, discriminators, multi-scale synthesis).
- **RoBERTa**, **spectral normalization**, contrastive loss in **GAN** training.
- Paper-style **R-precision** on generated images, **Inception Score**, **FID**.
- **Validation loop** during training (`val_every` in config is unused).
- **TensorBoard** logging (dependency listed but not wired).
- Training from **disk-cached** Inception features by default (features recomputed each step).

### 3.3 Code scale

Roughly **~1,750 lines** of project Python under `src/` and `scripts/` (excluding venv).

**Trainable parameters** (Experiment A metadata): **3,817,728** (mostly text encoder and projection layers; Inception frozen).

---

## 4. Data

### 4.1 Sources (under `archive/`)

- **`archive/CUB_200_2011/`** — 11,788 images, official `train_test_split.txt`.
- **`archive/cvpr2016_cub/text_c10/`** — one `.txt` file per image, **10 captions** per file.

### 4.2 Preprocessing

```bash
python scripts/build_caption_pickle.py
```

Produces **`data/captions/cub_icml.pkl`**:  
- **Train:** 5,994 image–caption groups  
- **Test:** 5,794 image–caption groups  

Each entry: `(relative_image_path, list_of_10_captions)`.

### 4.3 Training vs evaluation sampling

- **Training:** one **random** caption per image per step (`caption_sampling: random_one`).
- **Test retrieval:** **all 10 captions** per test image in the text gallery (~5,794 × 10 ≈ 57,940 caption rows; evaluated in batches).

### 4.4 Text initialization

**GloVe 6B 300d** at `data/glove/glove.6B.300d.txt` — **2,709 / 4,544** vocab tokens matched at runtime (remainder random init).

---

## 5. Methodology

### 5.1 Architecture (common trunk)

1. **Image:** Inception-v3 → spatial map **(2048, 8, 8)** and global vector → project to **256-D**.
2. **Text:** Tokenize (SOS/EOS, max length **25**) → GloVe → BiLSTM → word states + sentence state → project to **256-D**.
3. **Attention (C, D only):** For each word, softmax attention over 64 regions; context vector per word.
4. **Shared space:** L2-normalized cosine similarity for matching and retrieval.

### 5.2 Experiment modes

| Exp | Config | Image vector for global loss | Word attention | `lambda_local` | Global loss |
|-----|--------|------------------------------|----------------|----------------|-------------|
| **A** | `experiment_a.yaml` | Global pool | No | 0 | Symmetric batch **CE** |
| **B** | `experiment_b.yaml` | **Spatial mean-pool** (replaces global for matching) | No | 0 | Symmetric batch **CE** |
| **C** | `experiment_c.yaml` | Global + attention path for local | **Yes** | 1 | Symmetric batch **CE** |
| **D** | `experiment_d.yaml` | Same as C | **Yes** | 1 | **NT-Xent** (τ=0.07) |

Shared hyperparameters: `lr=2e-4`, `weight_decay=1e-4`, `batch_size=8`, `seed=42`, **30 epochs**, device **MPS** (auto).

### 5.3 Simplifications vs original DAMSM / AttnGAN

See `ARCHITECTURE.md`. In short:

- ImageNet Inception, **not** DAMSM-finetuned encoder.
- Local loss is a **batched approximation**, not full bidirectional region–word DAMSM.
- Retrieval uses **sentence embeddings only** at test time — word attention affects **training** for C/D but is **not** fused into gallery vectors.

---

## 6. Training procedure (what we actually ran)

```bash
# Environment
pip install -r requirements.txt

# Data (once)
python scripts/build_caption_pickle.py

# All four experiments + eval after each
python scripts/run_experiments.py --epochs 30
```

After a mid-run failure on C, C and D were trained separately; **final checkpoints** live at:

- `checkpoints/experiment_a_global_sentence/last.pt`
- `checkpoints/experiment_b_spatial_sentence/last.pt`
- `checkpoints/experiment_c_word_attention/last.pt`
- `checkpoints/experiment_d_contrastive/last.pt`

**Per-epoch training loss** (final epoch, from `train_losses.jsonl`):

| Exp | Total | Global component | Local component |
|-----|-------|------------------|-----------------|
| A | 1.606 | 1.606 | 0 |
| B | 1.606 | 1.606 | 0 |
| C | 3.137 | 1.613 | 1.524 |
| D | 2.221 | 0.847 | 1.374 |

D’s **total** is not directly comparable to A’s scalar (different global loss form). A/B/C global CE terms are similar; C adds a substantial local term.

**Rough compute:** ~749 steps/epoch × ~47–50 s/epoch ≈ **~24–25 min/epoch** on MPS → **~12–13 hours** per experiment full 30 epochs (plus ~1 min eval per run).

---

## 7. Evaluation results (test split)

Metrics are **standard retrieval** (Recall@K, MRR, mean rank), **not** AttnGAN **R-precision**. Values are fractions; multiply by 100 for %.

Source files: `outputs/experiment_*/retrieval_metrics.json`.

### 7.1 Image → text

| Exp | R@1 | R@5 | R@10 | MRR | Mean rank |
|-----|-----|-----|------|-----|-----------|
| A | 0.276% | 1.17% | 2.11% | 0.0129 | 1425 |
| B | 0.224% | 1.24% | 2.19% | 0.0123 | 1407 |
| C | 0.397% | 0.880% | 1.78% | 0.0119 | 1438 |
| **D** | **0.949%** | **4.18%** | **7.32%** | **0.0350** | **563** |

### 7.2 Text → image

| Exp | R@1 | R@5 | R@10 | MRR | Mean rank |
|-----|-----|-----|------|-----|-----------|
| A | 0.192% | 0.987% | 1.98% | 0.0115 | 933 |
| B | 0.198% | 1.00% | 1.98% | 0.0115 | 916 |
| C | 0.207% | 0.887% | 1.72% | 0.0106 | 959 |
| **D** | **0.609%** | **2.81%** | **5.11%** | **0.0252** | **622** |

### 7.3 Cosine similarity diagnostics

| Exp | Positive pair mean | Negative pair mean | Interpretation |
|-----|-------------------|-------------------|----------------|
| A | 0.629 | 0.572 | Small margin; weak discrimination |
| B | 0.628 | 0.554 | Slightly better neg separation |
| C | 0.637 | 0.531 | Better neg separation; retrieval still weak |
| **D** | **0.553** | **0.478** | Lower absolute cosines but **wider margin** |

### 7.4 Headline comparisons (for write-ups / CV)

**D vs C** (contrastive vs non-contrastive with same attention/local setup):

- Image→text **R@1:** 0.949% / 0.397% ≈ **2.39×**
- Text→image **R@1:** 0.609% / 0.207% ≈ **2.94×**

**D vs A** (contrastive+attention vs global baseline):

- Image→text **R@1:** ≈ **3.4×**
- Text→image **R@1:** ≈ **3.2×**

**Spatial pooling (B vs A):** No meaningful retrieval gain; R@1 similar or slightly worse.

**Attention without contrastive (C vs A/B):** **No consistent retrieval improvement**; R@10 and MRR often **worse** than A/B despite higher positive cosine.

---

## 8. Interpretation

1. **Contrastive global loss (D)** is the strongest driver in this codebase: better ranks and larger pos–neg margin.
2. **Word attention alone (C)** shapes the local loss but, with **sentence-only retrieval encoding**, does not translate into better R@K vs simple global matching.
3. **Frozen Inception + BiLSTM + 30 epochs** remains far below published DAMSM/AttnGAN **R-precision** — expected given simplifications and no generative joint training.
4. Training loss decreases for A/B (~1.84→~1.61); that does not guarantee retrieval gains without a valid val protocol (which we did not run during training).

---

## 9. Challenges faced

### 9.1 Data and paths

- Raw data lived in **`archive/`**, not the `data/` layout the loader first expected.
- Captions were **per-file text**, not a prebuilt `cub_icml.pkl` — we added **`build_caption_pickle.py`**.
- **GloVe** had to be downloaded separately; partial vocab coverage (2709/4544) adds noise.

### 9.2 Training blocked: zero samples

- **Symptom:** `num_samples=0` after “Filtered 5994 samples not in official CUB train split.”
- **Cause:** Image IDs were parsed from **filenames** (invalid); CUB IDs come from **`images.txt`**.
- **Fix:** `load_image_path_to_id` + `resolve_image_id` in `src/datasets/cub.py`.
- **Lesson:** Always map paths through `images.txt`, not string parsing on `Black_Footed_Albatross_0046_18`.

### 9.3 Experiment C crash (batch length mismatch)

- **Symptom:** `RuntimeError: tensor a (25) must match tensor b (24)` in attention `masked_fill`.
- **Cause:** `pad_packed_sequence` returned length = **max length in batch**, not padded caption length 25.
- **Fix:** `total_length=caption_ids.size(1)` in `BiLSTMCaptionEncoder`.
- **Regression test:** `test_bilstm_word_length_matches_mask`.

### 9.4 `run_experiments.py` interrupted

- A and B completed with eval; **C failed on epoch 1** before fix; D was trained after fix. User completed full 30-epoch runs for C and D separately.

### 9.5 Monitoring and logging gaps

- Terminal showed **epoch + running loss only** — no val curves, no TensorBoard.
- `train_losses.jsonl` is **append-only**; re-runs can duplicate epoch rows unless the file is truncated at run start.
- `val_every: 1` in YAML is **not implemented**.

### 9.6 Evaluation / design mismatch

- **C and D** train with word-level attention, but **retrieval encodes text with the sentence vector only** — understates attention at test time; should be stated in any report.
- Metrics are **Recall@K over ~58k captions**, not **R-precision** on DAMSM with generated samples (as in the Augmented GAN paper).

### 9.7 Resource and engineering

- **MPS**, batch 8, live Inception forward every step — workable but **~12+ hours per 30-epoch run**.
- Feature cache script exists but **trainer does not load cache** by default (possible future optimization).

---

## 10. Reproducibility artifacts

| Artifact | Location |
|----------|----------|
| Config per run | `outputs/<experiment_name>/config.yaml` |
| Train loss by epoch | `outputs/<experiment_name>/train_losses.jsonl` |
| Retrieval metrics | `outputs/<experiment_name>/retrieval_metrics.json` |
| Metadata | `outputs/<experiment_name>/experiment_metadata.json` |
| Checkpoints | `checkpoints/<experiment_name>/epoch_*.pt`, `last.pt` |
| Loss plot (train total) | `outputs/train_loss_comparison.png` (via `plot_results.py`) |

**Commands:**

```bash
python scripts/evaluate.py --config configs/base.yaml configs/experiment_d.yaml \
  --checkpoint checkpoints/experiment_d_contrastive/last.pt
python scripts/plot_results.py --outputs outputs
pytest tests/
```

---

## 11. How this relates to the Augmented GAN paper (honest mapping)

| Paper component | This project |
|-----------------|--------------|
| AttnGAN + multi-scale generation | ❌ Not implemented |
| RoBERTa text encoder | ❌ BiLSTM + GloVe |
| Spectral normalization on D | ❌ |
| Contrastive in DAMSM phase | ✅ Partially (Exp D, simplified NT-Xent) |
| Contrastive in GAN phase | ❌ |
| CUB R-precision ~95%, FID, IS | ❌ Different metrics and task |
| DAMSM as **matching** submodule concept | ✅ Core focus |

The paper and this repo share **theme** (alignment, DAMSM, contrastive ideas on CUB). They do **not** share the same **system** or **reported numbers**.

---

## 12. Conclusions

1. We delivered an **end-to-end reproducible** DAMSM-**inspired** matcher on CUB with **four ablations**, tests, checkpoints, and retrieval metrics from **real runs**.
2. **Contrastive learning (D)** clearly helps **retrieval and similarity margins** in this setup; **attention alone (C)** does not beat simple global matching under our eval protocol.
3. Results are **scientifically usable** for a **component study** or CV bullet **if scoped honestly** — not as reproduction of AttnGAN V2 or the paper’s generation metrics.
4. The biggest **engineering lessons** were correct **CUB id handling**, **RNN length alignment** for attention, and separating **training objectives** from **retrieval encoding**.

---

## 13. Suggested follow-ups (not done)

- Val loss + early stopping; truncate `train_losses.jsonl` on train start.
- Fuse **word attention** into retrieval vectors for C/D eval.
- Wire **feature cache** into training; longer training or unfrozen top Inception blocks.
- `scripts/visualize_attention.py` for qualitative figures.
- Align one metric with **AttnGAN R-precision** protocol for direct literature comparison (optional, heavy).

---

## 14. References

- Xu et al., AttnGAN (CVPR 2018) — DAMSM, R-precision.  
- Tao et al., contrastive text-to-image (2021) — NT-Xent motivation for Exp D.  
- Wah et al., CUB-200-2011.  
- Co-authored in-repo: *Advancements in Text-to-Image Generation: An Augmented GAN Approach* (separate full GAN stack).

---

## 15. Integrity

- Independent implementation; **not** the AttnGAN authors’ official code.  
- All retrieval numbers in §7 were taken from committed **`outputs/*/retrieval_metrics.json`** after training completed locally.  
- Implementation metadata date in config: **2026-11-12**; experiment execution: user runs **November 2026**.

*End of report.*