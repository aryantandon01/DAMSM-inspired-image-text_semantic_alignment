# Dataset setup (not included in the GitHub repo)

This repository does **not** ship CUB images, captions, or GloVe (size and licensing).

## 1. CUB-200-2011

Download [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) and place it at:

```
archive/CUB_200_2011/
```

(or update `cub_root` in `configs/base.yaml`).

## 2. Captions (10 per image)

Use CVPR 2016 bird caption files (AttnGAN-style layout), e.g. under:

```
archive/cvpr2016_cub/text_c10/
```

Build the pickle:

```bash
python scripts/build_caption_pickle.py
```

Output: `data/captions/cub_icml.pkl`

## 3. GloVe

Download [GloVe 6B 300d](https://nlp.stanford.edu/projects/glove/) → `data/glove/glove.6B.300d.txt`

## Expected counts

After `build_caption_pickle.py`: **5994** train / **5794** test image–caption groups.