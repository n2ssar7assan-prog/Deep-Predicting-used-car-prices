# Dataset reference

Two datasets live side by side. They are not interchangeable.

| | brand dataset | price dataset |
|---|---|---|
| Location | `datasets/brand_exterior_v2/` | `datasets/price_labels/` |
| Images | **3,902, included** | 8,669 referenced, **not included** |
| Labels | brand (18 classes) | price in EGP + 8 metadata fields |
| Used by | `train_brand.py`, `evaluate_brand.py`, `app.py` (classifier) | `train_price.py`, `app.py` (regressor) |
| Reproducible here | yes | no, checkpoint only |

---

## 1. Brand dataset

### 1.1 Shape

```
datasets/brand_exterior_v2/
├── classes.csv          18 rows: brand, class_id
├── train.csv         3,076 rows: image_path, relative_path, brand, listing_id, image, split
├── val.csv             416 rows: same columns
├── test.csv            410 rows: same columns
├── train/<brand>/<listing_id>/<n>.jpg
├── val/<brand>/<listing_id>/<n>.jpg
└── test/<brand>/<listing_id>/<n>.jpg
```

3,902 images, 893 distinct cars, 18 brands. Verified: every row's
`relative_path` resolves to a file on disk (3,902 of 3,902).

### 1.2 The 18 brands

```
ام جى، اوبل، اودي، بورش، بي ام دبليو، بيجو، تويوتا، جيب، جيتور،
رينو، سكودا، شيفروليه، فولكس فاغن، كيا، لاند روفر، مرسيدس، نيسان، هيونداي
```

### 1.3 Split rule

The split is by **car**, not by image: every photograph of one `listing_id` lands
in exactly one split. Verified: train ∩ val = ∅, train ∩ test = ∅, val ∩ test = ∅,
and 714 + 90 + 89 = 893 distinct listings.

This matters. Splitting by image would let the same car appear in training and in
test, and the reported accuracy would be meaningless.

### 1.4 Cars and images per brand per split

| Brand | train cars | val cars | test cars | train imgs | val imgs | test imgs |
|---|---|---|---|---|---|---|
| مرسيدس | 189 | 24 | 24 | 775 | 108 | 102 |
| بي ام دبليو | 74 | 10 | 9 | 322 | 40 | 42 |
| كيا | 56 | 8 | 6 | 244 | 42 | 30 |
| هيونداي | 48 | 6 | 6 | 224 | 32 | 27 |
| نيسان | 38 | 5 | 4 | 151 | 23 | 18 |
| تويوتا | 36 | 4 | 5 | 169 | 21 | 26 |
| ام جى | 31 | 4 | 4 | 137 | 19 | 19 |
| رينو | 30 | 3 | 4 | 144 | 11 | 19 |
| لاند روفر | 27 | 3 | 4 | 113 | 10 | 19 |
| جيب | 25 | 3 | 3 | 102 | 11 | 12 |
| بيجو | 24 | 3 | 3 | 103 | 9 | 15 |
| اودي | 23 | 3 | 3 | 99 | 18 | 13 |
| سكودا | 23 | 3 | 3 | 97 | 15 | 18 |
| شيفروليه | 21 | 2 | 3 | 90 | 12 | 13 |
| اوبل | 19 | 3 | 2 | 93 | 11 | 9 |
| بورش | 17 | 2 | 2 | 71 | 11 | 10 |
| جيتور | 17 | 2 | 2 | 69 | 12 | 8 |
| فولكس فاغن | 16 | 2 | 2 | 73 | 11 | 10 |
| **total** | **714** | **90** | **89** | **3,076** | **416** | **410** |

### 1.5 What this distribution means for the results

- Mercedes is 26.5 % / 26.7 % / 27.0 % of the three splits. A model that only ever
  got Mercedes right would already score 27 % on test.
- Four brands have 2 test cars; thirteen have 4 or fewer.
- The per-brand table in `results/test_brand_metrics.csv` therefore contains
  entries like بورش with F1 = 0.00 (2 cars, both wrong) and اودي with F1 = 1.00
  (3 cars, all right). Neither number means what it looks like.
- Only مرسيدس (24 cars, F1 0.958), بي ام دبليو (9 cars, 0.857) and كيا (6 cars,
  0.833) carry any weight.

### 1.6 How it was built

1. Photographs collected per listing (external collector, not in this package).
2. A CLIP-based interior/exterior classifier scored every image
   (`legacy/datasets/brand_data_external/*_clip_results.csv`).
3. Exterior shots only were copied into `split/brand/listing/`, split by listing
   (`src/training/prepare_brand_dataset.py`).
4. `classes.csv` and the three split CSVs were written.

---

## 2. Price dataset

### 2.1 What is here

```
datasets/price_labels/
├── train.csv                    6,886 rows, 716 listings
├── val.csv                        894 rows,  90 listings
├── test.csv                       889 rows,  90 listings
└── manifest_reconstructed.csv   8,669 rows (the three concatenated)
```

Columns: `image_path, listing_id, price_egp, price_raw, brand, model, year,
mileage_km, transmission, fuel, colour, location, posted_at, source_url,
image_index, n_images, sha256, capture_method, full_path`.

Price range: 265,000 – 18,200,000 EGP. 18 brands, 191 distinct model strings.

### 2.2 What is not here

The **8,669 photographs**. Every `image_path` looks like `images/7334892/00.jpg`,
relative to the original collector's photo folder, and none of those files are in
this package. `train_price.py` reports this honestly rather than failing silently:

```
صور موجودة: 0 من 8669
مفيش صور، راجع --root
```

### 2.3 About `manifest_reconstructed.csv`

It is the three split CSVs concatenated, in train / val / test order. It gives
the price pipeline a complete, well-formed label table so the code can be read,
tested and demonstrated.

**It is not the original manifest, and it cannot reproduce the original split.**

It also cannot reproduce the price checkpoint. The archived checkpoints were
trained on a label table that carried 57 brands, 244 models and 5 fuel values;
this table has 18, 191 and 3. Rebuilding the trainer's split on it yields
ym 14.4072 / ys 0.7552 and a year mean of 2020.9874, against the checkpoint's
14.3531 / 0.8291 and 2020.8754, so a fresh run here produces a different, smaller
model. The table the price model was trained on is not in this package.
`train_price.py` derives its partition from
`RandomState(42).permutation(df.listing_id.unique())`, and `unique()` preserves
first-appearance order in the file. Concatenating the outputs of a split gives a
different order from the original input, so the same seed yields a different
80/10/10 partition. Exact reproduction needs the original `image_manifest.csv`.

### 2.4 What reproduction would require

1. The original `image_manifest.csv` (or the reconstructed one, accepting a
   different split).
2. The 8,669 photographs at `images/<listing_id>/<n>.jpg` under the folder passed
   as `--root`.
3. `python src/training/train_price.py --csv <manifest> --root <photo folder>`

---

## 3. File-name portability note

The original archive stored the Arabic brand directories as `#U062a#U0648...`
escapes (a quirk of the archiver used). In this package every directory name has
been decoded back to real Arabic, so the folder tree matches `relative_path` in
the CSVs and the code finds every image on any operating system.

If the image folders are ever restored from the original archive by hand, run
`scripts/restore_images.py`, which performs the same decoding.
