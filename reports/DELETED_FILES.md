# Files deleted, and why

The instruction was to delete only what is provably unused, and to keep anything
uncertain rather than risk removing something important. Only **one** thing in
the original archive met that bar.

## Deleted

| Path (in the original archive) | Files | Reason |
|---|---|---|
| `car_price/car_price/__pycache__/` | 3 (`.pyc`) | Python bytecode cache. Regenerated automatically on first run, tied to a specific interpreter version (`cpython-311`), and not source. Nothing imports from it. |

That is the complete list.

## Not deleted — relocated instead

Everything below is either a trained checkpoint, a dataset, or code that could
not be proven dead. Deleting a checkpoint or a dataset on the grounds that its
file name looks old is exactly the mistake the brief warned against, so each one
was moved and documented instead.

| Original path | New path | Why it was kept |
|---|---|---|
| `car_price/car_price/app_backup.py` | `legacy/code/app_backup.py` | An earlier version of the API. Superseded by `app.py`, but it is the only record of the first working service. |
| `car_price/car_price/static/index_backup.html` | `legacy/code/index_backup.html` | Same, for the front end. |
| `car_price/car_price/train_brand.py` | `legacy/code/train_brand_from_scratch.py` | The first brand model (a from-scratch CNN). Superseded by the EfficientNet version, but it is a distinct model, not a duplicate. |
| `car_price/car_price/brand_data/best_brand.pth` | `legacy/checkpoints/best_brand.pth` | Trained checkpoint. Never delete a checkpoint. |
| `car_price/car_price/brand_data_external/best_brand_external.pth` | `legacy/checkpoints/best_brand_external.pth` | Trained checkpoint. |
| `car_price/car_price/brand_data_external/*.csv` | `legacy/datasets/brand_data_external/` | The previous brand split, and the CLIP filter results that produced the current one. Evidence of dataset preparation. |
| `car_price/car_price/brand_data_external/{review_sheets,inspection_sheets}/` | `legacy/datasets/brand_data_external/` | 21 contact sheets used for manual review. |
| `car_price/car_price/brand_data/classes.csv` | `legacy/datasets/brand_data_old/classes.csv` | Class list of the first split. |
| `car_price/car_price/brand_data/{train,val,test}.csv` | `datasets/price_labels/` | **Not legacy at all.** These are the price model's label tables — the only surviving copy of its dataset. Promoted, not archived. |
| 9 diagnostic scripts | `legacy/diagnostics/` | See below. |

### The nine diagnostic scripts

`check_brand.py`, `check_counts.py`, `check_order.py`, `check_samples.py`,
`make_five_cars.py`, `make_review_sheets.py`, `inspect_listings.py`,
`classify_all_splits.py`, `test_exterior_filter.py`, plus `check_listing.py` and
`make_contact_sheet.py` from the outer folder.

None is imported by `src/`. Several are near-duplicates of each other. They were
kept because two of them (`classify_all_splits.py`, `test_exterior_filter.py`)
produced the exterior/interior filter results that the current dataset was built
from — they are evidence of how the data was prepared, and the brief asks for that
evidence to be traceable.

They cannot run from this package: all of them point at the original Windows photo
collection, which is not included.

## Nothing was renamed or edited inside a dataset

The split CSVs are byte-identical to the originals. No row was added, removed or
reordered. The only change to the dataset tree is that the 54 brand directories
(`train`, `val`, `test` × 18 brands) were renamed from the escaped `#U062a#U0648...`
form back to real Arabic, which is what they were called on the machine that
produced them. The image files themselves are untouched, byte for byte.
