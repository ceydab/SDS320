import os
import pandas as pd
import json
import re
import io, numpy as np, rasterio
from PIL import Image
from rasterio.transform import Affine
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
token = os.getenv("HF_TOKEN") 

splits = {'train': 'data/train-00000-of-00001.parquet', 'validation': 'data/validation-00000-of-00001.parquet', 'test': 'data/test-00000-of-00001.parquet'}
train_df = pd.read_parquet("hf://datasets/CSCRS/kate-cd/" + splits["train"])
test_df = pd.read_parquet("hf://datasets/CSCRS/kate-cd/" + splits["test"])
val_df = pd.read_parquet("hf://datasets/CSCRS/kate-cd/" + splits["validation"])

print({k: len(v) for k, v in dict(train=train_df, val=val_df, test=test_df).items()})
print(train_df.dtypes)
print({c: type(train_df.iloc[0][c]).__name__ for c in train_df.columns})



maxar_file_path = 'data/raw/history_maxar.json'
pleidas_file_path = 'data/raw/history_pleidas.json'
label_file_path = 'data/raw/filename_mapping.txt'
with open(maxar_file_path, 'r', encoding='utf-8') as f:
    maxar_data = json.load(f)

with open(pleidas_file_path, 'r', encoding='utf-8') as f:
    pleidas_data = json.load(f)

with open(label_file_path, 'r', encoding='utf-8') as f:
    label_lines = f.read().splitlines()




records = []
def clean_labels(line):
    line = line.strip()
    if not line:
        return

    parts = line.split()
    if len(parts) < 2:
        return

    left_path, right_path = parts[0], parts[1]
    if '/label/' not in left_path and '/label/' not in right_path:
        return


    group_match = re.search(r'^\.?/(test|train|val)/', left_path)
    patch_match = re.search(r'(tile_(?:maxar_|pleiades_|pleidas_)?\d+_patch_\d+)', left_path)
    label_match = re.search(r'(?:test|train|val)_(\d+)\.png$', right_path)

    if group_match and patch_match and label_match:
        records.append({
            'patch': patch_match.group(1),
            'label': int(label_match.group(1)),
            'group': group_match.group(1),
        })


for line in label_lines:
  clean_labels(line)

for r in records[-5:]:
    print(f"patch: {r['patch']}")
    print(f"label: {r['label']}")
    print(f"group: {r['group']}\n")



def clean_patch_name(name):
  if not isinstance(name, str):
    return name
  # Removes trailing .tif (case-insensitive)
  return re.sub(r'\.tif$', '', name.strip(), flags=re.IGNORECASE)


cleaned = []
def extract_sensor_records(item):
  # Support either a list of record dicts or a dict mapping keys to record dicts
    
    if not isinstance(item, dict):
      return

    transform = item.get('tif_transform')
    res = (
        transform[0]
        if isinstance(transform, (list, tuple)) and len(transform) > 0
        else None
    )

    cleaned.append({
        'patch': clean_patch_name(item.get('patch_name')),
        'bounds': item.get('tile_bounds'),
        'res': res,
    })

    return cleaned


for item in (maxar_data+pleidas_data):
  tif_records = extract_sensor_records(item)


print('final count:', len(tif_records))
print('sample:', tif_records[-4:])
 
tif_by_patch = {}
for item in tif_records:
  patch_key = item.get('patch')
  if patch_key and patch_key not in tif_by_patch:
    tif_by_patch[patch_key] = item

rows = []
missing_patches = []

for rec in records:
  patch_key = rec.get('patch')
  tif_item = tif_by_patch.get(patch_key)

  if tif_item is None:
    missing_patches.append(patch_key)

  rows.append({
      'patch': patch_key,
      'group': rec.get('group'),
      'label': rec.get('label'),
      'bounds': tif_item.get('bounds') if tif_item else None,
      'res': tif_item.get('res') if tif_item else None,
  })

table = pd.DataFrame(rows)
print('Table shape:', table.shape)
print('Unmatched patches in records:', len(missing_patches))

train_meta = table[table["group"] == "train"]
val_meta = table[table["group"] == "val"]
test_meta = table[table["group"] == "test"]

def attach_metadata(df, group_table, cols=('bounds', 'res', 'patch'), label_offset=1):
  # Deduplicate by label so .map() never fails on duplicate labels
  sub = group_table.drop_duplicates(subset=['label']).set_index('label')

  # Convert DataFrame's 0-based index to 1-based label keys (0 -> 1, 1 -> 2, ...)
  lookup_keys = df.index + label_offset

  out = df.copy()
  for col in cols:
    if col in sub.columns:
      out[col] = lookup_keys.map(sub[col])
  return out


train_df = attach_metadata(train_df, table[table['group'] == 'train'])
val_df = attach_metadata(val_df, table[table['group'] == 'val'])
test_df = attach_metadata(test_df, table[table['group'] == 'test'])

print({k: len(v) for k, v in dict(train=train_df, val=val_df, test=test_df).items()})
print(train_df.dtypes)
print({c: type(train_df.iloc[0][c]).__name__ for c in train_df.columns})


for n, d in dict(train=train_df, val=val_df, test=test_df).items():
    print(n, len(d), "missing bounds:", d["bounds"].isna().sum())



def convert_2_tif(v, path, bounds, res, crs="EPSG:32637"):
    minx, miny, maxx, maxy = bounds
    arr = np.asarray(Image.open(io.BytesIO(v["bytes"])).convert("RGB"))
    h, w = arr.shape[:2]
    # bounds are pixel centres of first/last pixel: check, then move to the outer corner
    assert abs((maxx - minx) - (w - 1) * res) < 1e-3 and abs((maxy - miny) - (h - 1) * res) < 1e-3, \
        "bounds don't match this patch size and resolution"
    transform = Affine(res, 0, minx - res / 2, 0, -res, maxy + res / 2)
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=3,
                       dtype="uint8", crs=crs, transform=transform) as dst:
        dst.write(arr.transpose(2, 0, 1))

def save_label_png(v, path):
  img = Image.open(io.BytesIO(v["bytes"]))
  arr = np.asarray(img)
  if arr.ndim == 3:
    arr = arr[:, :, 0]
  Image.fromarray(arr).save(path, format="PNG")

def save_split(df, out_dir, prefix, label_col="label"):
  out_path = Path(out_dir)
  out_path.mkdir(parents=True, exist_ok=True)
  for i, r in df.iterrows():
    convert_2_tif(
        r["pre_image"],
        out_path / f"{prefix}_{i}_pre.tif",
        r["bounds"],
        r["res"],
    )
    convert_2_tif(
        r["post_image"],
        out_path / f"{prefix}_{i}_post.tif",
        r["bounds"],
        r["res"],
    )

    save_label_png(r[label_col], out_path / f"{prefix}_{i}_label.png")


save_split(train_df, "data/tifs/train", "train")
save_split(val_df, "data/tifs/val", "val")
save_split(test_df, "data/tifs/test", "test")