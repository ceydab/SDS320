# Analysis of Earthquake Induced​ Building Cover Damage of 2023 ​Maras Earthquake​
---
## Short summary

This research focuses on building a deep learning model utilizing an existing study's dataset, [KATE-CD](https://github.com/hkayabilisim/kate-cd)  by Istanbul Technical University, to create a change detection model that can correctly detect collapsed buildings in the 5 Turkish cities included in KATE-CD dataset pairs, utilizing airborne imagery. Additionally, a collapse ratio analysis across cities is conducted utilizing [OSM building cover](https://research.utwente.nl/en/datasets/oshdb-openstreetmap-history-data-analysis-8/).
---
## Research question

How did building cover change in the areas affected by the 2023 earthquake, and how do the damage patterns vary across the cities?

---
## Data sources

- [KATE-CD](https://github.com/hkayabilisim/kate-cd)
- [OSM](https://research.utwente.nl/en/datasets/oshdb-openstreetmap-history-data-analysis-8/)


---
## Methods

1. Baselines
    - Trains three models (early fusion, siamese difference and siamese difference post) for change detection, reports the results in outputs folder. Final models are selected based on the results

2. Foundation
    - Uses GeoAI ChangeStar zeroshot model (s1c1_vitb and s9c1_vitb)
    - Finetunes GeoAI Changestar models (s1c1_vitb and s9c1_vitb)

3. Neighborhood
    - Obtains OSM building cover maps via HeiGit API
    - Compares the 2022, 2023, and 2024 building covers, and KATE-CD dataset.

---
## Repository structure

sds320/
├── README.md
├── requirements.txt
├── .env                          # HF_TOKEN (not committed)
├── configs/
│   ├── unet_final.yaml           # final U-Net settings
│   ├── unet_ablation.yaml        # U-Net experiments (architecture, TTA, augmentation)
│   ├── changestar_final.yaml     # final ChangeStar fine-tuning settings
│   └── changestar_ablation.yaml  # zero-shot, s9 vs s1 variant, threshold choice
├── src/
│   ├── common/                   # shared by both models
│   │   ├── data.py               # dataset loading, KateCD, augmentation, loaders
│   │   ├── metrics.py            # precision, recall, F1, F2, IoU, mIoU, accuracy, thresholds
│   │   ├── tta.py                # test-time augmentation (8 flip/rotation views)
│   │   ├── tif_conversion.py     # PNG to georeferenced GeoTIFF
│   │   ├── visualize.py          # error maps, training curves, threshold sweeps
│   │   └── utils.py              # seeding, paths, config loading, logging
│   ├── baselines/                # model 1: U-Net variants (ResNet-34 encoder)
│   │   ├── model.py              # early_fusion, siamese_diff, siamese_diff_post
│   │   ├── train.py
│   │   └── evaluate.py
│   ├── foundation/               # model 2: ChangeStar (ViT-B)
│   │   ├── model.py              # load pretrained model, forward pass, parameter groups
│   │   ├── zero_shot.py          # pretrained model on GeoTIFFs, no training
│   │   ├── train.py              # fine-tuning on KATE-CD
│   │   └── evaluate.py
│   └── neighborhood/             # OSM building cover analysis
│       ├── building_based.py     # compares pixel areas based on building cover
│       ├── building_counts.py    # building counts in 2022, 2023 and 2024 obtained
│       ├── pixel_based.py        # pixel areas based on damage labels
│       └── public_buildings.py   # comparing buildings that exists in 2022 OSM cover in 2023 and 2024
├── data/
│   └── tifs/                     # saved GeoTIFFs and labels: train/, val/, test/
├── metadata/                     # patch bounds and resolution used for GeoTIFF conversion
└── outputs/
    ├── baselines/
    │   ├── checkpoints/          
    │   ├── history/              # per-epoch training and validation metrics (CSV)
    │   ├── logs/
    │   ├── results/              # metric tables
    │   └── figures/
    ├── foundation/
    │   ├── checkpoints/
    │   ├── history/
    │   ├── logs/
    │   ├── results/              # includes zero_shot.csv
    │   └── figures/
    └── neighborhood/             # .csv file results
        └── figures/              # example results
---
## How to run

Explain the environment setup and the order of notebooks or scripts.
1. `pip install -r requirements.txt`
2. Set the environment variables in .env: 
    - HF_TOKEN = ""
    - OHSOME_TOKEN = "" obtain from https://account.heigit.org/manage/key
3. Create the tif files if you will run the zeroshot model `python src\common\tif_conversion.py`
4. Baseline models:
    - ablation
        `!python -m baselines.train --model early_fusion     --jitter basic --tag arch`
        `!python -m baselines.train --model siamese_diff     --jitter basic --tag arch`
        `!python -m baselines.train --model siamese_diff_post --jitter basic --tag arch`

        `!python -m baselines.evaluate --model early_fusion      --tag arch --no-tta --thresholds 0.5 tuned --test`
        `!python -m baselines.evaluate --model siamese_diff      --tag arch --no-tta --thresholds 0.5 tuned --test`
        `!python -m baselines.evaluate --model siamese_diff_post --tag arch --no-tta --thresholds 0.5 tuned --test`

    - final

        `!python -m baselines.train --model siamese_diff`
        `!python -m baselines.evaluate --model siamese_diff --thresholds 0.5 --test`
        `!python -m baselines.evaluate --model siamese_diff --no-tta --thresholds 0.5 --test`

        `!python -m baselines.train --model siamese_diff_post`
        `!python -m baselines.evaluate --model siamese_diff_post --thresholds 0.5 --test`
        `!python -m baselines.evaluate --model siamese_diff_post --no-tta --thresholds 0.5 --test`
    - observe thresholds
        `!python -m baselines.evaluate --thresholds 0.6 0.5 0.4 0.3 0.2 tuned_f2 --figures`
5. Foundation model zero-shot: 
        `!python -m foundation.zero_shot --test`  
6. Foundation fine-tuned
    - s1c1
        `!python -m foundation.train`
        `!python -m foundation.evaluate`
    - s9c1
        `!python -m foundation.train --model s9_s9c1_vitb --tag ft_s9`
        `!python -m foundation.evaluate --model s9_s9c1_vitb --tag ft_s9 --test`

7. Neighborhood
        `python src\neighborhood\pixel_based.py`
        `python src\neighborhood\building_based.py`
        `python src\neighborhood\building_counts.py`
        `python src\neighborhood\public_buildings.py`
        

---
## Results

| Model | Precision | Recall | F1 | F2 | IoU0 | IoU1 | mIoU | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s1_s1c1_vitb_test_0.15` | 0.6347 | **0.7769** | 0.6987 | **0.7436** | 0.9806 | 0.5369 | 0.7588 | 0.9811 |
| `s9_s9c1_vitb_test_0.50` | **0.6981** | 0.7036 | **0.7009** | 0.7025 | **0.9827** | 0.5395 | **0.7611** | **0.9830** |
| `siamese_diff_0.1` | 0.6772 | 0.5605 | 0.6134 | 0.5805 | 0.4423 | 0.9797 | 0.7110 | 0.9800 |
| `siamese_diff_post_0.5` | 0.6801 | 0.5925 | 0.6333 | 0.6082 | 0.4634 | **0.9803** | 0.7218 | 0.9806 |

Changestar showed a more suitable correlation between recall and precision.

Neighborhood analysis showed that the KATE-CD data was not perfectly distributed across and within the cities.

---
## Limitations

More testing with the foundation and baseline models could improve the results.

OSM 2022 building cover was not complete.

---
## AI use

I used a large language model (Claude Sonnet 5.5 medium) as an assistance tool during the
preparation of this project for the folder structure adjustments while switching from Google Colab to a structured repository and for AI-assisted coding. 

---
## Licence and citation

MIT License

Copyright (c) 2026 ceydab

