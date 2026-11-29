# NITPY: normal and satellite image captioning, matching and retrieval

A pipeline that decides whether an image is a normal (street-level) photo or a satellite image, captions it with a suitable model, scores image-text matches, tags satellite land use, and builds hierarchical (paragraph, sentence, keyword) descriptions for satellite images. **All models are pretrained and used as released; nothing was trained or fine-tuned.**

## Pipeline

```mermaid
flowchart TD
  A[Input image] --> B[CLIP zero-shot router]
  B -->|normal| C[BLIP-base / BLIP-large captions] --> D[CLIP image-text matching]
  B -->|satellite| E[RSICD-BLIP + BLIP captions]
  E --> F[RemoteCLIP: land-use tags, matching, text search]
  E --> G[Qwen2-VL-2B: paragraph, sentences, keywords]
```

## Models

| Stage | Model |
|---|---|
| Router, normal matching | OpenAI CLIP ViT-B/32 (QuickGELU) via open_clip |
| Normal captions | Salesforce/blip-image-captioning-base and -large |
| Satellite captions | Gurveer05/blip-image-captioning-base-rscid-finetuned (third-party BLIP-base fine-tuned on RSICD) |
| Satellite tags, matching, search | RemoteCLIP ViT-B/32 (chendelong/RemoteCLIP) |
| Hierarchical description | Qwen/Qwen2-VL-2B-Instruct |
| Caption agreement | sentence-transformers/all-MiniLM-L6-v2 |

## Dataset (100 images)

- **Satellite, 70:** UC Merced (Hugging Face `blanchon/UC_Merced`), 7 classes x 10: buildings, denseresidential, mediumresidential, freeway, intersection, forest, golfcourse. Built by `dataset.py` (seed 42).
- **Normal urban, 30:** Places365 validation images, 6 groups x 5: cars, road, building, house, supermarket, cafe. Built by `normal.py` (seed 42); `DATASETS/Normal_Urban/labels_normal.csv` keeps both the group and the original Places365 class.

## Repository layout

- `NITPY_clean_v2.ipynb`: the main notebook (A setup, B one image, C experiments, D results and demo).
- `dataset.py`, `normal.py`: dataset builders. `run.py`: early router baseline.
- `DATASETS/`: images and labels. `outputs/`: result tables and figures.

## How to run

1. Open `NITPY_clean_v2.ipynb` in Colab (T4 GPU) or Kaggle. Do **not** use "Run all".
2. Run A1 to A6 once, then C1 (all 100 images), C2 (all 70 satellite images) and C3. C1 and C2 save progress and resume after a disconnect.
3. Run the D cells for metrics, figures and the Gradio demo (D7). Models need about 5 GB of GPU memory without Qwen and 8 to 9 GB with it.

## Results (100 images)

All numbers come from the result CSVs in this repository. The dataset is small, so treat them as indicative.

### Router (normal vs satellite)

Accuracy **0.970**; satellite precision 0.959, recall 1.000, F1 0.979; normal precision 1.000, recall 0.900. Three normal images were sent to the satellite branch (`building_03`, `cafe_02`, `supermarket_04`). Normal vs satellite is an easy task because the viewpoints differ, so this is image-source classification, not proof of urban understanding. An earlier run of `run.py` on the first 80 images (before the QuickGELU fix) gave 100% for zero-shot CLIP and for logistic regression and SVMs; that is a separate experiment.

![router](outputs/fig_router_confusion.png)

### Land-use tagging (RemoteCLIP, 70 satellite images)

Top-1 accuracy **0.843**, top-3 accuracy **1.000**, macro F1 0.811. Dense and medium residential are confused: 9 of 10 medium-residential images were tagged as dense residential.

|                                 |   precision |   recall |   f1-score |   support |
|:--------------------------------|------------:|---------:|-----------:|----------:|
| buildings                       |       0.909 |    1     |      0.952 |        10 |
| dense residential area          |       0.471 |    0.8   |      0.593 |        10 |
| forest or trees                 |       1     |    1     |      1     |        10 |
| freeway or highway              |       1     |    1     |      1     |        10 |
| golf course or open green space |       1     |    1     |      1     |        10 |
| medium density residential area |       1     |    0.1   |      0.182 |        10 |
| road intersection               |       0.909 |    1     |      0.952 |        10 |
| macro avg                       |       0.898 |    0.843 |      0.811 |        70 |
| weighted avg                    |       0.898 |    0.843 |      0.811 |        70 |

![tags](outputs/fig_tag_confusion.png)

### Captioning (correctly routed images)

CLIP match and RemoteCLIP match are cosine similarities between image and caption (they measure alignment, not correctness). Keyword hit is a rough check for an expected word in the caption.

|                             |   n |   clip_match |   remoteclip_match |   keyword_hit |   seconds |
|:----------------------------|----:|-------------:|-------------------:|--------------:|----------:|
| ('normal', 'BLIP-base')     |  27 |        0.274 |              0.277 |         0.852 |     0.264 |
| ('normal', 'BLIP-large')    |  27 |        0.28  |              0.283 |         0.815 |     0.359 |
| ('satellite', 'BLIP-base')  |  70 |        0.306 |              0.272 |         0.771 |     0.27  |
| ('satellite', 'BLIP-large') |  70 |        0.304 |              0.278 |         0.843 |     0.352 |
| ('satellite', 'RSICD-BLIP') |  70 |        0.267 |              0.27  |         0.871 |     0.325 |

Paired bootstrap (5,000 resamples). "clear" means the 95% interval excludes 0:

| branch    | comparison                  | metric           |   mean_diff | 95% interval     | clear   |
|:----------|:----------------------------|:-----------------|------------:|:-----------------|:--------|
| satellite | RSICD-BLIP minus BLIP-large | remoteclip_match |     -0.0077 | [-0.019, +0.004] | False   |
| satellite | RSICD-BLIP minus BLIP-large | clip_match       |     -0.0367 | [-0.044, -0.029] | True    |
| satellite | RSICD-BLIP minus BLIP-large | keyword_hit      |      0.0286 | [-0.071, +0.129] | False   |
| satellite | RSICD-BLIP minus BLIP-base  | remoteclip_match |     -0.0023 | [-0.014, +0.010] | False   |
| satellite | RSICD-BLIP minus BLIP-base  | clip_match       |     -0.0384 | [-0.046, -0.031] | True    |
| satellite | RSICD-BLIP minus BLIP-base  | keyword_hit      |      0.1    | [-0.014, +0.214] | False   |
| normal    | BLIP-large minus BLIP-base  | remoteclip_match |      0.0057 | [-0.003, +0.014] | False   |
| normal    | BLIP-large minus BLIP-base  | clip_match       |      0.0061 | [-0.003, +0.016] | False   |
| normal    | BLIP-large minus BLIP-base  | keyword_hit      |     -0.037  | [-0.185, +0.111] | False   |

The satellite specialist (RSICD-BLIP) is **not clearly better** than the general BLIP models. Its lower CLIP match reflects CLIP's preference for plain general captions, not worse quality.

![captions](outputs/fig_captions.png)

### Text-to-image search on 70 satellite images (8 queries)

Relevant classes per query were chosen by hand. R@10 is capped when a query has more than 10 relevant images.

| query                                     |   P@5 CLIP |   P@5 RemoteCLIP |   R@10 CLIP |   R@10 RemoteCLIP |   AP CLIP |   AP RemoteCLIP |
|:------------------------------------------|-----------:|-----------------:|------------:|------------------:|----------:|----------------:|
| a dense forest                            |        1   |              1   |        0.9  |               1   |      0.98 |            1    |
| a freeway or highway with cars            |        0.8 |              1   |        0.6  |               0.9 |      0.78 |            0.93 |
| a golf course                             |        1   |              1   |        1    |               1   |      1    |            1    |
| a large green space with trees            |        0.8 |              1   |        0.4  |               0.5 |      0.78 |            0.93 |
| a road intersection                       |        1   |              1   |        0.8  |               1   |      0.94 |            1    |
| dense residential buildings               |        1   |              1   |        0.6  |               0.5 |      0.76 |            0.71 |
| houses with trees and yards               |        1   |              1   |        0.45 |               0.5 |      0.91 |            0.9  |
| residential buildings near a road network |        1   |              0.8 |        0.3  |               0.3 |      0.86 |            0.84 |

Mean over queries:

| model      |   P@5 |   R@10 |    AP |
|:-----------|------:|-------:|------:|
| CLIP       | 0.95  |  0.631 | 0.877 |
| RemoteCLIP | 0.975 |  0.712 | 0.913 |

RemoteCLIP is better on average, clearly so for freeway and green-space queries.

![search](outputs/fig_text_search.png)

### Hierarchical captions (satellite)

Each generated text is used as a query for its own image among 70 images.

| query text          |   R@1 |   R@5 |   R@10 |   MRR |   P@5 same class |
|:--------------------|------:|------:|-------:|------:|-----------------:|
| Paragraph           | 0.214 | 0.6   |  0.786 | 0.367 |            0.674 |
| Sentences           | 0.143 | 0.571 |  0.7   | 0.33  |            0.62  |
| Keywords (verified) | 0.071 | 0.443 |  0.643 | 0.248 |            0.569 |
| Hierarchy fusion    | 0.214 | 0.557 |  0.757 | 0.37  |            0.651 |
| RSICD-BLIP          | 0.157 | 0.5   |  0.714 | 0.326 |            0.649 |
| BLIP-base           | 0.057 | 0.314 |  0.586 | 0.197 |            0.56  |
| BLIP-large          | 0.129 | 0.443 |  0.7   | 0.284 |            0.609 |

The Qwen paragraph retrieves better than short captions or keywords alone; an untrained average of the levels does not clearly beat the paragraph. Differences are a few images out of 70, so this is suggestive, not conclusive.

![hierarchy](outputs/fig_hierarchy.png)

### Failure cases

![failures](outputs/fig_failure_cases.png)

`building_03` is an architect's rendering (not a photo), `cafe_02` is a close-up of a coffee machine, and `supermarket_04` is an indoor buffet, so the router was unsure on all three.

## Limitations

- Small dataset (100 images); wide uncertainty on every comparison.
- RSICD-BLIP is a third-party checkpoint.
- Keyword hit is a rough lexical check; search relevance classes were chosen by hand.
- Similarity scores measure image-text alignment, not truth. Qwen paragraphs can contain invented details, and keyword verification removes few of them.
- Hierarchy fusion is an untrained average; no adapter, cross-attention or learned fusion was implemented.
- Retrieval by own caption is an instance-level test among visually similar images, so absolute R@1 is low.

## TODO before submission

- [ ] Run D4b with verified reference captions and add BLEU, ROUGE-L, CIDEr here.
- [ ] Run D5 (hallucination check on 10 paragraphs) and add the rate here.
- [ ] Run C3b (search over the 30 normal images) and add the table here.
- [ ] Add a screenshot of the Gradio demo (D7).
