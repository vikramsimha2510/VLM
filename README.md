# NITPY: urban image captioning with grounding and hallucination checking

NITPY takes an urban image, decides whether it is a **normal** (street-level) photo or a **satellite** image, captions it with a suitable model, tags satellite land use, supports text-to-image search, and (V5) **checks the caption against the image**: it finds the objects and relations the caption claims, looks for them with Grounding DINO, asks a Qwen3-VL judge to review the caption, and returns a refined caption. **All models are pretrained and used as released; nothing was trained or fine-tuned.**

> **Status:** V4 results are complete (below). V5 has been run end to end on Colab with the real models on a 45-image pilot, but the **manual labels are not filled in yet**, so V5's grounding precision, judge accuracy and hallucination reduction are **not measured**. Nothing here claims that V5 reduces hallucination.

## Versions

| Notebook | What it adds |
|---|---|
| `NITPY_clean_v2.ipynb`, `NITPY_clean_v3.ipynb` | Earlier versions, kept for reproducibility. |
| `NITPY_clean_v4.ipynb` | Router, captions, RemoteCLIP tags and search, Qwen2-VL hierarchy, stricter keywords (C2b), DINO keyword check (C2c), training-free hallucination mitigation (C5, C5b). |
| `NITPY_clean_v5.ipynb` | Section E: object and relation extraction, Grounding DINO grounding, Qwen3-VL judge, caption refinement, evaluation tools, V4 vs V5 table. Section F: LoRA dual adapters (trained part). V3 and V4 are unchanged. |

## Pipeline

```mermaid
flowchart TD
  A[Input image] --> B[CLIP zero-shot router]
  B -->|normal| C[BLIP-base / BLIP-large captions] --> D[CLIP image-text matching]
  B -->|satellite| E[RSICD-BLIP + BLIP captions]
  E --> F[RemoteCLIP: land-use tags, matching, text search]
  E --> G[Qwen2-VL-2B: paragraph, sentences, keywords]
  C --> H[V5: object, attribute and relation extraction]
  G --> H
  H --> I[Grounding DINO: boxes per object class]
  I --> J[Qwen3-VL judge: image + caption + detector evidence, strict JSON]
  J --> K[Refinement: remove / soften / keep]
  K --> L[Final structured output + evaluation]
```

## Models

| Stage | Model |
|---|---|
| Router, normal matching | OpenAI CLIP ViT-B/32 (QuickGELU) via open_clip |
| Normal captions | Salesforce/blip-image-captioning-base and -large |
| Satellite captions | Gurveer05/blip-image-captioning-base-rscid-finetuned (third-party BLIP-base fine-tuned on RSICD) |
| Satellite tags, matching, search | RemoteCLIP ViT-B/32 (chendelong/RemoteCLIP) |
| Hierarchical description (V4) | Qwen/Qwen2-VL-2B-Instruct |
| Object grounding (V5) | IDEA-Research/grounding-dino-base (tiny is used in the V4 keyword check C2c) |
| Hallucination judge (V5) | Qwen/Qwen3-VL-4B-Instruct (fp16, 15 GB GPU); Qwen3-VL-2B-Instruct in 4-bit for a 4 GB GPU. Plain Qwen3 text models cannot see images and are not used. |
| Caption agreement | sentence-transformers/all-MiniLM-L6-v2 |

Check each model card for its license before reuse.

## Dataset (100 images)

- **Satellite, 70:** UC Merced (Hugging Face `blanchon/UC_Merced`), 7 classes x 10: buildings, denseresidential, mediumresidential, freeway, intersection, forest, golfcourse. Built by `dataset.py` (seed 42).
- **Normal urban, 30:** Places365 validation images, 6 groups x 5: cars, road, building, house, supermarket, cafe. Built by `normal.py` (seed 42); `DATASETS/Normal_Urban/labels_normal.csv` keeps both the group and the original Places365 class.

## Repository layout

- `NITPY_clean_v2.ipynb` to `NITPY_clean_v5.ipynb`: notebooks (A setup, B one image, C experiments, D results and demo, E V5).
- `dataset.py`, `normal.py`: dataset builders. `run.py`: early router baseline.
- `DATASETS/`: images and labels. `outputs/`: figures. `v4 outputs/` and the CSVs in the root: V4 result tables. `v5 outputs/` (created by running E8): V5 result files.

## How to run

### V4 (Colab T4 or Kaggle)
1. Open `NITPY_clean_v4.ipynb`. Do **not** use "Run all".
2. Run A1 to A6 once, then C1 (all 100 images), C2 (all 70 satellite images) and C3. C1 and C2 save progress and resume after a disconnect. Models need about 5 GB of GPU memory without Qwen and 8 to 9 GB with it.
3. Run the D cells for metrics, figures and the demo (D7).

### V5 (Colab T4/L4 or similar, about 15 GB GPU for the 4B judge)
1. Open `NITPY_clean_v5.ipynb` in a **fresh session**. Run **A0** (pins `transformers==4.57.3`, `huggingface-hub==0.36.2`, `datasets==4.8.5`, plus `accelerate` and `bitsandbytes`), then **restart the runtime**. pip prints dependency-conflict warnings about gradio, diffusers and gcsfs; they are harmless because V5 does not use them. Do not rerun A0 after the restart.
2. Run **A1, A2, A2b, A3, A5**. Skip A4 and A6: V5 reads the cached V4 captions (`c1_results_v1.jsonl`, `c2_hierarchy_v1.jsonl` in the cache folder, or the V4 CSVs in `v4 outputs/`).
3. Cheap first test: in E0 set `E_DEFINE_ONLY = True`, run E0 to E4 and E4t, then E4b on one image. When it works, set it back to `False`.
4. Full run: E0, E1, E2 (Grounding DINO), E3 (Qwen3-VL judge), E4, E4t, E5. Then label with E5a and E5b, rerun E5, then E5c, E6, E7, E8.
5. Use a fresh session so the GPU-memory numbers are not polluted by models still loaded from V4.
6. Local RTX 3050 (4 GB): E0 picks Qwen3-VL-2B in 4-bit automatically (needs `bitsandbytes`); if memory still fails use `grounding-dino-tiny`, `DINO_TILES = False` and `JUDGE_MAX_SIDE = 512`.

## Results: V4 baseline (100 images)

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

## Results: V5 pilot (45 images, Colab, real models)

Grounding DINO base (score threshold 0.30, zoomed tiles) and Qwen3-VL-4B-Instruct (fp16, deterministic decoding). Sample: 25 satellite and 20 normal images spread over all dataset classes. The checked caption is the Qwen2-VL paragraph (satellite) or the BLIP-large caption (normal). **No manual labels yet.**

| Measurement | Value |
|---|---|
| Object classes extracted from captions | 132 (97 satellite, 35 normal) |
| Grounded by Grounding DINO (score >= 0.30) | 124 (93.9%) |
| Unverified (no box; **not** the same as hallucinated) | 8 (6.1%) |
| Relations found / supported / inconsistent / unverifiable | 16 / 13 / 0 / 3 |
| Judge JSON valid on the first or second attempt | 45 of 45 |
| Captions flagged by the judge (its opinion, not ground truth) | 9 of 45 (20%): satellite 28%, normal 10% |
| Captions changed by refinement | 9 |
| Image-text score, original vs refined (similarity, not truth) | 0.2720 vs 0.2724 |
| Satellite retrieval, original vs refined (25 queries, 70 images): R@1 / R@5 / MRR | 0.200 / 0.480 / 0.333 vs 0.200 / 0.520 / 0.339 |
| Time per image: detector / judge | 5.8 s / 15.2 s |
| Judge GPU memory (4B fp16) | about 10.4 GB peak |

Not measured yet (needs the manual label files from E5): grounding precision and recall, judge precision, recall and F1, hallucination rate before and after refinement, relation-check accuracy.

### What the pilot shows, and what it does not

- **"94% grounded" depends on a low threshold.** Grounded ratio by box-score threshold (normal / satellite): 0.30: 0.94 / 0.94, 0.40: 0.89 / 0.72, 0.50: 0.63 / 0.39, 0.60: 0.31 / 0.18. Grounding DINO often boxes a phrase even when it is absent, so a box is weak evidence until precision is measured with labels.
- **The detector and the judge barely agree.** Over 110 sentences that mention an object, Cohen's kappa is -0.09 and only 1 sentence was flagged by both. The rule "remove only if both flag" therefore almost never fires; most changes come from the judge alone ("Possibly, ...").
- **Real detector misses exist.** In `intersection_06` the object "road" has no box although the image is a road intersection. Seven captions have a detector-unverified object that the judge considers visible.
- **A possibly wrong edit.** In `denseresidential_06` a sentence about trees was removed (detector and judge both flagged it) although trees appear to be visible, and three other sentences were softened. This needs a manual label to settle.
- **The relation check never contradicted a relation** (0 inconsistent), so its power is untested.
- **GPU numbers from the first Colab run are polluted** because the V4 models were still loaded; the current notebook stores the memory already on the GPU and reports the memory each module adds.

### Additional V4 results (Colab)

- **Stricter keywords (C2b, rerun with the fixed code):** as search queries, `strict` keywords (4.03 per image, no empty lists) reach R@1 0.143, R@5 0.471 and MRR 0.293, against R@1 0.086, R@5 0.357 and MRR 0.232 for all raw keywords (7.39 per image); same-class precision@5 0.70 vs 0.48; keyword hit 1.0 for all three. With 70 queries these differences are small (R@1 is 10 vs 6 images), so call them indicative.
- **DINO keyword check (C2c, tiny model, whole-word matching, boxes saved):** the share of paragraph keywords found is 0.477 (raw), 0.516 (median-verified), 0.553 (strict). The boxes are saved in `dino_keyword_boxes.json`: 227 boxes in 69 images, mean score 0.39 and only 10% at 0.50 or higher, mostly for car, house and tree. A miss is inconclusive on satellite images.
- **Training-free mitigation (C5):** Qwen self-verification removed about 1% of sentences (4.09 to 4.04 per paragraph), so it does not help. A tag-grounded prompt lowered paragraph retrieval R@1 from 0.214 to 0.157. The blind manual hallucination check (C5b) has not been filled in.

## V5 section F: LoRA dual adapters (code written, not yet run)

One frozen **BLIP-base** plus **two small LoRA adapters**: a satellite adapter trained on RSICD captions (`arampacha/rsicd`) and a normal adapter trained on Flickr8k captions (`jxie/flickr8k`). The CLIP router from V4 switches the adapter per image. LoRA (r = 16, alpha = 32) is applied only to the text decoder's attention layers; the base model is never changed.

- **Question:** do captions from the adapters contain fewer statements that are not in the image than captions from plain BLIP-base, on the 100 test images that are never used for training?
- **Safeguards:** training images that are near-copies of a test image (CLIP cosine >= 0.97) are removed (F2); the validation loss before and after training is printed (F3); caption length is reported next to every metric, because shorter captions have fewer chances to be wrong (F4).
- **Evaluation:** match score, keyword hit, caption length and satellite retrieval with 95% bootstrap intervals (F4); the V5 checker on 30 images for both caption sets (F5, the judge's opinion only); and a **blind manual check** of 30 images, 60 captions in random order (F6), which is the real answer.
- **Run:** after A0 (now installs `peft`) and A1, A2, A2b, A3, A5, run F0, F0t, then a quick test with `SMOKE = True` (F1 to F4), then the real run. Training takes about 5 to 15 minutes per adapter on a T4.
- **Honest notes:** RSICD-BLIP, used in V4, is already a BLIP-base fine-tuned on RSICD by someone else, so the satellite adapter repeats that idea; the new parts are the dual-adapter design with routing and the evaluation. Flickr8k shows mostly people and animals while the normal test images are street scenes, so the normal adapter may not help. No result from this section exists yet; do not report any until F4 and F6 have been run.

## Limitations

- Small dataset (100 images; 45 for the V5 pilot); wide uncertainty on every comparison.
- RSICD-BLIP is a third-party checkpoint.
- Keyword hit is a rough lexical check; search relevance classes were chosen by hand.
- Similarity scores measure image-text alignment, not truth. Qwen paragraphs can contain invented details, and keyword verification removes few of them.
- V5 object extraction is rule based and only knows a vocabulary of 30 classes; relations are checked by box geometry only, and large land-cover boxes make "adjacent" trivially true.
- Grounding DINO was trained on ordinary photos: a missing box is not proof of absence, and a box at a low score is weak evidence.
- The judge is a 2B to 4B model; its confidence is not ground truth, and its agreement with the detector is currently near chance.
- Hierarchy fusion is an untrained average. The LoRA adapters (section F) are trained only for BLIP-base captioning; they do not change the hierarchy fusion, the detector or the judge.
- Retrieval by own caption is an instance-level test among visually similar images, so absolute R@1 is low.

## TODO before submission

- [ ] Run section F: `SMOKE = True` first, then F1 to F4, then the blind check F6 (and F5 if time allows); add the numbers here.
- [ ] Fill the three V5 manual label files (E5a to E5b) and rerun E5, E6: grounding precision and recall, judge F1, hallucination rate before and after, each with 95% intervals.
- [ ] Rerun E2 and E3 in a fresh session for clean GPU-memory numbers.
- [ ] Try `SOFTEN_JUDGE_ONLY = False` and a stricter `DINO_THR` and compare in E5c.
- [ ] Run D4b with verified reference captions (BLEU, ROUGE-L, CIDEr) and D5 (hallucination check) and add them here.
- [ ] Add a screenshot of the demo (D7) and commit `v5 outputs/` (E8).
