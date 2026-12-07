# NITPY_clean_v5: grounding + hallucination evaluation

## Status (read this first)
| Stage | Status |
|---|---|
| 1 Repository audit | done (V3/V4 + branches `yogesh`, `yogarajan`, `grounding-dino` inspected) |
| 2 Model selection | done: Grounding DINO base (`IDEA-Research/grounding-dino-base`), Qwen3-VL 4B (Colab) / 2B 4-bit (4 GB GPU). Qwen3 text-only models cannot see images |
| 3 Integration design | done: V5 is Section E of a new notebook; V3/V4 untouched |
| 4 to 7 Modules A, B, C + evaluation code | written. The logic has 27 built-in checks (cell E4t: JSON parsing/validation, geometry, extraction, refinement rules) and every cell ran end to end with MOCKED models, including the ablation, the label-based metrics and the analysis. **Not yet run with the real Grounding DINO and Qwen3-VL** |
| 8 Experiment on 40-50 images | **not run yet.** No V5 result in this repo is real until you run E2 and E3 |
| 9 Documentation | this file |

## Architecture
```mermaid
flowchart TD
  A[Input image] --> B[CLIP router]
  B -->|normal| C[BLIP-large caption]
  B -->|satellite| D[RSICD-BLIP + Qwen2-VL paragraph]
  C --> E[E1 object, attribute and relation extraction]
  D --> E
  E --> F[E2 Grounding DINO: boxes per object class]
  F --> G[E3 Qwen3-VL judge: image + caption + DINO evidence, strict JSON]
  G --> H[E4 refinement: remove / soften / keep]
  H --> I[Final structured output]
  I --> J[E5 to E8 evaluation, V4 vs V5, report]
```

## Modules
- **E1 extraction (rules, CPU).** Vocabulary of 30 classes (aerial + street), attributes (colour/size/state), spatial relations (adjacent, near, inside, surrounded_by, left/right, above/below, in front of/behind). Negated mentions ("no visible vehicles") are skipped. Limit: only vocabulary classes are found.
- **E2 Module A, Grounding DINO.** One prompt per class, 4 zoomed tiles for small objects, NMS against duplicates, boxes and scores saved. No box = `unverified`, never `hallucinated`. Relations are checked with box geometry (`supported`, `inconsistent`, `unverifiable`).
- **E3 Module B, Qwen3-VL judge.** Receives image, caption, objects and DINO evidence. Must return JSON with `hallucination_detected`, `hallucination_categories`, `unsupported_claims`, `evidence`, `verified_claims`, `confidence`, `corrected_caption`. The schema is validated, a malformed answer gets one repair retry then is recorded as failed, and a claim that does not quote the caption is dropped.
- **E4 Module C, refinement.** Sentence removed only if judge and detector both flag it; judge-only flag is softened ("Possibly, ..."); detector-only flag is kept; never empty; never adds words. `REFINE_MODE = "judge_checked"` can use the judge's corrected caption if it adds no new object.
- **E5 to E8.** Automatic metrics, manual-label templates (grounding precision/recall, judge P/R/F1, hallucination rate before/after, relation accuracy), V4 vs V5 table with `NOT MEASURED` wherever there is no number, qualitative figures, `v5_report.md`.

## Extra cells added for detail
- **E4t self-test**: 27 PASS/FAIL checks, no model, 2 seconds.
- **E4b single-image test**: all modules on one image with any caption (your own too). `E_DEFINE_ONLY = True` lets you test before the full batch.
- **E3b ablation (optional)**: the same judge without the detector evidence; reports flag rates, agreement and Cohen's kappa. Tells you whether the detector actually helps the judge.
- **E5a annotation sheet + E5b upload**: images with caption, objects and judge claims side by side, for fast manual labelling.
- **E5 intervals**: 95% bootstrap intervals for grounding precision/recall, judge F1, hallucination rates and the paired before/after reduction, with a plain verdict (interval excludes 0 or not).
- **E5c analysis**: per-class detection rate, breakdown by branch and dataset class, threshold sensitivity, judge-vs-detector agreement (kappa), `deterministic` vs `judge_checked` refinement, relation type vs geometry verdict, judge failures.

## Files
- New: `NITPY_clean_v5.ipynb`, `NITPY_v5_README.md`.
- Created by running E: `outputs/v5_results.csv/.json`, `v5_objects.csv`, `v5_relations.csv`, `v5_comparison.csv`, `v5_automatic_metrics.csv`, `v5_settings.json`, `v5_report.md`, `v5_manual_*_template.csv`.
- Unchanged: `NITPY_clean_v3.ipynb`, `NITPY_clean_v4.ipynb` and all V4 outputs.

## Run: Google Colab (recommended, T4)
1. Upload `NITPY_clean_v5.ipynb`, set GPU runtime. Make sure the V4 caches `c1_results_v1.jsonl` and `c2_hierarchy_v1.jsonl` are in the Drive cache folder, or that the V4 CSVs are in the repo `v4 outputs/` folder.
2. Run **A0**, restart the session, run **A1, A2, A2b, A3, A5**. Do not run A4 or A6.
3. Run **E0 to E8** one cell at a time (no "Run all").

## Run: local Jupyter (RTX 3050 4 GB)
Same order. E0 picks Qwen3-VL-2B in 4-bit automatically (needs `bitsandbytes`; on Windows use a build that supports it, or use Colab). Grounding DINO base is small. E2 and E3 load one model after another. If memory still fails, set `DINO_ID` to `grounding-dino-tiny`, `DINO_TILES = False`, `JUDGE_MAX_SIDE = 512`.

## Sample output (E1 on real V4 captions, no model run)
```json
{
 "image": "buildings_03.jpg",
 "caption_source": "Qwen2-VL paragraph",
 "original_caption": "The satellite image shows a large, multi-story building with a red roof. The building has several windows and appears to be a commercial or residential structure. There are several cars parked in front of the building, and the street is lined with trees and buildings. The image is slightly blurry, indicating it might be taken from a distance or with a low resolution camera.",
 "objects": [
  "building",
  "car",
  "road",
  "tree",
  "window"
 ],
 "attributes": {
  "building": [
   "red"
  ]
 },
 "relations": [
  "car in_front_of building"
 ],
 "negated_mentions_skipped": 0
}
```
```json
{
 "image": "road_01.jpg",
 "caption_source": "BLIP-large",
 "original_caption": "there is a road closed ahead sign on the side of the road",
 "objects": [
  "road",
  "sign"
 ],
 "attributes": {},
 "relations": [
  "sign adjacent road"
 ],
 "negated_mentions_skipped": 0
}
```

## Limitations
- Grounding DINO misses real objects in dense aerial images (V4's own tiny-model check found only 47 to 51% of keywords), so unverified is not hallucinated.
- A 2B/4B judge can overlook real errors and flag correct sentences. In V4 the Qwen2-VL-2B self-check removed only ~1% of sentences, so the judge must be validated against your manual labels before you claim it works.
- Rule-based extraction misses classes outside the vocabulary and cannot parse complex grammar. Relations are geometric only; large land-cover boxes make "adjacent" trivially true.
- About 45 images is a pilot. Caption "quality" here is image-text similarity, not factual correctness.

## Future improvements
Learned or spaCy-based noun-phrase extraction; compare a 4B and an 8B judge; remote-sensing-specific detectors (e.g. fine-tuned or OWL-style) next to Grounding DINO; official UCM-Captions references; a larger manually labelled set.
