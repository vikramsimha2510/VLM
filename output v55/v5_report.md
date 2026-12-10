# NITPY_clean_v5: grounding + hallucination evaluation

## Architecture
```mermaid
flowchart TD
  A[Input image] --> B[CLIP router]
  B -->|normal| C[BLIP-large caption]
  B -->|satellite| D[RSICD-BLIP + Qwen2-VL paragraph]
  C --> E[Object, attribute and relation extraction]
  D --> E
  E --> F[Grounding DINO: box per object class]
  F --> G[Qwen3-VL judge: image + caption + DINO evidence, strict JSON]
  G --> H[Refinement: remove / soften / keep]
  H --> I[Final structured output]
  I --> J[CLIP / RemoteCLIP retrieval and evaluation]
```

## Settings (reproducibility)
```json
{
 "notebook": "NITPY_clean_v5",
 "images": 45,
 "sample_seed": 7,
 "n_satellite": 25,
 "n_normal": 20,
 "caption_source": {
  "satellite": "paragraph",
  "normal": "BLIP-large"
 },
 "grounding_dino": {
  "model": "IDEA-Research/grounding-dino-base",
  "score_threshold": 0.3,
  "tiles": true,
  "nms_iou": 0.5
 },
 "judge": {
  "model": "Qwen/Qwen3-VL-4B-Instruct",
  "mode": "fp16",
  "do_sample": false,
  "max_new_tokens": 700,
  "max_image_side": 768,
  "uses_dino_evidence": true,
  "prompt_sha1": "5f65bfc8d3"
 },
 "refinement": {
  "mode": "deterministic",
  "qualify_prefix": "Possibly, "
 },
 "versions": {
  "torch": "2.14.1+cu130",
  "transformers": "4.57.3",
  "open_clip_torch": "4.3.0",
  "bitsandbytes": "0.50.2",
  "numpy": "2.4.6",
  "pandas": "2.2.3"
 },
 "python": "3.13.18",
 "gpu": "Tesla T4"
}
```

## Automatic measurements (45 images)
|                                                                   |   value |
|:------------------------------------------------------------------|--------:|
| images                                                            | 45      |
| grounded_object_ratio                                             |  0.939  |
| ungrounded_claim_ratio (unverified, NOT proven hallucinated)      |  0.061  |
| grounded_object_ratio@0.30 (saved boxes only)                     |  0.939  |
| grounded_object_ratio@0.40 (saved boxes only)                     |  0.765  |
| grounded_object_ratio@0.50 (saved boxes only)                     |  0.455  |
| relations_found                                                   | 16      |
| relations_supported                                               | 13      |
| relations_inconsistent                                            |  0      |
| relations_unverifiable                                            |  3      |
| judge_valid_json_rate                                             |  1      |
| judge_flagged_caption_rate (judge opinion, not ground truth)      |  0.244  |
| captions_changed_by_refinement                                    | 11      |
| mean_word_retention                                               |  1.011  |
| mean_text_cosine_original_vs_refined (first 77 CLIP tokens)       |  0.996  |
| image_text_score_original (CLIP/RemoteCLIP, similarity not truth) |  0.272  |
| image_text_score_refined                                          |  0.2723 |
| new_objects_added_by_judge_correction                             |  2      |
| mean_dino_seconds_per_image                                       |  7.58   |
| mean_judge_seconds_per_image                                      | 15.58   |
| peak_gpu_gb_dino (raw, includes models already loaded)            | 10.09   |
| peak_gpu_gb_judge (raw, includes models already loaded)           | 10.378  |
| resident_before_gb_dino                                           |  8.301  |
| resident_before_gb_judge                                          |  1.316  |
| gpu_added_gb_dino (peak minus resident before load)               |  1.789  |
| gpu_added_gb_judge (peak minus resident before load)              |  9.062  |
| retrieval_original_R@1 (n=25 queries, gallery 70)                 |  0.2    |
| retrieval_original_R@5 (n=25 queries, gallery 70)                 |  0.48   |
| retrieval_original_MRR (n=25 queries, gallery 70)                 |  0.333  |
| retrieval_refined_R@1 (n=25 queries, gallery 70)                  |  0.16   |
| retrieval_refined_R@5 (n=25 queries, gallery 70)                  |  0.52   |
| retrieval_refined_MRR (n=25 queries, gallery 70)                  |  0.319  |

## V4 vs V5
| Metric                                                                           | Existing V4                                                                  | Proposed V5                                      | Note                                                                            |
|:---------------------------------------------------------------------------------|:-----------------------------------------------------------------------------|:-------------------------------------------------|:--------------------------------------------------------------------------------|
| Caption quality: image-text score of the checked caption (similarity, not truth) | 0.272                                                                        | 0.2723                                           | same images, same scorer                                                        |
| Grounding performance (precision / recall vs manual labels)                      | 0.477 of paragraph keywords found (C2c, grounding-dino-tiny, other protocol) | NOT MEASURED                                     | V4 number is a different protocol: do not compare directly                      |
| Grounded object ratio                                                            | NOT MEASURED (V4 saved no boxes)                                             | 0.939                                            | unverified is not hallucinated                                                  |
| Hallucination rate (manual)                                                      | NOT MEASURED                                                                 | NOT MEASURED                                     | needs your labels in v5_manual_captions.csv                                     |
| Hallucination detection F1 (judge vs manual)                                     | no judge in V4                                                               | NOT MEASURED                                     |                                                                                 |
| Object verification                                                              | keyword check by RemoteCLIP only                                             | 124/132 classes grounded by Grounding DINO       | automatic                                                                       |
| Spatial relationship accuracy                                                    | no relation module in V4                                                     | NOT MEASURED                                     | 16 relations found; geometry check only                                         |
| Retrieval R@1 (satellite, refined vs original text)                              | 0.2                                                                          | 0.16                                             | V5 text is the refined caption                                                  |
| Processing time per image (added by V5)                                          | V4 end-to-end not recorded                                                   | 7.58 s DINO + 15.58 s judge                      | measured on this machine, GPU type matters                                      |
| GPU memory (GB)                                                                  | NOT MEASURED (C1 prints it at runtime only)                                  | DINO +1.789 | judge +9.062 (added by the module) | peak minus models already on the GPU; raw peaks are in v5_automatic_metrics.csv |

## What is measured and what is not
- Measured automatically: grounding counts, relation geometry, judge JSON validity, caption changes, similarity, retrieval, time, GPU memory.
- NOT MEASURED until manual labels are filled in: grounding precision/recall, hallucination detection F1, hallucination rate before/after, relation accuracy.

## Limitations
- Grounding DINO was trained on ordinary photos and misses real objects in dense aerial images, so "unverified" is not "hallucinated".
- The judge is a small Qwen3-VL model. It can miss real errors and flag correct statements, and its confidence is not ground truth.
- Relations are found by rules and checked with box geometry only; large land-cover boxes make "adjacent" trivially true.
- About 45 images is a pilot sample: differences are indicative, not statistically established.
- The V4 vs V5 caption-score comparison measures image-text similarity, not factual correctness.
