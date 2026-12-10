# NITPY results

## Pipeline
```mermaid
flowchart TD
  A[Input image] --> B[CLIP router]
  B -->|normal| C[BLIP-base / BLIP-large captions] --> D[CLIP matching]
  B -->|satellite| E[RSICD-BLIP + BLIP captions] --> F[RemoteCLIP tags, matching, text search]
  E --> G[Qwen2-VL-2B hierarchy: paragraph, sentences, keywords]
```
All models are pretrained and used as released (no training). Qwen2-VL-2B writes the paragraph; sentences and keywords are derived from it, and keywords are verified against the image with RemoteCLIP.

## Dataset
100 images: 30 normal urban (Places365) and 70 satellite (UC Merced, 7 classes).

## Router (image-source classification)
|                       |   router |
|:----------------------|---------:|
| images                |  100     |
| accuracy              |    0.97  |
| precision (satellite) |    0.959 |
| recall (satellite)    |    1     |
| F1 (satellite)        |    0.979 |
| recall (normal)       |    0.9   |
| ROC-AUC               |    1     |

## Land-use tagging (RemoteCLIP, satellite)
|                                 |   precision |   recall |   f1-score |   support |
|:--------------------------------|------------:|---------:|-----------:|----------:|
| buildings                       |       0.909 |    1     |      0.952 |    10     |
| dense residential area          |       0.471 |    0.8   |      0.593 |    10     |
| forest or trees                 |       1     |    1     |      1     |    10     |
| freeway or highway              |       1     |    1     |      1     |    10     |
| golf course or open green space |       1     |    1     |      1     |    10     |
| medium density residential area |       1     |    0.1   |      0.182 |    10     |
| road intersection               |       0.909 |    1     |      0.952 |    10     |
| accuracy                        |       0.843 |    0.843 |      0.843 |     0.843 |
| macro avg                       |       0.898 |    0.843 |      0.811 |    70     |
| weighted avg                    |       0.898 |    0.843 |      0.811 |    70     |

## Captioning (correctly routed images)
|                             |   n |   clip_match |   remoteclip_match |   keyword_hit |   seconds |   win_rate (RemoteCLIP match) |
|:----------------------------|----:|-------------:|-------------------:|--------------:|----------:|------------------------------:|
| ('normal', 'BLIP-base')     |  27 |        0.275 |              0.277 |         0.852 |     0.28  |                         0.481 |
| ('normal', 'BLIP-large')    |  27 |        0.28  |              0.283 |         0.815 |     0.391 |                         0.519 |
| ('satellite', 'BLIP-base')  |  70 |        0.306 |              0.272 |         0.771 |     0.292 |                         0.229 |
| ('satellite', 'BLIP-large') |  70 |        0.304 |              0.277 |         0.829 |     0.391 |                         0.386 |
| ('satellite', 'RSICD-BLIP') |  70 |        0.273 |              0.27  |         0.957 |     0.663 |                         0.386 |

Paired bootstrap:
|    | comparison                             | metric           |   mean diff | 95% CI             | clearly different   |
|---:|:---------------------------------------|:-----------------|------------:|:-------------------|:--------------------|
|  0 | satellite: RSICD-BLIP minus BLIP-large | remoteclip_match |     -0.0073 | [-0.0173, 0.0022]  | False               |
|  1 | satellite: RSICD-BLIP minus BLIP-large | clip_match       |     -0.0315 | [-0.0387, -0.0244] | True                |
|  2 | satellite: RSICD-BLIP minus BLIP-large | keyword_hit      |      0.1286 | [0.0286, 0.2286]   | True                |
|  3 | normal: BLIP-large minus BLIP-base     | remoteclip_match |      0.0054 | [-0.0029, 0.0139]  | False               |
|  4 | normal: BLIP-large minus BLIP-base     | clip_match       |      0.0057 | [-0.0035, 0.0158]  | False               |
|  5 | normal: BLIP-large minus BLIP-base     | keyword_hit      |     -0.037  | [-0.1852, 0.1111]  | False               |

Cross-model agreement:
|    | type      | model pair               |   MiniLM cosine agreement |
|---:|:----------|:-------------------------|--------------------------:|
|  0 | normal    | BLIP-base vs BLIP-large  |                     0.652 |
|  1 | satellite | BLIP-base vs BLIP-large  |                     0.765 |
|  2 | satellite | BLIP-base vs RSICD-BLIP  |                     0.38  |
|  3 | satellite | BLIP-large vs RSICD-BLIP |                     0.433 |

## Text-to-image search (70 satellite images, 8 queries)
| model      |   P@5 |   R@10 |    AP |
|:-----------|------:|-------:|------:|
| CLIP       | 0.95  |  0.631 | 0.877 |
| RemoteCLIP | 0.975 |  0.712 | 0.913 |

## Hierarchical captions: retrieval by level
| query text          |   R@1 |   R@5 |   R@10 |   MRR |   P@5 same class |
|:--------------------|------:|------:|-------:|------:|-----------------:|
| Paragraph           | 0.214 | 0.6   |  0.786 | 0.367 |            0.674 |
| Sentences           | 0.143 | 0.571 |  0.7   | 0.33  |            0.62  |
| Keywords (verified) | 0.071 | 0.443 |  0.643 | 0.248 |            0.569 |
| Hierarchy fusion    | 0.214 | 0.557 |  0.757 | 0.37  |            0.651 |
| RSICD-BLIP          | 0.129 | 0.443 |  0.757 | 0.308 |            0.651 |
| BLIP-base           | 0.057 | 0.314 |  0.586 | 0.197 |            0.56  |
| BLIP-large          | 0.129 | 0.414 |  0.7   | 0.282 |            0.606 |

## Limitations
- Small dataset (100 images); results are indicative, not benchmarks.
- Router task is easy because the two domains differ in viewpoint.
- RSICD-BLIP is a third-party fine-tuned checkpoint, not an official model.
- Keyword hit is a rough check; relevance classes for search queries were chosen by hand.
- Match scores (CLIP / RemoteCLIP cosine) measure image-text similarity, not factual correctness.
- Hierarchical paragraphs can contain invented details; verify with the manual check.

## Text-to-image search on normal images (30 images, 8 queries)
| model      |   P@5 |   R@10 |    AP |
|:-----------|------:|-------:|------:|
| CLIP       | 0.625 |  0.8   | 0.737 |
| RemoteCLIP | 0.575 |  0.725 | 0.646 |

## Keyword filter variants (satellite)
| variant         |   avg #keywords |   empty lists |   keyword hit |   R@1 |   R@5 |   MRR |   P@5 same class |
|:----------------|----------------:|--------------:|--------------:|------:|------:|------:|-----------------:|
| raw             |            7.39 |             0 |             1 | 0.086 | 0.357 | 0.232 |            0.477 |
| median-verified |            6.4  |             0 |             1 | 0.071 | 0.443 | 0.248 |            0.569 |
| strict          |            4.03 |             0 |             1 | 0.143 | 0.471 | 0.293 |            0.7   |

## Grounding DINO check of paragraph keywords
| variant         |   mean |   count |
|:----------------|-------:|--------:|
| median-verified |  0.516 |      69 |
| raw             |  0.477 |      69 |
| strict          |  0.553 |      69 |

## Reference-based caption metrics (hand-written references)
|                             |   n |   BLEU-1 |   BLEU-4 |   ROUGE-L |   CIDEr |   MiniLM sim to reference |
|:----------------------------|----:|---------:|---------:|----------:|--------:|--------------------------:|
| ('normal', 'BLIP-base')     |  10 |    0.181 |    0.057 |     0.298 |   0.522 |                     0.583 |
| ('normal', 'BLIP-large')    |  10 |    0.288 |    0.09  |     0.285 |   0.823 |                     0.628 |
| ('satellite', 'BLIP-base')  |  10 |    0.167 |    0     |     0.199 |   0.343 |                     0.466 |
| ('satellite', 'BLIP-large') |  10 |    0.307 |    0.075 |     0.252 |   0.794 |                     0.502 |
| ('satellite', 'RSICD-BLIP') |  10 |    0.271 |    0     |     0.233 |   0.63  |                     0.554 |

## Manual hallucination check
6 of 10 sampled paragraphs contained an invented detail.

## Reproducibility
```json
{
  "python": "3.13.18",
  "gpu": "Tesla T4",
  "repo_commit": "d549d21",
  "packages": {
    "torch": "2.14.1+cu130",
    "transformers": "4.57.3",
    "open_clip_torch": "4.3.0",
    "sentence-transformers": "5.7.0",
    "scikit-learn": "1.6.1",
    "pandas": "2.2.3",
    "numpy": "2.4.6",
    "pycocoevalcap": "1.2",
    "gradio": "6.33.0"
  },
  "models": {
    "router_and_normal_matching": "OpenAI CLIP ViT-B-32-quickgelu (open_clip, pretrained=openai)",
    "normal_captioners": [
      "Salesforce/blip-image-captioning-base",
      "Salesforce/blip-image-captioning-large"
    ],
    "satellite_captioner": "Gurveer05/blip-image-captioning-base-rscid-finetuned",
    "remoteclip": "chendelong/RemoteCLIP, RemoteCLIP-ViT-B-32.pt",
    "hierarchy_mllm": "Qwen/Qwen2-VL-2B-Instruct",
    "caption_agreement": "sentence-transformers/all-MiniLM-L6-v2"
  },
  "settings": {
    "seeds": {
      "sample_paths": 42,
      "reference_sample": 7,
      "hallucination_sample": 1,
      "bootstrap": 0
    },
    "blip_generation": {
      "max_new_tokens": 40,
      "num_beams": 3
    },
    "qwen_generation": {
      "max_new_tokens": 150,
      "do_sample": false
    },
    "router_prompts": {
      "normal": [
        "a photo taken from the ground level",
        "a street-level photograph of a city",
        "a close-up photo of a shop, car or building",
        "a normal everyday photograph"
      ],
      "satellite": [
        "a satellite image",
        "an aerial view from above",
        "a remote sensing image of a city",
        "a top-down overhead view of buildings and roads"
      ]
    },
    "landuse_tags": [
      "dense residential area",
      "medium density residential area",
      "buildings",
      "commercial buildings",
      "industrial area",
      "freeway or highway",
      "road intersection",
      "forest or trees",
      "golf course or open green space",
      "farmland",
      "water"
    ],
    "qwen_prompt": "Describe this satellite image in 3 to 4 sentences. Mention only what is clearly visible. Do not mention buildings, roads, water or any other feature unless you can actually see it. If the image shows only vegetation or bare ground, say so."
  },
  "dataset": {
    "normal_images": 30,
    "satellite_images": 70
  }
}
```
