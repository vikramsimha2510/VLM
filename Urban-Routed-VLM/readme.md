# Domain-Routed Urban Vision-Language Captioning

A two-stage perspective-routed image captioning framework separating ground-level urban street photography (`Normal_Urban`) from top-down satellite remote sensing imagery (`Satellite`) under 4-bit NF4 LoRA fine-tuning.

## Benchmark Results (Stratified 80/20 Split, Seed=42)

| Combination | Stage 1 Router | Stage 2 VLM Generator | Router Acc (%) | BLEU-1 | BLEU-4 | ROUGE-L | METEOR | CIDEr | CLIPScore |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1-v1** | OpenAI CLIP ViT-L/14 | BLIP-2 OPT-2.7B (Decoder LoRA, Unmasked) | 97.00 | 2.12 | 0.00 | 22.45 | 13.29 | — | 15.47 |
| **C1-v2** | OpenAI CLIP ViT-L/14 | BLIP-2 OPT-2.7B (Q-Former + Proj + OPT LoRA) | **97.00** | 63.73 | 54.99 | 67.38 | 70.39 | 208.06 | **23.47** |
| **C2** | RemoteCLIP ViT-L-14 | Qwen2-VL-2B-Instruct (LoRA r=16) | 51.00 | **92.94** | **88.32** | **93.03** | **93.56** | **800.82** | 19.86 |

## Usage
```bash
pip install -r requirements.txt
python c1_clip_blip2.py --data_dir path/to/DATASETS --output_dir outputs_c1
python c2_remoteclip_qwen2vl.py --data_dir path/to/DATASETS --output_dir outputs_c2