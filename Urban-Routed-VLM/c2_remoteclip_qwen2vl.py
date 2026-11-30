import os
import re
import argparse
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image

import nltk
import torch
import open_clip
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import peft.import_utils
import peft.tuners.lora.torchao
peft.import_utils.is_torchao_available = lambda: False
peft.tuners.lora.torchao.is_torchao_available = lambda: False

import evaluate
from pycocoevalcap.cider.cider import Cider
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

for pkg in ["wordnet", "punkt", "punkt_tab", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

CLASS_DESCRIPTIONS = {
    "building": "a multi-story urban commercial or residential building viewed from street level",
    "cafe": "a street-side urban cafe storefront with outdoor seating and pedestrian walkway",
    "cars": "motor vehicles driving and parked along a paved city street",
    "house": "a residential house with exterior walls, windows, and neighborhood surroundings",
    "road": "a paved urban roadway with lane markings, sidewalks, and roadside infrastructure",
    "supermarket": "a retail supermarket storefront and commercial parking area in an urban district",
    "buildings": "a top-down satellite view of large urban buildings with flat roofs and surrounding roads",
    "denseresidential": "a top-down aerial view of a dense residential neighborhood with closely packed houses and narrow streets",
    "forest": "an aerial remote sensing view of dense green tree canopy and urban woodland cover",
    "freeway": "a top-down satellite view of a multi-lane highway freeway with vehicles and parallel roadways",
    "golfcourse": "an aerial remote sensing view of manicured green fairways, sand bunkers, and pathways in a golf course",
    "intersection": "a top-down satellite view of a paved urban road intersection with crosswalks and traffic lanes",
    "mediumresidential": "an aerial remote sensing view of medium-density suburban houses arranged along residential streets with trees",
}


def build_dataset_index(dataset_root: str) -> pd.DataFrame:
    normal_csv_path = os.path.join(dataset_root, "Normal_Urban", "labels_normal.csv")
    normal_meta = {}
    if os.path.exists(normal_csv_path):
        df_norm = pd.read_csv(normal_csv_path)
        text_cols = [c for c in df_norm.columns if c.lower() not in ("filename", "file", "image", "image_name", "path")]
        file_col = [c for c in df_norm.columns if c.lower() in ("filename", "file", "image", "image_name", "path")]
        if file_col and text_cols:
            for _, r in df_norm.iterrows():
                normal_meta[os.path.basename(str(r[file_col[0]]))] = str(r[text_cols[0]])

    records = []
    for domain in ["Normal_Urban", "Satellite"]:
        domain_dir = os.path.join(dataset_root, domain)
        for fname in sorted(os.listdir(domain_dir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".tif")):
                continue
            fpath = os.path.join(domain_dir, fname)
            raw_cls = re.sub(r"_\d+$", "", os.path.splitext(fname)[0]).lower()
            base_desc = normal_meta.get(fname, CLASS_DESCRIPTIONS.get(raw_cls, f"an urban scene of {raw_cls}"))
            prefix = "Street-level urban view:" if domain == "Normal_Urban" else "Satellite remote sensing view:"
            records.append({
                "image_path": fpath,
                "file_name": fname,
                "domain": domain,
                "fine_class": raw_cls,
                "stratify_key": f"{domain}_{raw_cls}",
                "caption": f"{prefix} {base_desc}.",
            })
    return pd.DataFrame(records)


def build_prompt_text(domain_label: str) -> str:
    if domain_label == "Normal_Urban":
        return "Describe this street-level urban photograph in one concise sentence starting with 'Street-level urban view:'."
    return "Describe this top-down satellite remote sensing image in one concise sentence starting with 'Satellite remote sensing view:'."


def main(data_dir: str, output_dir: str, epochs: int = 10, grad_accum: int = 4, lr: float = 2e-4):
    os.makedirs(output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = build_dataset_index(data_dir)
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=df["stratify_key"])
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Stage 1: RemoteCLIP ViT-L-14 Domain Router
    rclip_ckpt_path = hf_hub_download("chendelong/RemoteCLIP", "RemoteCLIP-ViT-L-14.pt")
    rclip_model, _, rclip_preprocess = open_clip.create_model_and_transforms("ViT-L-14")
    rclip_tokenizer = open_clip.get_tokenizer("ViT-L-14")
    rclip_model.load_state_dict(torch.load(rclip_ckpt_path, map_location="cpu"))
    rclip_model = rclip_model.to(device).eval()

    domain_prompts = [
        "a ground-level street view photograph of an urban building, road, car, house, cafe, or supermarket",
        "a top-down bird's-eye satellite or aerial remote sensing image of land use, rooftops, roads, or forest",
    ]
    domain_labels = ["Normal_Urban", "Satellite"]
    text_tokens = rclip_tokenizer(domain_prompts).to(device)

    pred_domains, confidences = [], []
    with torch.no_grad(), torch.cuda.amp.autocast():
        text_features = rclip_model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        for _, row in df.iterrows():
            img = rclip_preprocess(Image.open(row["image_path"]).convert("RGB")).unsqueeze(0).to(device)
            img_features = rclip_model.encode_image(img)
            img_features /= img_features.norm(dim=-1, keepdim=True)
            probs = (100.0 * img_features @ text_features.T).softmax(dim=-1).cpu().numpy()[0]
            pred_idx = int(np.argmax(probs))
            pred_domains.append(domain_labels[pred_idx])
            confidences.append(float(probs[pred_idx]))

    df["rclip_pred_domain"] = pred_domains
    df["rclip_confidence"] = confidences
    df["router_correct"] = df["domain"] == df["rclip_pred_domain"]
    df.to_csv(os.path.join(output_dir, "c2_router_results.csv"), index=False)
    df[~df["router_correct"]].to_csv(os.path.join(output_dir, "c2_router_misclassified.csv"), index=False)

    acc = accuracy_score(df["domain"], df["rclip_pred_domain"])
    print(f"RemoteCLIP Router Accuracy: {acc * 100:.2f}%")
    print(classification_report(df["domain"], df["rclip_pred_domain"]))

    cm = confusion_matrix(df["domain"], df["rclip_pred_domain"], labels=domain_labels)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=domain_labels, yticklabels=domain_labels)
    plt.xlabel("RemoteCLIP Predicted Domain")
    plt.ylabel("True Domain")
    plt.title(f"RemoteCLIP Router Confusion Matrix (Acc: {acc * 100:.1f}%)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "c2_router_confusion.png"), dpi=200)
    plt.close()

    # Stage 2: Qwen2-VL-2B-Instruct (4-bit NF4 + LoRA)
    qwen_id = "Qwen/Qwen2-VL-2B-Instruct"
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    qwen_processor = AutoProcessor.from_pretrained(
        qwen_id, min_pixels=256 * 28 * 28, max_pixels=384 * 28 * 28
    )
    qwen_model = Qwen2VLForConditionalGeneration.from_pretrained(
        qwen_id, quantization_config=bnb_config, device_map="auto"
    )
    qwen_model = prepare_model_for_kbit_training(qwen_model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    qwen_model = get_peft_model(qwen_model, lora_config)
    qwen_model.print_trainable_parameters()

    train_routed = train_df.merge(df[["image_path", "rclip_pred_domain"]], on="image_path")
    test_routed = test_df.merge(df[["image_path", "rclip_pred_domain"]], on="image_path")

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, qwen_model.parameters()), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    qwen_model.train()
    for epoch in range(epochs):
        shuffled = train_routed.sample(frac=1.0, random_state=42 + epoch).reset_index(drop=True)
        total_loss = 0.0
        optimizer.zero_grad()

        for step, row in shuffled.iterrows():
            img = Image.open(row["image_path"]).convert("RGB")
            user_instruction = build_prompt_text(row["rclip_pred_domain"])

            prompt_msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": user_instruction}]}]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": row["caption"]}]}]

            prompt_str = qwen_processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            full_str = qwen_processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

            prompt_len = qwen_processor(text=[prompt_str], images=[img], return_tensors="pt")["input_ids"].shape[1]
            inputs = qwen_processor(text=[full_str], images=[img], return_tensors="pt").to(device)
            labels = inputs["input_ids"].clone()
            labels[:, :prompt_len] = -100

            outputs = qwen_model(**inputs, labels=labels)
            (outputs.loss / grad_accum).backward()
            total_loss += outputs.loss.item()

            if (step + 1) % grad_accum == 0 or (step + 1) == len(shuffled):
                optimizer.step()
                optimizer.zero_grad()

        scheduler.step()
        print(f"Epoch {epoch + 1:02d}/{epochs} | Train Loss: {total_loss / len(shuffled):.4f}")

    # Evaluate on Held-Out Test Set (N=20)
    qwen_model.eval()
    predictions, references, rclip_scores = [], [], []
    with torch.no_grad():
        for _, row in test_routed.iterrows():
            img = Image.open(row["image_path"]).convert("RGB")
            user_instruction = build_prompt_text(row["rclip_pred_domain"])
            messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": user_instruction}]}]
            text_prompt = qwen_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = qwen_processor(text=[text_prompt], images=[img], return_tensors="pt").to(device)

            generated_ids = qwen_model.generate(
                **inputs, max_new_tokens=30, min_new_tokens=8, do_sample=False, repetition_penalty=1.15
            )
            trimmed_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
            gen_text = qwen_processor.batch_decode(trimmed_ids, skip_special_tokens=True)[0].strip()

            predictions.append(gen_text)
            references.append(row["caption"])

            with torch.cuda.amp.autocast():
                rc_img = rclip_preprocess(img).unsqueeze(0).to(device)
                rc_txt = rclip_tokenizer([gen_text]).to(device)
                i_emb = rclip_model.encode_image(rc_img)
                t_emb = rclip_model.encode_text(rc_txt)
                i_emb /= i_emb.norm(dim=-1, keepdim=True)
                t_emb /= t_emb.norm(dim=-1, keepdim=True)
                rclip_scores.append(float((i_emb @ t_emb.T).item() * 100.0))

    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")
    meteor = evaluate.load("meteor")

    b1 = bleu.compute(predictions=predictions, references=[[r] for r in references], max_order=1)["bleu"] * 100
    b4 = bleu.compute(predictions=predictions, references=[[r] for r in references], max_order=4)["bleu"] * 100
    rl = rouge.compute(predictions=predictions, references=references)["rougeL"] * 100
    mt = meteor.compute(predictions=predictions, references=references)["meteor"] * 100
    cider_score, _ = Cider().compute_score(
        {i: [references[i]] for i in range(len(references))},
        {i: [predictions[i]] for i in range(len(predictions))},
    )
    cider_score *= 100
    avg_rclip = float(np.mean(rclip_scores))

    print("\n=== Final Test Set Metrics: Combination C2 (RemoteCLIP Router + Qwen2-VL-2B LoRA) ===")
    print(f"Router Accuracy : {acc * 100:.2f}%")
    print(f"BLEU-1          : {b1:.2f}")
    print(f"BLEU-4          : {b4:.2f}")
    print(f"ROUGE-L         : {rl:.2f}")
    print(f"METEOR          : {mt:.2f}")
    print(f"CIDEr           : {cider_score:.2f}")
    print(f"RemoteCLIPScore : {avg_rclip:.2f}")

    test_routed["generated_caption"] = predictions
    test_routed["remoteclip_score"] = rclip_scores
    test_routed.to_csv(os.path.join(output_dir, "c2_routed_predictions.csv"), index=False)
    qwen_model.save_pretrained(os.path.join(output_dir, "qwen2vl_lora_adapter"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combination C2: RemoteCLIP Router + Qwen2-VL-2B LoRA")
    parser.add_argument("--data_dir", type=str, default="DATASETS", help="Path containing Normal_Urban and Satellite")
    parser.add_argument("--output_dir", type=str, default="outputs_c2", help="Directory for logs and adapters")
    args = parser.parse_args()
    main(args.data_dir, args.output_dir)