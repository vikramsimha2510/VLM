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
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import peft.import_utils
import peft.tuners.lora.torchao
peft.import_utils.is_torchao_available = lambda: False
peft.tuners.lora.torchao.is_torchao_available = lambda: False

import evaluate
from pycocoevalcap.cider.cider import Cider
from transformers import (
    CLIPProcessor,
    CLIPModel,
    Blip2Processor,
    Blip2ForConditionalGeneration,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model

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


class FixedRoutedUrbanDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, processor: Blip2Processor, max_length: int = 48):
        self.df = dataframe
        self.processor = processor
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        prompt = (
            "Street-level urban view:"
            if row["clip_pred_domain"] == "Normal_Urban"
            else "Satellite remote sensing view:"
        )
        clean_target = (
            row["caption"]
            .replace("Street-level urban view:", "")
            .replace("Satellite remote sensing view:", "")
            .strip()
        )
        full_text = f"{prompt} {clean_target}"
        prompt_len = len(self.processor.tokenizer(prompt, add_special_tokens=True).input_ids)

        encoding = self.processor(
            images=image,
            text=full_text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoding = {k: v.squeeze(0) for k, v in encoding.items()}
        labels = encoding["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        labels[:prompt_len] = -100
        encoding["labels"] = labels
        return encoding


def main(data_dir: str, output_dir: str, epochs: int = 12, batch_size: int = 4, lr: float = 2e-4):
    os.makedirs(output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = build_dataset_index(data_dir)
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=df["stratify_key"])
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Stage 1: OpenAI CLIP ViT-L/14 Domain Router
    clip_id = "openai/clip-vit-large-patch14"
    clip_processor = CLIPProcessor.from_pretrained(clip_id)
    clip_model = CLIPModel.from_pretrained(clip_id).to(device).eval()

    domain_prompts = [
        "a ground-level street view photograph of an urban building, road, car, house, cafe, or supermarket",
        "a top-down bird's-eye satellite or aerial remote sensing image of land use, rooftops, roads, or forest",
    ]
    domain_labels = ["Normal_Urban", "Satellite"]

    pred_domains, confidences = [], []
    with torch.no_grad():
        for _, row in df.iterrows():
            img = Image.open(row["image_path"]).convert("RGB")
            inputs = clip_processor(text=domain_prompts, images=img, return_tensors="pt", padding=True).to(device)
            probs = clip_model(**inputs).logits_per_image.softmax(dim=1).cpu().numpy()[0]
            pred_idx = int(np.argmax(probs))
            pred_domains.append(domain_labels[pred_idx])
            confidences.append(float(probs[pred_idx]))

    df["clip_pred_domain"] = pred_domains
    df["clip_confidence"] = confidences
    df["router_correct"] = df["domain"] == df["clip_pred_domain"]
    df.to_csv(os.path.join(output_dir, "c1_router_results.csv"), index=False)
    df[~df["router_correct"]].to_csv(os.path.join(output_dir, "c1_router_misclassified.csv"), index=False)

    acc = accuracy_score(df["domain"], df["clip_pred_domain"])
    print(f"CLIP Router Accuracy: {acc * 100:.2f}%")
    print(classification_report(df["domain"], df["clip_pred_domain"]))

    cm = confusion_matrix(df["domain"], df["clip_pred_domain"], labels=domain_labels)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=domain_labels, yticklabels=domain_labels)
    plt.xlabel("CLIP Predicted Domain")
    plt.ylabel("True Domain")
    plt.title(f"CLIP Router Confusion Matrix (Acc: {acc * 100:.1f}%)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "c1_router_confusion.png"), dpi=200)
    plt.close()

    # Stage 2: BLIP-2 OPT-2.7B (4-bit NF4 + Q-Former/Projection/OPT LoRA)
    blip_id = "Salesforce/blip2-opt-2.7b"
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    blip_processor = Blip2Processor.from_pretrained(blip_id)
    blip_model = Blip2ForConditionalGeneration.from_pretrained(
        blip_id, quantization_config=bnb_config, device_map="auto"
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["query", "value", "language_projection", "q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    blip_model = get_peft_model(blip_model, lora_config)
    blip_model.print_trainable_parameters()

    train_routed = train_df.merge(df[["image_path", "clip_pred_domain"]], on="image_path")
    test_routed = test_df.merge(df[["image_path", "clip_pred_domain"]], on="image_path")
    train_loader = DataLoader(FixedRoutedUrbanDataset(train_routed, blip_processor), batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, blip_model.parameters()), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    blip_model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = blip_model(
                pixel_values=batch["pixel_values"].to(device, dtype=torch.float16),
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            outputs.loss.backward()
            optimizer.step()
            total_loss += outputs.loss.item()
        scheduler.step()
        print(f"Epoch {epoch + 1:02d}/{epochs} | Train Loss: {total_loss / len(train_loader):.4f}")

    # Evaluate on Held-Out Test Set (N=20)
    blip_model.eval()
    predictions, references, clip_scores = [], [], []
    with torch.no_grad():
        for _, row in test_routed.iterrows():
            img = Image.open(row["image_path"]).convert("RGB")
            prompt = (
                "Street-level urban view:"
                if row["clip_pred_domain"] == "Normal_Urban"
                else "Satellite remote sensing view:"
            )
            inputs = blip_processor(images=img, text=prompt, return_tensors="pt").to(device, torch.float16)
            generated_ids = blip_model.generate(
                **inputs, max_new_tokens=22, min_new_tokens=8, num_beams=3, repetition_penalty=1.2
            )
            gen_text = blip_processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            if not gen_text.lower().startswith(("street-level", "satellite")):
                gen_text = f"{prompt} {gen_text}"

            predictions.append(gen_text)
            references.append(row["caption"])

            c_in = clip_processor(text=[gen_text], images=img, return_tensors="pt", truncation=True).to(device)
            c_out = clip_model(**c_in)
            img_emb = c_out.image_embeds / c_out.image_embeds.norm(dim=-1, keepdim=True)
            txt_emb = c_out.text_embeds / c_out.text_embeds.norm(dim=-1, keepdim=True)
            clip_scores.append(float((img_emb @ txt_emb.T).item() * 100.0))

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
    avg_clip = float(np.mean(clip_scores))

    print("\n=== Final Test Set Metrics: Combination C1-v2 (CLIP Router + BLIP-2 LoRA) ===")
    print(f"Router Accuracy : {acc * 100:.2f}%")
    print(f"BLEU-1          : {b1:.2f}")
    print(f"BLEU-4          : {b4:.2f}")
    print(f"ROUGE-L         : {rl:.2f}")
    print(f"METEOR          : {mt:.2f}")
    print(f"CIDEr           : {cider_score:.2f}")
    print(f"CLIPScore       : {avg_clip:.2f}")

    test_routed["generated_caption"] = predictions
    test_routed["clip_score"] = clip_scores
    test_routed.to_csv(os.path.join(output_dir, "c1_routed_predictions.csv"), index=False)
    blip_model.save_pretrained(os.path.join(output_dir, "blip2_lora_adapter"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combination C1: CLIP Router + BLIP-2 LoRA")
    parser.add_argument("--data_dir", type=str, default="DATASETS", help="Path containing Normal_Urban and Satellite")
    parser.add_argument("--output_dir", type=str, default="outputs_c1", help="Directory for logs and adapters")
    args = parser.parse_args()
    main(args.data_dir, args.output_dir)