import os
import json
import numpy as np
import torch
from PIL import Image, ImageEnhance  # <-- 1. 新增 ImageEnhance
from transformers import AutoImageProcessor, AutoModel

# 1.設定資料夾路徑
IMAGE_ROOT = "baseline_route/localization_images"
OUTPUT_VEC = "baseline_route/features.npy"       # 存放所有一維向量
OUTPUT_META = "baseline_route/metadata.json"     # 存放對應的標籤與檔名

# 只有這些「會見光、受日夜影響」的節點要做暗光模擬
NIGHT_AUG_NODES = {"M8_EXIT"}

def simulate_night(image: Image.Image) -> Image.Image:
    # 降低亮度（模擬夜晚低光）
    img = ImageEnhance.Brightness(image).enhance(0.45)
    # 稍微拉高對比（模擬室內燈光與室外黑暗的反差）
    img = ImageEnhance.Contrast(img).enhance(1.25)
    # 稍微降低飽和度（夜間相機拍出來顏色較淡）
    img = ImageEnhance.Color(img).enhance(0.85)
    return img

# 2.載入 DINOv2 模型（base 版本兼顧準度與速度，輸出一維向量維度為 768）
MODEL_NAME = "facebook/dinov2-base"
device = "mps" if torch.backends.mps.is_available() else "cpu"  # Mac Apple Silicon 加速
print(f"使用裝置: {device}，正在載入 {MODEL_NAME}...")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(device)
model.eval()

def extract_feature(img: Image.Image) -> np.ndarray:
    inputs = processor(images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        # 取出 [CLS] token 作為整張圖的一維向量 (shape: [1, 768])
        vec = outputs.last_hidden_state[:, 0, :].squeeze(0).cpu().numpy()
    # L2 正規化（之後算 Cosine Similarity 直接做內積就好）
    return vec / np.linalg.norm(vec)

vectors = []
metadata = []

# 3.掃描資料夾
for node_id in sorted(os.listdir(IMAGE_ROOT)):
    node_dir = os.path.join(IMAGE_ROOT, node_id)
    if not os.path.isdir(node_dir):
        continue

    for filename in sorted(os.listdir(node_dir)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(node_dir, filename)
        image = Image.open(img_path).convert("RGB")

        # (A) 原本白天／正常光線的圖
        vec = extract_feature(image)
        vectors.append(vec)
        metadata.append({
            "node_id": node_id,
            "filename": filename,
            "aug": "original"
        })
        print(f"已轉換: {node_id}/{filename} (original) -> 向量維度 {vec.shape}")

        # (B) 如果是會受日夜影響的節點，額外抽一次模擬暗光版
        if node_id in NIGHT_AUG_NODES:
            night_image = simulate_night(image)
            night_vec = extract_feature(night_image)
            vectors.append(night_vec)
            metadata.append({
                "node_id": node_id,
                "filename": filename,
                "aug": "night"
            })
            print(f"已轉換: {node_id}/{filename} (night_aug) -> 向量維度 {night_vec.shape}")

# 4.存檔
vectors_np = np.stack(vectors).astype("float32")
np.save(OUTPUT_VEC, vectors_np)
with open(OUTPUT_META, "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

print(f"\n完成！共轉換 {len(vectors)} 筆特徵。")
print(f"特徵矩陣形狀: {vectors_np.shape} (儲存至 {OUTPUT_VEC})")
print(f"對照表儲存至: {OUTPUT_META}")