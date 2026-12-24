import os
import json
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

# ================= 設定區 =================
TEST_IMAGE_PATH = "baseline_route/test_images/test_m8_6.jpeg"  # 要測試的照片路徑（每次改這裡）
VEC_PATH = "baseline_route/features.npy"
META_PATH = "baseline_route/metadata.json"

HIGH_TH = 0.75   # 高置信度門檻
MID_TH = 0.55    # 模糊區間門檻（低於此值視為低置信度）
# ==========================================

# 1. 載入特徵庫
features = np.load(VEC_PATH)
with open(META_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

# 2. 載入 DINOv2 模型
MODEL_NAME = "facebook/dinov2-base"
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"使用裝置: {device}，正在載入 {MODEL_NAME}...")
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(device)
model.eval()

# 3. 轉換測試照片並計算 Cosine Similarity
image = Image.open(TEST_IMAGE_PATH).convert("RGB")
inputs = processor(images=image, return_tensors="pt").to(device)
with torch.no_grad():
    outputs = model(**inputs)
    query_vec = outputs.last_hidden_state[:, 0, :].squeeze(0).cpu().numpy()
query_vec = query_vec / np.linalg.norm(query_vec)

scores = features @ query_vec
top5_idx = np.argsort(scores)[::-1][:5]

# 4. 印出 Top 5 結果與判斷狀態
print(f"\n=== 測試照片：{TEST_IMAGE_PATH} ===")
for rank, idx in enumerate(top5_idx, start=1):
    info = metadata[idx]
    print(f"  Top {rank}: {info['node_id']}/{info['filename']}  ->  相似度: {scores[idx]:.4f}")

best_idx = top5_idx[0]
best_node = metadata[best_idx]["node_id"]
best_score = float(scores[best_idx])

if best_score >= HIGH_TH:
    status = "高置信度（確認起點位置）"
elif best_score >= MID_TH:
    status = "模糊區間（進行二元驗證）"
else:
    status = "低置信度（無法識別）"

print(f"\n判斷：{status} -> {best_node} ({best_score:.4f})")