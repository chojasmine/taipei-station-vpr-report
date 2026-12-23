import os
import json
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

# ================= 設定區 =================
TEST_DIR = "baseline_route/test_images"
VEC_PATH = "baseline_route/features.npy"
META_PATH = "baseline_route/metadata.json"
HTML_REPORT_PATH = "baseline_route/test_report.html"
JSON_HISTORY_PATH = "baseline_route/test_history.json"  # 存放所有歷史測試紀錄

HIGH_TH = 0.75   # 高置信度門檻
MID_TH = 0.55    # 模糊區間門檻（低於此值視為低置信度）

# 這次執行的版本備註（可自由修改，方便對比優化前後！）
# 只有更改這裡，或是加入新照片時，才會追加新紀錄
RUN_NOTE = "v1_原始DINOv2"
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

# 3. 讀取既有的歷史紀錄
history = []
if os.path.exists(JSON_HISTORY_PATH):
    with open(JSON_HISTORY_PATH, "r", encoding="utf-8") as f:
        history = json.load(f)

# 4. 掃描 test_images 資料夾內的所有照片（依放進資料夾的先後順序排列）
image_files = sorted(
    [f for f in os.listdir(TEST_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))],
    key=lambda f: os.path.getmtime(os.path.join(TEST_DIR, f))
)

if not image_files:
    print(f"在 {TEST_DIR} 裡面沒有找到任何照片！")
    exit()

print(f"共找到 {len(image_files)} 張測試照片，開始批次辨識（版本備註：{RUN_NOTE}）...")

new_records = []
for filename in image_files:
    img_path = os.path.join(TEST_DIR, filename)
    image = Image.open(img_path).convert("RGB")

    # 轉成 768 維一維向量並 L2 正規化
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        query_vec = outputs.last_hidden_state[:, 0, :].squeeze(0).cpu().numpy()
    query_vec = query_vec / np.linalg.norm(query_vec)

    # 計算 Cosine Similarity
    scores = features @ query_vec
    top5_idx = np.argsort(scores)[::-1][:5]

    top5_list = []
    for rank, idx in enumerate(top5_idx, start=1):
        info = metadata[idx]
        top5_list.append({
            "rank": rank,
            "node_id": info["node_id"],
            "filename": info["filename"],
            "score": round(float(scores[idx]), 4),
            "rel_path": f"localization_images/{info['node_id']}/{info['filename']}"
        })

    best_node = top5_list[0]["node_id"]
    best_score = top5_list[0]["score"]

    # 判斷狀態
    if best_score >= HIGH_TH:
        status = "高置信度（確認起點位置）"
        badge_color = "#16a34a"
    elif best_score >= MID_TH:
        status = "模糊區間（進行二元驗證）"
        badge_color = "#d97706"
    else:
        status = "低置信度（無法識別）"
        badge_color = "#dc2626"

    record = {
        "test_image": filename,
        "test_rel_path": f"test_images/{filename}",
        "note": RUN_NOTE,
        "best_node": best_node,
        "best_score": best_score,
        "status": status,
        "badge_color": badge_color,
        "top5": top5_list
    }
    new_records.append(record)
    print(f"  - {filename} -> {best_node} ({best_score:.4f}) [{status}]")

# 5. 追加新紀錄（防重複：同一張圖 + 同一個 RUN_NOTE 不重複追加）
existing_keys = {(r["test_image"], r.get("note", "")) for r in history}
next_seq = max((r.get("seq", 0) for r in history), default=0) + 1

added_count = 0
for record in new_records:
    key = (record["test_image"], record["note"])
    if key not in existing_keys:
        record["seq"] = next_seq
        history.append(record)
        next_seq += 1
        added_count += 1

# 依照編號倒序排列（最新編號在最上面）
history.sort(key=lambda x: x.get("seq", 0), reverse=True)

with open(JSON_HISTORY_PATH, "w", encoding="utf-8") as f:
    json.dump(history, f, ensure_ascii=False, indent=2)

# 6. 統計所有歷史紀錄的數據
count_high = sum(1 for r in history if r["best_score"] >= HIGH_TH)
count_mid = sum(1 for r in history if MID_TH <= r["best_score"] < HIGH_TH)
count_low = sum(1 for r in history if r["best_score"] < MID_TH)

# 7. 生成 HTML 報告（不含時間，改以測試順序 #編號 顯示，並含自動儲存備註欄位）
cards_html = ""
for r in history:
    seq_num = r.get("seq", 0)
    memo_key = f"vpr_memo_{seq_num}_{r['test_image']}"
    top5_html = ""
    for t in r["top5"]:
        top5_html += f"""
        <div class="ref-card">
            <img src="{t['rel_path']}" alt="{t['filename']}">
            <div class="ref-info">
                <strong>Top {t['rank']}</strong><br>
                {t['node_id']}<br>
                <span class="score">{t['score']:.4f}</span>
            </div>
        </div>
        """
    note_html = f'<span class="note">{r.get("note", "")}</span>' if r.get("note") else ""
    cards_html += f"""
    <div class="record-card">
        <div class="record-header">
            <span class="title">{r['test_image']}</span>
            <span class="badge" style="background:{r['badge_color']}">{r['status']}</span>
            {note_html}
            <span class="seq">測試順序：#{seq_num}</span>
        </div>
        <div class="record-body">
            <div class="query-box">
                <img src="{r['test_rel_path']}" alt="{r['test_image']}">
                <div class="query-info">
                    <div>預測地點：<strong>{r['best_node']}</strong></div>
                    <div>最高相似度：<strong>{r['best_score']:.4f}</strong></div>
                </div>
            </div>
            <div class="refs-box">
                {top5_html}
            </div>
            <div class="memo-box">
                <label class="memo-label">
                    備註
                    <span class="save-hint">已自動儲存</span>
                </label>
                <textarea class="memo-input" data-key="{memo_key}" placeholder="例如：前景有藍衣路人遮擋、角度太偏、招牌反光..."></textarea>
            </div>
        </div>
    </div>
    """

html_content = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8">
<title>台北車站 VPR 定位測試報告</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #f4f6f8; margin: 0; padding: 24px; color: #222; }}
  .header {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 10px; }}
  h1 {{ margin: 0; font-size: 24px; }}
  .thresholds {{ color: #666; font-size: 13px; }}
  .summary {{ display: flex; gap: 12px; margin: 16px 0 24px; flex-wrap: wrap; align-items: center; }}
  .stat {{ background: #fff; padding: 12px 18px; border-radius: 10px; box-shadow: 0 1px 4px rgba(0,0,0,0.06); font-size: 14px; }}
  .stat strong {{ font-size: 20px; margin-left: 6px; }}
  .export-btn {{ margin-left: auto; background: #2563eb; color: #fff; border: none; padding: 10px 16px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 500; }}
  .export-btn:hover {{ background: #1d4ed8; }}
  .record-card {{ background: #fff; border-radius: 12px; padding: 16px; margin-bottom: 18px; box-shadow: 0 2px 8px rgba(0,0,0,0.07); }}
  .record-header {{ display: flex; align-items: center; gap: 12px; border-bottom: 1px solid #eee; padding-bottom: 10px; margin-bottom: 14px; flex-wrap: wrap; }}
  .title {{ font-size: 17px; font-weight: bold; }}
  .badge {{ color: #fff; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 500; }}
  .note {{ background: #e0f2fe; color: #0369a1; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 500; }}
  .seq {{ margin-left: auto; color: #555; font-size: 13px; font-weight: 600; }}
  .record-body {{ display: flex; gap: 16px; flex-wrap: wrap; align-items: stretch; }}
  .query-box {{ width: 190px; text-align: center; background: #f9fafb; padding: 10px; border-radius: 8px; border: 2px solid #e5e7eb; }}
  .query-box img {{ width: 100%; height: 140px; object-fit: cover; border-radius: 6px; }}
  .query-info {{ margin-top: 8px; font-size: 13px; line-height: 1.6; }}
  .refs-box {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: flex-start; }}
  .ref-card {{ width: 120px; text-align: center; font-size: 12px; background: #f9fafb; padding: 6px; border-radius: 8px; border: 1px solid #eee; }}
  .ref-card img {{ width: 100%; height: 85px; object-fit: cover; border-radius: 4px; }}
  .score {{ font-weight: bold; color: #2563eb; }}
  .memo-box {{ flex: 1; min-width: 240px; display: flex; flex-direction: column; background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px; padding: 10px; }}
  .memo-label {{ font-size: 13px; font-weight: 600; color: #92400e; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
  .save-hint {{ font-size: 11px; color: #16a34a; font-weight: normal; opacity: 0; transition: opacity 0.3s; }}
  .save-hint.show {{ opacity: 1; }}
  .memo-input {{ flex: 1; min-height: 110px; width: 100%; box-sizing: border-box; border: 1px solid #fcd34d; border-radius: 6px; padding: 8px; font-family: inherit; font-size: 13px; resize: vertical; background: #fff; color: #222; }}
  .memo-input:focus {{ outline: none; border-color: #d97706; box-shadow: 0 0 0 2px rgba(217,119,6,0.15); }}
</style>
</head>
<body>
  <div class="header">
    <h1>台北車站定位測試報告（歷史紀錄）</h1>
    <div class="thresholds">門檻：高 ≥ {HIGH_TH} / 模糊 ≥ {MID_TH}</div>
  </div>
  <div class="summary">
    <div class="stat">累計測試筆數<strong>{len(history)}</strong></div>
    <div class="stat" style="color:#16a34a;">高置信度<strong>{count_high}</strong></div>
    <div class="stat" style="color:#d97706;">模糊區間<strong>{count_mid}</strong></div>
    <div class="stat" style="color:#dc2626;">低置信度<strong>{count_low}</strong></div>
    <button class="export-btn" onclick="exportMemos()">匯出所有備註 (.json)</button>
  </div>
  {cards_html}

<script>
  document.querySelectorAll('.memo-input').forEach(textarea => {{
    const key = textarea.dataset.key;
    const saved = localStorage.getItem(key);
    if (saved !== null) {{
      textarea.value = saved;
    }}

    const hint = textarea.parentElement.querySelector('.save-hint');
    let timer;
    textarea.addEventListener('input', () => {{
      localStorage.setItem(key, textarea.value);
      hint.classList.add('show');
      clearTimeout(timer);
      timer = setTimeout(() => hint.classList.remove('show'), 1500);
    }});
  }});

  function exportMemos() {{
    const memos = {{}};
    document.querySelectorAll('.memo-input').forEach(textarea => {{
      if (textarea.value.trim() !== '') {{
        memos[textarea.dataset.key.replace('vpr_memo_', '')] = textarea.value;
      }}
    }});
    const blob = new Blob([JSON.stringify(memos, null, 2)], {{ type: 'application/json' }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'vpr_test_memos.json';
    a.click();
    URL.revokeObjectURL(url);
  }}
</script>
</body>
</html>
"""

with open(HTML_REPORT_PATH, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"\n完成！這次新增 {added_count} 筆紀錄（累計 {len(history)} 筆）")
print(f"HTML 報告已更新（最新編號在最上面）：{HTML_REPORT_PATH}")