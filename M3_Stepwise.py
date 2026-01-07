import os
import cv2
import torch
import numpy as np
import pandas as pd
from pathlib import Path

# ===========================================
# === M3 (Bernoulli Entropy) FULL PIPELINE ===
# ===========================================

# ---- FOLDERS ----
original_dir = r"C:/uguro/Desktop/DIOR Dataset/images"
cam_dir      = r"C:/uguro/Desktop/Desktop_ugrznc/XAI/yolov5/data/images_for_M3/Heat_Stepwise"
gt_dir       = r"C:/uguro/Desktop/Desktop_ugrznc/XAI/yolov5/data/images_for_M3/GT_Masks_Stepwise"
model_path   = r"C:/uguro/Desktop/Desktop_ugrznc/XAI/yolov5/data/images_for_M3/Model/300un280i_x_v5_61_correct_names_early.pt"

# ---- Output Folder ----
output_dir = r"C:/uguro/Desktop/Desktop_ugrznc/XAI/yolov5/data/images_for_M3/M3_stepwise_Bernoulli"
os.makedirs(output_dir, exist_ok=True)


# ===========================================
# === LOAD YOLO MODEL ====================
# ===========================================
print("🔹 Loading YOLOv5 model...")
repo_dir = r"C:/uguro/Desktop/Desktop_ugrznc/XAI/Pourmand/yolov5"
model = torch.hub.load(repo_dir, 'custom', path=model_path, source='local')
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# ===========================================
# === CALCULATE ENTROPY =====================
# ===========================================
def bernoulli_entropy(p):
    """
    Tek sınıf confidence değerleri üzerinden Bernoulli entropisi.
    H = -(p*log(p) + (1-p)*log(1-p))
    """
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


# ===========================================
# === MAIN LOOP ==============================
# ===========================================
results = []

print("\n🚀 Starting M3 computation (Bernoulli Entropy)...\n")

for img_name in os.listdir(original_dir):

    if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    base = os.path.splitext(img_name)[0]

    orig_path = os.path.join(original_dir, img_name)
    cam_path  = os.path.join(cam_dir, base + ".png")
    gt_path   = os.path.join(gt_dir, base + ".png")

    if not (os.path.exists(cam_path) and os.path.exists(gt_path)):
        print(f"⚠ Missing CAM or GT → Skipping: {img_name}")
        continue

    # ---- READ IMAGES ----
    orig_img = cv2.imread(orig_path)
    cam_img  = cv2.imread(cam_path, cv2.IMREAD_GRAYSCALE)
    gt_img   = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)

    h, w = orig_img.shape[:2]
    cam_img = cv2.resize(cam_img, (w, h))
    gt_img = cv2.resize(gt_img, (w, h))

    # ---- CAM threshold ----
    cam_norm = (cam_img - cam_img.min()) / (cam_img.max() - cam_img.min() + 1e-8)
    cam_mask = (cam_norm >= 0.5).astype(np.uint8)

    # ---- GT threshold ----
    gt_mask = (gt_img > 127).astype(np.uint8)

    # ---- M3 mask (union) ----
    m3_mask = np.logical_or(cam_mask, gt_mask).astype(np.uint8)

    # ---- MASKED IAMGES ----
    masked_img = orig_img.copy()
    masked_img[m3_mask == 0] = 0

    # ===========================================
    # === RUN YOLO ======================
    # ===========================================

    # Original
    res_orig = model(orig_img)
    pred_o = res_orig.xyxy[0]

    if len(pred_o) == 0:
        conf_orig = 1e-9
    else:
        conf_orig = float(pred_o[:, 4].mean())

    # Masked
    res_mask = model(masked_img)
    pred_m = res_mask.xyxy[0]

    if len(pred_m) == 0:
        conf_masked = 1e-9
    else:
        conf_masked = float(pred_m[:, 4].mean())

    # ===========================================
    # === ENTROPIES AND M3 ======================
    # ===========================================

    H_orig = bernoulli_entropy(conf_orig)
    H_mask = bernoulli_entropy(conf_masked)
    M3 = H_mask / (H_orig + 1e-9)

    print(f"🖼 {img_name} → H_orig={H_orig:.6f}, H_mask={H_mask:.6f}, M3={M3:.6f}")

    results.append([img_name, H_orig, H_mask, M3])


# ===========================================
# === SAVE CSV ==========================
# ===========================================
df = pd.DataFrame(results, columns=["Image", "H_orig", "H_mask", "M3"])
csv_path = os.path.join(output_dir, "M3_Bernoulli_results.csv")
df.to_csv(csv_path, index=False)

print(f"\n✅ All done! Results saved to:\n{csv_path}")
