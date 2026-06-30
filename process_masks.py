import cv2
import os
import numpy as np

dataset_dir = r"d:\OpenCV_OUC\homework8\dataset"
results_dir = r"d:\OpenCV_OUC\homework8\results"
output_mosaic = os.path.join(results_dir, "_all_overlays.png")

images = sorted([f for f in os.listdir(dataset_dir) if f.endswith(".jpg")])
overlays = []

for img_name in images:
    name_base = os.path.splitext(img_name)[0]
    mask_path = os.path.join(results_dir, f"{name_base}_mask.png")
    img_path = os.path.join(dataset_dir, img_name)
    
    if not os.path.exists(mask_path):
        print(f"Mask not found for {img_name}")
        continue
        
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Failed to load mask for {img_name}")
        continue
    
    
    sky_pixels = np.sum(mask > 0)
    total_pixels = mask.shape[0] * mask.shape[1]
    ratio = (sky_pixels / total_pixels) * 100
    
    
    rows, cols = np.where(mask > 0)
    topmost = np.min(rows) if rows.size > 0 else -1
    
  
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
   
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = np.max(areas)
        is_connected = (num_labels == 2) 
    else:
        max_area = 0
        is_connected = False
        
    print(f"Image: {img_name}")
    print(f"  Sky pixel ratio: {ratio:.2f}%")
    print(f"  Topmost row: {topmost}")
    print(f"  Connected: {is_connected} (Components: {num_labels-1 if num_labels > 1 else 0})")
    print(f"  Largest component area: {max_area}")
    print("-" * 30)

    
    overlay_path = os.path.join(results_dir, f"{name_base}_overlay.png")
    overlay = cv2.imread(overlay_path)
    if overlay is not None:
        h, w = overlay.shape[:2]
        new_h = int(h * (320 / w))
        overlay_resized = cv2.resize(overlay, (320, new_h))
        overlays.append(overlay_resized)

if len(overlays) >= 6:
    
    max_h = max(o.shape[0] for o in overlays[:6])
    padded_overlays = []
    for o in overlays[:6]:
        canvas = np.zeros((max_h, 320, 3), dtype=np.uint8)
        canvas[:o.shape[0], :o.shape[1]] = o
        padded_overlays.append(canvas)
    
    row1 = np.hstack(padded_overlays[:3])
    row2 = np.hstack(padded_overlays[3:6])
    mosaic = np.vstack([row1, row2])
    cv2.imwrite(output_mosaic, mosaic)
    print(f"Saved mosaic to {output_mosaic}")
