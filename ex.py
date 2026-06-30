

import os
import glob
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 单图天空检测主函数
# ---------------------------------------------------------------------------
def detect_sky(img_bgr: np.ndarray):
    """对单张 BGR 图像执行天空分割。

    返回:
        mask      : np.uint8 (H,W), 0/255 二值掩膜
        prob      : np.float32 (H,W), 天空概率图 [0,1]
        debug     : dict, 中间结果（用于调试/可视化）
    """
    H, W = img_bgr.shape[:2]

    # --- 0. 预处理：轻度高斯滤波抑制噪声 -----------------------------------
    blur = cv2.GaussianBlur(img_bgr, (5, 5), 1.0)

    # --- 1. 颜色线索 ------------------------------------------------------
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    Hh, Hs, Hv = cv2.split(hsv)
    _, _, Lb = cv2.split(lab)
    B, G, R = cv2.split(blur)

    Hh_f = Hh.astype(np.float32)
    Hs_f = Hs.astype(np.float32) / 255.0  # 饱和度
    Hv_f = Hv.astype(np.float32) / 255.0  # 亮度
    Lb_f = Lb.astype(np.float32)
    B_f, G_f, R_f = B.astype(np.float32), G.astype(np.float32), R.astype(np.float32)

    # (a) HSV 蓝色调隶属度：在 OpenCV 中蓝色 H ≈ 105，使用高斯型隶属
    blue_hue = np.exp(-((Hh_f - 105.0) ** 2) / (2.0 * 18.0 ** 2))

    # (b) Lab b 通道（黄-蓝轴）：b<128 表示偏蓝
    lab_blue = np.clip((128.0 - Lb_f) / 40.0, 0.0, 1.0)

    # (c) 蓝色优势度：B - R > 0
    blue_dom = np.clip((B_f - R_f) / 40.0, 0.0, 1.0)

    # (d) 云/亮天：低饱和度 + 高亮度
    cloud = np.clip((1.0 - Hs_f) * Hv_f, 0.0, 1.0)
    # 但白色物体（如墙面）也满足此条件，需结合平滑度过滤，
    # 故此处给云线索较小权重。

    # 蓝天概率：三种"蓝色"线索的协同
    blue_sky = blue_hue * (0.5 + 0.5 * Hv_f) * (lab_blue ** 0.5)
    blue_sky = np.maximum(blue_sky, 0.7 * blue_dom * Hv_f)

    # 综合颜色概率
    color_prob = np.clip(np.maximum(blue_sky, 0.55 * cloud * cloud), 0.0, 1.0)

    # --- 2. 平滑度线索（梯度） --------------------------------------------
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    # 用图像内部典型梯度作尺度（鲁棒归一化）
    scale = max(np.percentile(grad, 90), 1.0)
    grad_n = np.clip(grad / scale, 0.0, 1.0)
    smooth = np.exp(-3.0 * grad_n)  # 梯度越小越平滑，权重越大

    # --- 3. 位置先验 ------------------------------------------------------
    yy = np.arange(H, dtype=np.float32).reshape(-1, 1) / float(H)
    # 上部权重高，向下平滑衰减
    pos = np.exp(-((yy / 0.45) ** 2))
    pos = np.broadcast_to(pos, (H, W))

    # --- 4. 概率融合 ------------------------------------------------------
    # 颜色与平滑度是必要条件 → 相乘；位置作为软先验加权
    prob = color_prob * smooth * (0.55 + 0.45 * pos)
    prob = np.clip(prob, 0.0, 1.0)

    # --- 5. 阈值化 + 形态学清理 -------------------------------------------
    # 自适应阈值：使用 Otsu 在概率图（缩放至 0-255）上
    prob_u8 = (prob * 255).astype(np.uint8)
    otsu_thr, _ = cv2.threshold(prob_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # 经验下限，避免过低阈值把墙面包含进来
    thr = max(int(otsu_thr), 90)
    mask = (prob_u8 >= thr).astype(np.uint8) * 255

    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5, iterations=1)

    # --- 6. 连通域筛选：仅保留与图像上边缘相连的连通区域 -----------------
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    top_band = labels[0:max(2, H // 200 + 2), :]
    top_labels = set(np.unique(top_band).tolist()) - {0}

    final = np.zeros_like(mask)
    # 同时要求连通域面积达到一定比例，避免上边缘的小噪声块
    min_area = max(200, int(0.001 * H * W))
    for lab in top_labels:
        if stats[lab, cv2.CC_STAT_AREA] >= min_area:
            final[labels == lab] = 255

    # 再做一次闭运算，平滑天-地分界线
    final = cv2.morphologyEx(final, cv2.MORPH_CLOSE, k7, iterations=1)

    debug = {
        "color_prob": color_prob,
        "smooth": smooth,
        "pos": pos,
        "prob": prob,
        "otsu_thr": otsu_thr,
        "thr": thr,
    }
    return final, prob, debug


# ---------------------------------------------------------------------------
# 可视化辅助
# ---------------------------------------------------------------------------
def make_overlay(img_bgr: np.ndarray, mask: np.ndarray,
                 color=(0, 0, 255), alpha=0.45) -> np.ndarray:
    """将掩膜以半透明颜色叠加到原图，并描出边界。"""
    overlay = img_bgr.copy()
    color_layer = np.zeros_like(img_bgr)
    color_layer[:] = color
    m = (mask > 0)
    overlay[m] = (alpha * color_layer[m] + (1 - alpha) * img_bgr[m]).astype(np.uint8)

    # 绘制边界
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)
    return overlay


def prob_to_heatmap(prob: np.ndarray) -> np.ndarray:
    """概率图 -> 伪彩色热力图（BGR）。"""
    u8 = (np.clip(prob, 0, 1) * 255).astype(np.uint8)
    return cv2.applyColorMap(u8, cv2.COLORMAP_JET)


def add_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_compare(img_bgr, prob, mask, overlay) -> np.ndarray:
    """生成 2x2 对比图: 原图 | 概率图 | 掩膜 | 叠加。"""
    H, W = img_bgr.shape[:2]
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    heat = prob_to_heatmap(prob)
    top = np.hstack([add_label(img_bgr, "Original"),
                     add_label(heat, "Sky Probability")])
    bot = np.hstack([add_label(mask_bgr, "Binary Mask"),
                     add_label(overlay, "Overlay")])
    return np.vstack([top, bot])


# ---------------------------------------------------------------------------
# 主入口：处理数据集 -------------------------------------------------------
# ---------------------------------------------------------------------------
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    in_dir = os.path.join(here, "dataset")
    out_dir = os.path.join(here, "results")
    os.makedirs(out_dir, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(in_dir, "*.jpg")) +
                   glob.glob(os.path.join(in_dir, "*.png")) +
                   glob.glob(os.path.join(in_dir, "*.jpeg")))
    if not paths:
        print(f"[!] 未在 {in_dir} 中找到图像。")
        return

    print(f"找到 {len(paths)} 张图像，开始处理 ...")
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        img = cv2.imread(p)
        if img is None:
            print(f"  [!] 无法读取 {p}")
            continue

        mask, prob, dbg = detect_sky(img)
        overlay = make_overlay(img, mask)
        compare = make_compare(img, prob, mask, overlay)

        cv2.imwrite(os.path.join(out_dir, f"{name}_mask.png"), mask)
        cv2.imwrite(os.path.join(out_dir, f"{name}_overlay.png"), overlay)
        cv2.imwrite(os.path.join(out_dir, f"{name}_prob.png"),
                    prob_to_heatmap(prob))
        cv2.imwrite(os.path.join(out_dir, f"{name}_compare.png"), compare)

        sky_ratio = (mask > 0).mean() * 100.0
        print(f"  {name}: Otsu={dbg['otsu_thr']}, used_thr={dbg['thr']}, "
              f"sky_ratio={sky_ratio:.1f}%")

    print(f"\n结果已保存至: {out_dir}")


if __name__ == "__main__":
    main()
