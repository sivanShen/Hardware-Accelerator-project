# -*- coding: utf-8 -*-
# 功能：對「已模糊」圖片做 Wiener 去模糊
# 輸入：模糊圖片路徑、PSF 長度（必要）、角度（可選，預設 0°）
# 產生：去模糊結果

import cv2
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft2, ifft2, ifftshift

# -------- PSF 產生（線性運動模糊） --------
def motion_blur_psf(length, angle, img_shape=None):
    """
    產生線性運動模糊 PSF。
    - length: 線段長度 (像素)
    - angle: 角度 (度)，0 度為水平向右
    - img_shape: 若提供 (H,W)，會把小核置中到該大小後回傳（通常不必給）
    回傳：已歸一化的 PSF numpy array (float32)
    """
    L = int(max(1, round(length)))
    psf_small = np.zeros((L, L), dtype=np.float32)
    center = L // 2
    theta = np.deg2rad(angle)
    cx, cy = np.cos(theta), np.sin(theta)

    for i in range(L):
        x = int(center + (i - center) * cx + 0.5)
        y = int(center + (i - center) * cy + 0.5)
        if 0 <= x < L and 0 <= y < L:
            psf_small[y, x] = 1.0

    s = psf_small.sum()
    if s > 0:
        psf_small /= s
    else:
        psf_small[center, center] = 1.0  # 保險

    if img_shape is None:
        return psf_small

    H, W = img_shape
    psf = np.zeros((H, W), dtype=np.float32)
    sy = (H // 2) - (L // 2)
    sx = (W // 2) - (L // 2)
    psf[sy:sy + L, sx:sx + L] = psf_small
    psf /= max(1e-12, psf.sum())
    return psf

# -------- 工具 --------
def next_power_of_two(n):
    return 1 << (int(np.ceil(np.log2(max(1, n)))))

def wiener_filter(img, psf, noise_var=0.001, pad_to_power_of_two=True):
    """
    頻域 Wiener 去模糊（採線性捲積 padding + ifftshift）
    - img: 2D float32（灰階）
    - psf: 小核或任意大小皆可；函式內會置中到 padding 大小後再做 ifftshift
    - noise_var: Wiener K 值（越大越保守去噪）
    - pad_to_power_of_two: True 時把 FFT 尺寸 pad 到 2 的次方
    回傳：與 img 同大小的去模糊結果
    """
    img = img.astype(np.float32)
    M, N = img.shape
    pM, pN = psf.shape

    # 線性捲積大小
    padM = M + pM - 1
    padN = N + pN - 1
    if pad_to_power_of_two:
        padM = next_power_of_two(padM)
        padN = next_power_of_two(padN)

    # pad 圖像到左上
    IMG = np.zeros((padM, padN), dtype=np.float32)
    IMG[:M, :N] = img

    # 將 psf 置中到 pad 大小，然後 ifftshift 到原點
    PSF_pad = np.zeros((padM, padN), dtype=np.float32)
    cy = (padM // 2) - (pM // 2)
    cx = (padN // 2) - (pN // 2)
    PSF_pad[cy:cy + pM, cx:cx + pN] = psf
    PSF_pad /= max(1e-12, PSF_pad.sum())

    PSF_for_fft = ifftshift(PSF_pad)

    # 轉頻域
    G = fft2(IMG)                 # 模糊影像頻譜
    H = fft2(PSF_for_fft)         # 點擴散函數頻譜
    H_abs2 = np.abs(H)**2
    H_abs2[H_abs2 < 1e-12] = 1e-12

    # Wiener 濾波器
    W = np.conj(H) / (H_abs2 + noise_var)
    R = G * W
    r = np.real(ifft2(R))

    # 裁回原圖大小
    return r[:M, :N]

# -------- 主流程：輸入模糊圖 + PSF 參數，直接去模糊 --------
def deblur_blurry_image(input_blur_path, output_deblur_path,
                        psf_length, psf_angle=0.0, noise_var=0.01,
                        edge_pad=True, show_fig=False):
    """
    讀取「已模糊」圖片，根據給定 PSF 長度與角度做 Wiener 去模糊。
    - input_blur_path: 模糊圖路徑
    - output_deblur_path: 輸出去模糊結果路徑
    - psf_length: PSF 長度（像素）
    - psf_angle: 角度（度），0=水平向右
    - noise_var: Wiener K 值（越大越保守）
    - edge_pad: True 則在空域先做 edge padding 再去模糊，減少邊界 artifact
    - show_fig: True 顯示對照圖
    """
    blurry = cv2.imread(input_blur_path, cv2.IMREAD_GRAYSCALE)
    if blurry is None:
        raise ValueError("無法讀取輸入圖片，請檢查路徑")

    # 邊界 padding（可減少頻域反摺疊造成的黑框/振鈴）
    if edge_pad:
        pad = int(max(1, round(psf_length // 2)))
        blurry_pad = np.pad(blurry, pad, mode='edge')
    else:
        pad = 0
        blurry_pad = blurry

    # 產生「小核」PSF（這裡用 length x length 即可；wiener_filter 內部會自己 pad/ifftshift）
    psf_small = motion_blur_psf(psf_length, psf_angle)

    # 去模糊
    deblur_pad = wiener_filter(blurry_pad, psf_small, noise_var=noise_var, pad_to_power_of_two=True)

    # 去掉邊界
    deblur = deblur_pad[pad:pad + blurry.shape[0], pad:pad + blurry.shape[1]]
    deblur = np.clip(deblur, 0, 255).astype(np.uint8)

    cv2.imwrite(output_deblur_path, deblur)

    if show_fig:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].imshow(blurry, cmap='gray'); axes[0].set_title("Blurry"); axes[0].axis('off')
        axes[1].imshow(deblur, cmap='gray'); axes[1].set_title(f"Wiener Deblur (L={psf_length}, θ={psf_angle}°)"); axes[1].axis('off')
        plt.tight_layout(); plt.show()

    return blurry, deblur

# ======== 範例使用 ========
if __name__ == "__main__":
    INPUT_BLUR  = r"C:\Users\user\Desktop\for essay dataset\blur_640_480\5_blur.png"  # 已模糊圖
    OUTPUT_PATH = r"C:\Users\user\Desktop\for essay dataset\Deblur\deblur_5.png"

    # 你已知/輸入的 PSF 參數
    psf_length = 39
    psf_angle  = 0    # 若不確定角度，可先從 0 試起
    noise_var  = 0.03 # 越大越保守（噪點少但銳利度下降）

    _, out = deblur_blurry_image(INPUT_BLUR, OUTPUT_PATH,
                                 psf_length=psf_length,
                                 psf_angle=psf_angle,
                                 noise_var=noise_var,
                                 edge_pad=True,
                                 show_fig=True)
    print("Saved deblurred image to:", OUTPUT_PATH)
