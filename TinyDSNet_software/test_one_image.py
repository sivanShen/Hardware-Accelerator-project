# -*- coding: utf-8 -*-
# 單張影像推論（DSBlock 版，自包含）
# - channels = [8, 16, 32, 48, 56, 64]
# - 第 1 層不做 MaxPool，從第 2 層開始 pool

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# ========= 使用者設定 =========
CKPT_PATH  = "train_model_E_seed42.pth"  # 換成你的 DSBlock 權重
TEST_IMAGE = r"C:\Users\user\Desktop\for essay dataset\blur_128_128\5_blur_40.png" 

CHANNELS    = [8, 16, 32, 48, 56, 64]
KERNEL_SIZE = 3

# ========= 模型定義（只有 DSBlock） =========
class DSBlock(nn.Module):
    """Depthwise + Pointwise：DWConv -> BN -> ReLU -> PWConv -> BN -> ReLU"""
    def __init__(self, in_channels, out_channels, stride=1, kernel_size=3):
        super().__init__()
        padding    = kernel_size // 2
        self.dw    = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding,
                               groups=in_channels, bias=False)
        self.dw_bn = nn.BatchNorm2d(in_channels)
        self.dw_rl = nn.ReLU(inplace=True)
        self.pw    = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_channels)
        self.pw_rl = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.dw(x); x = self.dw_bn(x); x = self.dw_rl(x)
        x = self.pw(x); x = self.pw_bn(x); x = self.pw_rl(x)
        return x

class TinyKernelEstimator(nn.Module):
    """
    第一層不 pool；從第二層開始 MaxPool2d。
    架構需與訓練時一致（DSBlock + pool 規則 + channels）。
    """
    def __init__(self, channels=CHANNELS, kernel_size=KERNEL_SIZE):
        super().__init__()
        layers = []
        in_ch = 1  # 灰階輸入
        for i, ch in enumerate(channels):   # i: 0..len-1
            layers.append(DSBlock(in_ch, ch, stride=1, kernel_size=kernel_size))
            if i > 0:  # 第 2 層(含)之後才加 pool
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_ch = ch
        self.features    = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc          = nn.Linear(in_ch, 1)

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# ========= 建模 & 載重 =========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_grad_enabled(False)
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True

model = TinyKernelEstimator(channels=CHANNELS, kernel_size=KERNEL_SIZE)
state = torch.load(CKPT_PATH, map_location="cpu")
model.load_state_dict(state, strict=True)   # 架構不一致會在這裡報錯
if device.type == "cuda":
    model = model.to(memory_format=torch.channels_last)
model = model.to(device).eval()

# ========= 前處理 & 推論 =========
to_tensor = transforms.Compose([transforms.ToTensor()])  # 與訓練一致

def predict_blur_length(image_path: str) -> float:
    img = Image.open(image_path).convert("L")
    x = to_tensor(img).unsqueeze(0)   # [1,1,H,W]
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True).to(memory_format=torch.channels_last)
    else:
        x = x.to(device)
    with torch.inference_mode():
        y = model(x).view(-1).item()
    return y

if __name__ == "__main__":
    pred = predict_blur_length(TEST_IMAGE)
    print(f"Predicted blur kernel length: {pred:.4f}")
