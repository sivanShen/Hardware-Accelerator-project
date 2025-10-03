# -*- coding: utf-8 -*-
# train_multiple_configs_seeds.py
import os
import pickle
import time
import gc
import csv
import random
import math
import warnings
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

# ----------------------- Model defs (自包含) -----------------------
class DSBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, kernel_size=3):
        super(DSBlock, self).__init__()
        padding = kernel_size // 2
        self.dw = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                            stride=stride, padding=padding, groups=in_channels, bias=False)
        self.dw_bn = nn.BatchNorm2d(in_channels)
        self.dw_relu = nn.ReLU(inplace=True)
        self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_channels)
        self.pw_relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.dw(x); x = self.dw_bn(x); x = self.dw_relu(x)
        x = self.pw(x); x = self.pw_bn(x); x = self.pw_relu(x)
        return x

class TinyKernelEstimator(nn.Module):
    def __init__(self, channels=[16,32,64,96,128], kernel_size=3, pool_from=1):
        """
        pool_from: 從第幾個 DSBlock 開始接 MaxPool2d（1-base）
                   例如 2 = 從第二個 DSBlock 開始接池化；1 = 每層都接；999 = 都不接
        """
        super(TinyKernelEstimator, self).__init__()
        layers = []
        in_ch = 1
        for i, ch in enumerate(channels, start=1):  # i 從 1 開始
            layers.append(DSBlock(in_ch, ch, stride=1, kernel_size=kernel_size))
            in_ch = ch
            if i == pool_from:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.features = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_ch, 1)

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# ----------------------- 使用者設定區 -----------------------
DATA_PKL   = "train_dataset_306.pkl"
OUTPUT_DIR = "train_results_stdconv"   # 換個資料夾，避免和舊版 DS 結果衝突
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 訓練架構設定(可一次訓練多種架構)
configs = [
    {"name": "E_stdconv", "channels": [8, 16, 32, 48, 56, 64], "kernel_size": 3}
]

num_epochs   = 50
batch_size   = 8
base_lr      = 1e-3
weight_decay = 1e-4
seeds        = [42, 43, 44]

# ----------------------- 裝置與加速策略 -----------------------
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# 先用 base seed 決定資料切分（公平比較）
set_seed(1234)

is_cuda = torch.cuda.is_available()
is_mps  = (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
device  = torch.device("cuda" if is_cuda else ("mps" if is_mps else "cpu"))

if is_cuda:
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

print(f"[Device] Using: {device}")

# DataLoader 參數
if is_cuda:
    dl_num_workers = max(2, min(8, (os.cpu_count() or 2)//2))
    dl_pin_memory = True
    dl_persistent_workers = True
    dl_prefetch_factor = 4
else:
    dl_num_workers = 0
    dl_pin_memory = False
    dl_persistent_workers = False
    dl_prefetch_factor = None

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed); random.seed(worker_seed)

# ----------------------- 載入資料 -----------------------
import pickle
from torchvision import transforms
from label import BlurKernelDataset

try:
    with open(DATA_PKL, "rb") as f:
        dataset_pairs = pickle.load(f)

    transform = transforms.Compose([transforms.ToTensor()])
    full_dataset = BlurKernelDataset(dataset_pairs, transform=transform)

except FileNotFoundError:
    raise FileNotFoundError(f"{DATA_PKL} 不存在，請放到此目錄或修改 DATA_PKL。")


# ----------------------- 一次性 split（固定） -----------------------
gen = torch.Generator().manual_seed(20240914)
train_size = int(0.8 * len(full_dataset))
val_size   = len(full_dataset) - train_size
train_subset, val_subset = random_split(full_dataset, [train_size, val_size], generator=gen)

# val_loader 共用（不 shuffle）
val_loader = DataLoader(
    val_subset, shuffle=False, batch_size=batch_size,
    num_workers=(dl_num_workers if is_cuda else 0),
    pin_memory=(dl_pin_memory if is_cuda else False),
    persistent_workers=(dl_persistent_workers if is_cuda else False),
    **({"prefetch_factor": dl_prefetch_factor} if (is_cuda and dl_prefetch_factor) else {})
)

def build_train_loader(seed: int):
    dl_gen = torch.Generator().manual_seed(seed)
    kwargs = dict(
        batch_size=batch_size, shuffle=True,
        num_workers=dl_num_workers, pin_memory=dl_pin_memory,
        persistent_workers=dl_persistent_workers if dl_num_workers > 0 else False,
        worker_init_fn=seed_worker, generator=dl_gen
    )
    if dl_prefetch_factor and dl_num_workers > 0:
        kwargs["prefetch_factor"] = dl_prefetch_factor
    return DataLoader(train_subset, **kwargs)

# ----------------------- Optimizer: AdamW + WD（不 decay BN/bias） -----------------------
def wd_param_groups(model, wd):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 1 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": wd},
        {"params": no_decay, "weight_decay": 0.0},
    ]

# ----------------------- 訓練（單一 seed） -----------------------
def train_one_seed(cfg, seed):
    set_seed(seed)
    train_loader = build_train_loader(seed)

    name        = cfg["name"]
    channels    = cfg["channels"]
    kernel_size = cfg.get("kernel_size", 3)
    run_tag     = f"{name}_seed{seed}"

    print(f"\n=== Start: {run_tag} channels={channels} kernel_size={kernel_size} ===")

    model = TinyKernelEstimator(channels=channels, kernel_size=kernel_size)
    if is_cuda:
        model = model.to(memory_format=torch.channels_last)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[{run_tag}] params = {total_params}")

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(wd_param_groups(model, weight_decay), lr=base_lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)

    use_amp = bool(is_cuda)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_val_loss = float('inf')
    best_epoch    = -1
    epoch_val_loss_list, epoch_train_loss_list = [], []

    for epoch in range(num_epochs):
        t0 = time.time()
        model.train()
        running_train_loss = 0.0

        for images, labels in train_loader:
            if is_cuda:
                images = images.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            else:
                images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels.unsqueeze(1).float())
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_train_loss += loss.item() * images.size(0)

        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        epoch_train_loss_list.append(epoch_train_loss)

        # ---- Val ----
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                if is_cuda:
                    images = images.to(device, non_blocking=True).to(memory_format=torch.channels_last)
                else:
                    images = images.to(device)
                labels = labels.to(device)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    outputs = model(images)
                    loss = criterion(outputs, labels.unsqueeze(1).float())
                running_val_loss += loss.item() * images.size(0)

        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        epoch_val_loss_list.append(epoch_val_loss)
        scheduler.step()

        if is_cuda: torch.cuda.synchronize()
        elapsed = time.time() - t0

        print(f"[{run_tag}] Epoch {epoch+1}/{num_epochs} "
              f"Train={epoch_train_loss:.6f}  Val={epoch_val_loss:.6f} "
              f"LR={scheduler.get_last_lr()[0]:.2e}  time={elapsed:.1f}s")

        # Save best（只存 model.state_dict）
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch    = epoch + 1
            save_name = os.path.join(OUTPUT_DIR, f"train_model_{run_tag}.pth")
            torch.save(model.state_dict(), save_name)
            print(f" -> saved best model to {save_name}")

    # 儲存 history 與 loss 圖
    history = {
        "train_loss": epoch_train_loss_list,
        "val_loss": epoch_val_loss_list,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "total_params": total_params,
        "config": cfg,
        "seed": seed,
    }
    hist_path = os.path.join(OUTPUT_DIR, f"history_{run_tag}.pth")
    torch.save(history, hist_path)

    plt.figure()
    plt.plot(range(1, num_epochs+1), epoch_train_loss_list, marker='o', label='train')
    plt.plot(range(1, num_epochs+1), epoch_val_loss_list, marker='o', label='val')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title(f'Loss - {run_tag}')
    plt.legend(); plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, f'loss_{run_tag}.png'))
    plt.close()

    # 清理
    del model
    if is_cuda: torch.cuda.empty_cache()
    gc.collect()

    return best_val_loss, best_epoch, total_params

# ----------------------- 主流程：多 seed + 彙總 -----------------------
if __name__ == "__main__":
    per_seed_rows = []
    summary_rows  = []

    for cfg in configs:
        bests = []
        epochs = []
        total_params = None

        for s in seeds:
            try:
                best_val, best_ep, nparams = train_one_seed(cfg, s)
                bests.append(best_val); epochs.append(best_ep)
                total_params = nparams

                per_seed_rows.append({
                    "name": cfg["name"],
                    "seed": s,
                    "best_val_loss": float(best_val),
                    "best_epoch": int(best_ep),
                    "total_params": int(nparams),
                    "config": str(cfg)
                })
            except Exception as e:
                print(f"Training failed for {cfg['name']} seed {s}: {e}")

        if bests:
            mean_loss  = float(np.mean(bests))
            std_loss   = float(np.std(bests, ddof=0))
            mean_epoch = float(np.mean(epochs))
            summary_rows.append({
                "name": cfg["name"],
                "mean_best_val_loss": mean_loss,
                "std_best_val_loss": std_loss,
                "mean_best_epoch": mean_epoch,
                "total_params": int(total_params) if total_params is not None else -1,
                "seeds": str(seeds),
                "config": str(cfg)
            })
            print(f"\n=== Summary {cfg['name']} ===")
            print(f"Best Val Loss (mean ± std): {mean_loss:.6f} ± {std_loss:.6f} over {len(bests)} seeds")
            print(f"Best Epoch (mean): {mean_epoch:.2f}")

    # 輸出 CSV
    per_seed_csv = os.path.join(OUTPUT_DIR, "results_per_seed.csv")
    with open(per_seed_csv, "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["name","seed","best_val_loss","best_epoch","total_params","config"])
        writer.writeheader(); writer.writerows(per_seed_rows)
    print(f"Saved per-seed results to {per_seed_csv}")

    summary_csv = os.path.join(OUTPUT_DIR, "results_summary.csv")
    with open(summary_csv, "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            "name","mean_best_val_loss","std_best_val_loss","mean_best_epoch","total_params","seeds","config"
        ])
        writer.writeheader(); writer.writerows(summary_rows)
    print(f"Saved summary to {summary_csv}")


# # ----------------------- Model defs (自包含) -----------------------
# class DSBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, stride=1, kernel_size=3):
#         super(DSBlock, self).__init__()
#         padding = kernel_size // 2
#         self.dw = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
#                             stride=stride, padding=padding, groups=in_channels, bias=False)
#         self.dw_bn = nn.BatchNorm2d(in_channels)
#         self.dw_relu = nn.ReLU(inplace=True)
#         self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
#         self.pw_bn = nn.BatchNorm2d(out_channels)
#         self.pw_relu = nn.ReLU(inplace=True)

#     def forward(self, x):
#         x = self.dw(x); x = self.dw_bn(x); x = self.dw_relu(x)
#         x = self.pw(x); x = self.pw_bn(x); x = self.pw_relu(x)
#         return x

# class TinyKernelEstimator(nn.Module):
#     def __init__(self, channels=[16,32,64,96,128], kernel_size=3, pool_from=1):
#         """
#         pool_from: 從第幾個 DSBlock 開始接 MaxPool2d（1-base）
#                    例如 2 = 從第二個 DSBlock 開始接池化；1 = 每層都接；999 = 都不接
#         """
#         super(TinyKernelEstimator, self).__init__()
#         layers = []
#         in_ch = 1
#         for i, ch in enumerate(channels, start=1):  # i 從 1 開始
#             layers.append(DSBlock(in_ch, ch, stride=1, kernel_size=kernel_size))
#             in_ch = ch
#             if 1:
#                 layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
#         self.features = nn.Sequential(*layers)
#         self.global_pool = nn.AdaptiveAvgPool2d(1)
#         self.fc = nn.Linear(in_ch, 1)

#     def forward(self, x):
#         x = self.features(x)
#         x = self.global_pool(x)
#         x = x.view(x.size(0), -1)
#         x = self.fc(x)
#         return x


# # ========= Model defs (standard conv) =========
# class ConvBlock(nn.Module):
#     """一般卷積：Conv2d -> BatchNorm -> ReLU"""
#     def __init__(self, in_channels, out_channels, stride=1, kernel_size=3):
#         super().__init__()
#         padding = kernel_size // 2
#         self.conv = nn.Conv2d(in_channels, out_channels,
#                               kernel_size=kernel_size,
#                               stride=stride,
#                               padding=padding,
#                               bias=False)
#         self.bn   = nn.BatchNorm2d(out_channels)
#         self.act  = nn.ReLU(inplace=True)

#     def forward(self, x):
#         x = self.conv(x)
#         x = self.bn(x)
#         x = self.act(x)
#         return x

# class TinyKernelEstimator(nn.Module):
#     """
#     標準卷積版 TinyKernelEstimator
#     - 通道配置：預設 [8, 16, 32, 48, 56, 64]
#     - 從第 2 層(含)之後才加 MaxPool (i > 0)
#     """
#     def __init__(self, channels=[8, 16, 32, 48, 56, 64], kernel_size=3):
#         super().__init__()
#         layers = []
#         in_ch = 1
#         for i, ch in enumerate(channels):
#             layers.append(ConvBlock(in_ch, ch, stride=1, kernel_size=kernel_size))
#             if i > 0:  # 第 2 層(含)之後才加 Pool
#                 layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
#             in_ch = ch
#         self.features = nn.Sequential(*layers)
#         self.global_pool = nn.AdaptiveAvgPool2d(1)
#         self.fc = nn.Linear(in_ch, 1)

#         # 對 ReLU 友善的初始化（可留可拿掉）
#         self.apply(self._init_weights)

#     def _init_weights(self, m):
#         if isinstance(m, nn.Conv2d):
#             nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#         elif isinstance(m, nn.BatchNorm2d):
#             nn.init.ones_(m.weight)
#             nn.init.zeros_(m.bias)
#         elif isinstance(m, nn.Linear):
#             nn.init.xavier_uniform_(m.weight)
#             nn.init.zeros_(m.bias)

#     def forward(self, x):
#         x = self.features(x)
#         x = self.global_pool(x)
#         x = x.view(x.size(0), -1)
#         x = self.fc(x)
#         return x