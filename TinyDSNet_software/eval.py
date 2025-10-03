# -*- coding: utf-8 -*-
"""
Evaluate multiple trained models (multi-seed) on one test set and compute rich metrics.
- Robust ckpt loader: supports pure state_dict, {'model_state_dict': ...}, and warns on history_*.pth
- Prints: MSE/MAE/RMSE/R2/NRMSE(by 10-40 range & by std), Pearson r, calibration slope/intercept, speed
- Baseline (constant = test mean) metrics and per-model improvements vs baseline (+ PASS label)
- Coverage@±1 / Coverage@±2 (並在輸出標註 OK>70% / OK>85% / LOW)
- Saves: summary_by_ckpt.csv, summary_by_model.csv, scatter plots, per-ckpt predictions CSV
"""

import os, time, csv, pickle, warnings
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import transforms
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ========= Your dataset =========
from label import BlurKernelDataset

# ========= Basic paths & knobs =========
TEST_PKL   = "test_dataset_193.pkl"
RESULT_DIR = "eval_results"
CKPT_DIR   = "train_results_stdconv"     # 你的訓練輸出資料夾
os.makedirs(RESULT_DIR, exist_ok=True)

# 你關心的目標範圍（用來計算 NRMSE_by_range）
EXPECTED_RANGE = (10.0, 40.0)  # 若不想固定，用 None 改用 test set 的 min/max
# EXPECTED_RANGE = None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_grad_enabled(False)
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True

# ========= Preprocess (same as train) =========
transform = transforms.Compose([transforms.ToTensor()])

# ========= Model defs =========
class DSBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, kernel_size=3):
        super().__init__()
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
    """
    與你目前評測一致：只有第2層(含)之後才加 MaxPool。
    如果你的 ckpt 是「每層都 pool」，請將 if i > 0: 改成無條件加入 MaxPool。
    """
    def __init__(self, channels=[16,32,64,96,128], kernel_size=3):
        super().__init__()
        layers = []
        in_ch = 1
        for i, ch in enumerate(channels):
            layers.append(DSBlock(in_ch, ch, stride=1, kernel_size=kernel_size))
            if i > 0:  # 第2層(含)之後才加 Pool
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_ch = ch
        self.features = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_ch, 1)

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# ========= Robust ckpt loader =========
def load_weights_into(model: nn.Module, ckpt_path: str):
    """
    支援三種情況：
    1) 直接是 state_dict（鍵像 'features.0.dw.weight'）
    2) {'model_state_dict': state_dict, ...}
    3) history_*.pth（錯的）：自動改找 train_model_*.pth
    """
    path = ckpt_path
    if not os.path.exists(path):
        cand = os.path.join(CKPT_DIR, ckpt_path)
        if os.path.exists(cand):
            path = cand

    state = torch.load(path, map_location="cpu")

    # 是 history 字典：改找 train_model_*.pth
    if isinstance(state, dict) and ("train_loss" in state and "val_loss" in state and "config" in state):
        alt = os.path.basename(path).replace("history_", "train_model_")
        alt_full = os.path.join(os.path.dirname(path), alt)
        alt_ckpt_dir = os.path.join(CKPT_DIR, alt)
        if os.path.exists(alt_full):
            warnings.warn(f"{path} 看起來是 history，改載 {alt_full}")
            state = torch.load(alt_full, map_location="cpu")
        elif os.path.exists(alt_ckpt_dir):
            warnings.warn(f"{path} 看起來是 history，改載 {alt_ckpt_dir}")
            state = torch.load(alt_ckpt_dir, map_location="cpu")
        else:
            raise RuntimeError(f"{path} 是 history 檔，找不到對應的 train_model_* 權重。")

    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    model.load_state_dict(state, strict=True)

# ========= Models to evaluate (可換成你的實際架構列表) =========
ARCHS = {
    "G": [8, 16, 32, 48, 56, 64],
    "H": [8, 16, 32, 48, 56, 64, 72],
    "I": [8, 48, 64, 96, 102, 108, 128]
}
SEEDS = [42, 43, 44]

SPECS = []
for tag, chs in ARCHS.items():
    for s in SEEDS:
        ckpt = f"train_model_{tag}_seed{s}.pth"
        SPECS.append({"group": tag, "name": f"{tag}_seed{s}", "channels": chs, "ckpt": ckpt})

# ========= Load test set & build loader =========
with open(TEST_PKL, "rb") as f:
    dataset_pairs = pickle.load(f)
test_dataset = BlurKernelDataset(dataset_pairs, transform=transform)

BATCH_SIZE = 64
NUM_WORKERS = 0
PIN_MEMORY = (device.type == "cuda")
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

# ========= Pull all test targets once (for baseline & global stats) =========
@torch.inference_mode()
def collect_test_targets(loader, device):
    ys = []
    for x, y in loader:
        ys.append(y.view(y.size(0), -1).squeeze(-1).cpu())
    y = torch.cat(ys).numpy()
    return y

y_true_all = collect_test_targets(test_loader, device)
y_mean = float(np.mean(y_true_all))
y_std  = float(np.std(y_true_all, ddof=0))
y_min, y_max = float(np.min(y_true_all)), float(np.max(y_true_all))
range_data = max(1e-12, y_max - y_min)
if EXPECTED_RANGE is None:
    range_ref = range_data
    range_note = "data_range"
else:
    range_ref = max(1e-12, EXPECTED_RANGE[1] - EXPECTED_RANGE[0])
    range_note = f"{EXPECTED_RANGE[0]}–{EXPECTED_RANGE[1]}"

# Baseline（常數＝測試集平均）
baseline_pred = np.full_like(y_true_all, y_mean, dtype=np.float64)
baseline_mse  = mean_squared_error(y_true_all, baseline_pred)
baseline_rmse = float(np.sqrt(baseline_mse))
baseline_mae  = mean_absolute_error(y_true_all, baseline_pred)
baseline_r2   = r2_score(y_true_all, baseline_pred)
print(f"\n[Baseline | const={y_mean:.4f}] RMSE={baseline_rmse:.4f}  MAE={baseline_mae:.4f}  "
      f"MSE={baseline_mse:.4f}  R2={baseline_r2:.4f}  "
      f"NRMSE_std={baseline_rmse/max(1e-12,y_std):.4f}  NRMSE_range({range_note})={baseline_rmse/range_ref:.4f}")

# ===== helper: coverage / pass label =====
def pct_str(x):  # 0.873 -> '87.3%'
    return f"{x*100:.1f}%"

def pass_label(pct_improve, min_good=30.0, strong=50.0):
    """回傳 'PASS≥50%' / 'PASS≥30%' / 'FAIL'"""
    if pct_improve >= strong:
        return "PASS≥50%"
    elif pct_improve >= min_good:
        return "PASS≥30%"
    else:
        return "FAIL"

# ========= Eval utils =========
@torch.inference_mode()
def evaluate_model(model, loader, device):
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        if device.type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True); y = y.to(device, non_blocking=True)
        else:
            x = x.to(device); y = y.to(device)
        out = model(x).view(x.size(0), -1).squeeze(-1)
        y   = y.view(y.size(0), -1).squeeze(-1)
        preds.append(out.detach().cpu()); trues.append(y.detach().cpu())

    y_pred = torch.cat(preds).numpy()
    y_true = torch.cat(trues).numpy()

    mse  = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    nrmse_std   = rmse / max(1e-12, y_std)
    nrmse_range = rmse / range_ref

    # 相關與校準
    r = float(np.corrcoef(y_true, y_pred)[0,1]) if len(y_true) > 1 else float("nan")
    slope, intercept = np.polyfit(y_true, y_pred, 1) if len(y_true) > 1 else (float("nan"), float("nan"))

    # Coverage
    abs_err = np.abs(y_true - y_pred)
    cov1 = float(np.mean(abs_err <= 1.0))  # Coverage@±1
    cov2 = float(np.mean(abs_err <= 2.0))  # Coverage@±2

    return dict(
        mse=float(mse), rmse=rmse, mae=float(mae), r2=float(r2),
        nrmse_std=float(nrmse_std), nrmse_range=float(nrmse_range),
        pearson_r=r, slope=float(slope), intercept=float(intercept),
        coverage_1=cov1, coverage_2=cov2,
        y_true=y_true, y_pred=y_pred
    )

def save_scatter(y_true, y_pred, title, out_path, slope=None, intercept=None):
    plt.figure(figsize=(5.8,5.2))
    plt.scatter(y_true, y_pred, alpha=0.6, s=12)
    lo = float(min(np.min(y_true), np.min(y_pred)))
    hi = float(max(np.max(y_true), np.max(y_pred)))
    plt.plot([lo,hi],[lo,hi],'r--',linewidth=1, label="Ideal y=x")
    if slope is not None and intercept is not None:
        xs = np.array([lo, hi]); ys = slope*xs + intercept
        plt.plot(xs, ys, linewidth=1, label=f"Fit: y={slope:.2f}x+{intercept:.2f}")
    plt.xlabel("Ground Truth"); plt.ylabel("Prediction"); plt.title(title)
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(out_path, dpi=150); plt.close()

# ========= Run =========
per_ckpt_rows = []
print(f"\nDevice: {device.type.upper()}, test size={len(test_dataset)}, batch={BATCH_SIZE}")
print(f"Metrics per ckpt (sorted by RMSE). NRMSE_range uses {range_note}.\n")

for spec in SPECS:
    name = spec["name"]; chs = spec["channels"]; ckpt = spec["ckpt"]
    # build & load
    model = TinyKernelEstimator(channels=chs).to(device)
    try:
        load_weights_into(model, ckpt)
    except Exception as e:
        print(f"[ERROR] {name}: 載入 {ckpt} 失敗 → 跳過。\n{e}")
        continue

    t0 = time.perf_counter()
    met = evaluate_model(model, test_loader, device)
    dt_ms = (time.perf_counter() - t0) * 1e3
    thr = len(test_dataset) / (dt_ms/1000.0) if dt_ms > 0 else float("inf")

    # 相對基線改善
    imp_rmse = (baseline_rmse - met["rmse"])
    imp_rmse_pct = imp_rmse / max(1e-12, baseline_rmse) * 100.0
    imp_mae  = (baseline_mae  - met["mae"])
    imp_mae_pct  = imp_mae / max(1e-12, baseline_mae) * 100.0

    # 改善是否達到 30%/50% 門檻
    rmse_tag = pass_label(imp_rmse_pct, min_good=30.0, strong=50.0)
    mae_tag  = pass_label(imp_mae_pct,  min_good=30.0, strong=50.0)

    # Coverage 達標提示（±2 建議 >70% 良好 / >85% 很優秀；±1 無硬門檻）
    cov1_txt = pct_str(met["coverage_1"])
    cov2_txt = pct_str(met["coverage_2"])
    cov2_tag = "OK>85%" if met["coverage_2"] >= 0.85 else ("OK>70%" if met["coverage_2"] >= 0.70 else "LOW")

    print(f"{name:<12s} | RMSE={met['rmse']:.4f}  MAE={met['mae']:.4f}  MSE={met['mse']:.4f}  "
          f"R2={met['r2']:.4f}  r={met['pearson_r']:.3f}  "
          f"NRMSE_std={met['nrmse_std']:.3f}  NRMSE_range={met['nrmse_range']:.3f}  "
          f"slope={met['slope']:.2f}  b={met['intercept']:.2f}  "
          f"ΔRMSE={imp_rmse:+.4f} ({imp_rmse_pct:+.1f}%) [{rmse_tag}]  "
          f"ΔMAE={imp_mae:+.4f} ({imp_mae_pct:+.1f}%) [{mae_tag}]  "
          f"Cov@±1={cov1_txt}  Cov@±2={cov2_txt} [{cov2_tag}]  "
          f"time={dt_ms:.1f} ms  thr={thr:.1f}/s")

    # dumps
    scatter_path = os.path.join(RESULT_DIR, f"{name}_scatter.png")
    save_scatter(met["y_true"], met["y_pred"],
                 f"{name} | RMSE={met['rmse']:.3f} MAE={met['mae']:.3f} R2={met['r2']:.3f}",
                 scatter_path, slope=met["slope"], intercept=met["intercept"])
    pred_csv = os.path.join(RESULT_DIR, f"{name}_preds.csv")
    with open(pred_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["idx","y_true","y_pred","abs_err","sq_err"])
        for i,(t,p) in enumerate(zip(met["y_true"], met["y_pred"])):
            w.writerow([i, float(t), float(p), abs(float(t-p)), float((t-p)**2)])

    per_ckpt_rows.append({
        "group": spec["group"], "name": name, "ckpt": ckpt,
        "MSE": met["mse"], "RMSE": met["rmse"], "MAE": met["mae"], "R2": met["r2"],
        "NRMSE_std": met["nrmse_std"], "NRMSE_range": met["nrmse_range"],
        "pearson_r": met["pearson_r"], "slope": met["slope"], "intercept": met["intercept"],
        "coverage_1": met["coverage_1"], "coverage_2": met["coverage_2"],
        "time_ms": dt_ms, "throughput_sps": thr,
        "params": sum(p.numel() for p in model.parameters()),
        "scatter": os.path.basename(scatter_path), "pred_csv": os.path.basename(pred_csv),
        "baseline_RMSE": baseline_rmse, "baseline_MAE": baseline_mae,
        "delta_RMSE": imp_rmse, "delta_RMSE_pct": imp_rmse_pct,
        "delta_MAE": imp_mae, "delta_MAE_pct": imp_mae_pct,
        "delta_RMSE_tag": rmse_tag, "delta_MAE_tag": mae_tag,
        "coverage_2_tag": cov2_tag
    })

# ===== per-ckpt CSV =====
per_ckpt_rows = sorted(per_ckpt_rows, key=lambda r: (r["RMSE"], r["MAE"]))
per_ckpt_csv = os.path.join(RESULT_DIR, "summary_by_ckpt.csv")
with open(per_ckpt_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=[
        "group","name","ckpt","MSE","RMSE","MAE","R2","NRMSE_std","NRMSE_range",
        "pearson_r","slope","intercept",
        "time_ms","throughput_sps","params","scatter","pred_csv",
        "baseline_RMSE","baseline_MAE","delta_RMSE","delta_RMSE_pct","delta_MAE","delta_MAE_pct",
        "coverage_1","coverage_2",
        "delta_RMSE_tag","delta_MAE_tag","coverage_2_tag"
    ])
    w.writeheader(); w.writerows(per_ckpt_rows)
print(f"\nSaved per-ckpt summary to: {per_ckpt_csv}")

# ===== group summary (mean ± std over seeds) =====
from collections import defaultdict
agg = defaultdict(list)
for r in per_ckpt_rows:
    agg[r["group"]].append(r)

group_rows = []
for g, rows in agg.items():
    to_arr = lambda k: np.array([r[k] for r in rows], dtype=np.float64)
    mses = to_arr("MSE"); rmses = to_arr("RMSE"); maes = to_arr("MAE"); r2s = to_arr("R2")
    nrm_std = to_arr("NRMSE_std"); nrm_rng = to_arr("NRMSE_range"); rs = to_arr("pearson_r")
    times = to_arr("time_ms"); thr  = to_arr("throughput_sps")
    cov1 = to_arr("coverage_1"); cov2 = to_arr("coverage_2")
    params = int(rows[0]["params"]) if rows else -1
    group_rows.append({
        "group": g,
        "mean_RMSE": float(rmses.mean()), "std_RMSE": float(rmses.std(ddof=0)),
        "mean_MAE":  float(maes.mean()),  "std_MAE":  float(maes.std(ddof=0)),
        "mean_MSE":  float(mses.mean()),  "std_MSE":  float(mses.std(ddof=0)),
        "mean_R2":   float(r2s.mean()),   "std_R2":   float(r2s.std(ddof=0)),
        "mean_NRMSE_std": float(nrm_std.mean()), "mean_NRMSE_range": float(nrm_rng.mean()),
        "mean_r": float(rs.mean()),
        "mean_cov@±1": float(cov1.mean()), "mean_cov@±2": float(cov2.mean()),
        "mean_time_ms": float(times.mean()), "mean_throughput_sps": float(thr.mean()),
        "params": params, "seeds": ",".join([r["name"].split("_")[-1] for r in rows]),
        "baseline_RMSE": baseline_rmse, "baseline_MAE": baseline_mae
    })

group_rows = sorted(group_rows, key=lambda r: (r["mean_RMSE"], r["mean_MAE"]))
group_csv = os.path.join(RESULT_DIR, "summary_by_model.csv")
with open(group_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=[
        "group","mean_RMSE","std_RMSE","mean_MAE","std_MAE","mean_MSE","std_MSE",
        "mean_R2","std_R2","mean_NRMSE_std","mean_NRMSE_range",
        "mean_r","mean_cov@±1","mean_cov@±2",
        "mean_time_ms","mean_throughput_sps",
        "params","seeds","baseline_RMSE","baseline_MAE"
    ])
    w.writeheader(); w.writerows(group_rows)
print(f"Saved grouped summary to: {group_csv}")

print("\n=== Grouped Summary (sorted by mean RMSE then MAE) ===")
for r in group_rows:
    print(f"{r['group']:<3s} | RMSE={r['mean_RMSE']:.4f}±{r['std_RMSE']:.4f}  "
          f"MAE={r['mean_MAE']:.4f}±{r['std_MAE']:.4f}  "
          f"R2={r['mean_R2']:.4f}  r={r['mean_r']:.3f}  "
          f"NRMSE_std={r['mean_NRMSE_std']:.3f}  NRMSE_range({range_note})={r['mean_NRMSE_range']:.3f}  "
          f"Cov@±1={pct_str(r['mean_cov@±1'])}  Cov@±2={pct_str(r['mean_cov@±2'])}  "
          f"params={r['params']}  time={r['mean_time_ms']:.1f} ms  thr={r['mean_throughput_sps']:.1f}/s")

