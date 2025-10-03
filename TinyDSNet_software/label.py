# generate_motion_kernel : 生成水平運動模糊核
# resize_and_pad : 將圖片縮放為 512*512
# create_dataset_with_range : 將圖片預處理，接著模糊化，最後用模糊核的長度 label
# BlurKernelDataset : 功能似乎是讓 dataloader 方便拿資料

# 執行後，會產生一個 dataset_pairs.pkl 檔案，即為 label 好的 dataset，供 training 或 testing 時使用

# 留意 create_dataset_with_range 參數:
#   clear_image_folder = 清晰圖片資料集的路徑
#   save_folder = 標籤後的資料集路徑

import cv2
import numpy as np
import glob
import os
from torch.utils.data import Dataset
from PIL import Image
import torch
import pickle


def generate_motion_kernel(length, angle=0):
    """
    生成一个水平运动模糊核，默认角度为0°。
    length: 模糊核的长度（奇数或偶数均可）。
    """
    size = length
    kernel = np.zeros((size, size), dtype=np.float32)
    # 这里简单实现：在中心行设置为1
    kernel[size // 2, :] = np.ones(size, dtype=np.float32)
    kernel = kernel / np.sum(kernel)  # 归一化
    # 如果角度不为0，可以旋转 kernel（这里可扩展）
    if angle != 0:
        center = (size // 2, size // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        kernel = cv2.warpAffine(kernel, M, (size, size))
    return kernel

def resize_and_pad(img, target_size=512):
    """
    將 img 等比例縮放，使得較長邊為 target_size，
    再對較短邊做左右或上下填充，使最終尺寸為 target_size x target_size。
    """
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    # 先以雙線性縮放（或其他合適插值法）縮放圖片
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # 計算填充量
    pad_w = target_size - new_w
    pad_h = target_size - new_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    
    # 使用黑色（值0）作為填充
    padded = cv2.copyMakeBorder(resized, pad_top, pad_bottom, pad_left, pad_right,
                                borderType=cv2.BORDER_CONSTANT, value=[0])
    return padded

def create_dataset_with_range(clear_image_folder, save_folder, start_length, end_length, angle=0):
    """
    对于同一张清晰图片，生成多个合成模糊图像样本，其模糊核长度从 start_length 到 end_length（含）。
    
    clear_image_folder: 存放清晰图像的文件夹路径
    save_folder: 存放生成数据对（合成的模糊图像）的文件夹路径
    start_length: 模糊核的起始长度（例如10）
    end_length: 模糊核的结束长度（例如60）
    angle: 模糊方向（角度），默认 0°
    
    返回一个列表，每个元素为 (模糊图像路径, kernel_length) 的元组。
    """
    os.makedirs(save_folder, exist_ok=True)
    # 遍历指定文件夹下所有 .jpg 文件
    image_paths = glob.glob(os.path.join(clear_image_folder, '*.jpg'))
    dataset_pairs = []
    
    for path in image_paths:
        # 读取灰度图并归一化到 [0,1]
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue  # 如果读取失败则跳过
        image = image.astype(np.float32) / 255.0
        base_name = os.path.basename(path).split('.')[0]
        
        # 对同一张图片，生成从 start_length 到 end_length 的模糊图像样本
        for length in range(start_length, end_length + 1):
            kernel = generate_motion_kernel(length, angle)
            blurry = cv2.filter2D(image, -1, kernel)
            # 原始模糊图像尺寸仍为 640x480，此时转换为 uint8
            blurry_uint8 = (blurry * 255).astype(np.uint8)
            
            # 第一步：將 640x480 的模糊圖像等比例縮放並填充為 512x512
            padded_img = resize_and_pad(blurry_uint8, target_size=512)
            
            # 第二步：利用雙三次插值法將 512x512 影像縮小為 64x64
            final_img = cv2.resize(padded_img, (128, 128), interpolation=cv2.INTER_CUBIC)
            
            # 保存生成的最終影像
            save_name = f"{base_name}_blur_{length}.png"
            save_path = os.path.join(save_folder, save_name)
            cv2.imwrite(save_path, final_img)
            dataset_pairs.append((save_path, length))
    
    return dataset_pairs

class BlurKernelDataset(Dataset):
    def __init__(self, dataset_list, transform=None):
        """
        dataset_list: 一个列表，每个元素为 (image_path, kernel_length)
        transform: 图像预处理 transform
        """
        self.dataset_list = dataset_list
        self.transform = transform

    def __len__(self):
        return len(self.dataset_list)

    def __getitem__(self, idx):
        img_path, kernel_length = self.dataset_list[idx]
        image = Image.open(img_path).convert("L")  # 灰度图
        if self.transform:
            image = self.transform(image)
        # label 作为标量
        label = torch.tensor(kernel_length, dtype=torch.float32)
        return image, label

# 构建训练集（此处 dataset_pairs 为上面生成的数据列表）
dataset_pairs = create_dataset_with_range(r"C:\Users\user\Desktop\train_data\306\clear_640_480", r"C:\Users\user\Desktop\train_data\306\blur_128_128", start_length=10, end_length=40, angle=0)

print(f"生成数据对数量：{len(dataset_pairs)}")

# 将数据对保存到文件中
with open("train_dataset_306.pkl", "wb") as f:
    pickle.dump(dataset_pairs, f)