"""
visualize_features.py - Trực quan hóa bản đồ đặc trưng (Feature Maps) từ ảnh thật
=============================================================================
Sử dụng Forward Hook để bắt output của tầng Conv2d đầu tiên khi mạng U-Net
đang xử lý một bức ảnh thật. Kết quả sẽ hiển thị rõ cách AI nhận diện góc cạnh.

Tác giả: Kiet
Đồ án: Tô màu ảnh đen trắng - Trực quan hóa đặc trưng (Chương 3)
"""

import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms

from config import Config
from model import UNetColorizer

def extract_and_save_feature_maps():
    print("=============================================================")
    print("BẮT ĐẦU TRÍCH XUẤT BẢN ĐỒ ĐẶC TRƯNG (TỪ ẢNH THẬT)")
    print("=============================================================")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # ====== 1. KHỞI TẠO MÔ HÌNH VÀ TẢI TRỌNG SỐ ======
    model = UNetColorizer(in_channels=1, out_channels=2).to(device)
    if os.path.exists(Config.BEST_MODEL_PATH):
        checkpoint = torch.load(Config.BEST_MODEL_PATH, map_location=device, weights_only=False)
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
        state_dict = {k.replace('net_G.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=False)
        print(f"Đã tải thành công mô hình từ: {Config.BEST_MODEL_PATH}")
    else:
        print("Chạy với trọng số ngẫu nhiên vì không tìm thấy file best_model.pth!")

    model.eval()

    # ====== 2. NẠP ẢNH THẬT ĐỂ NỘI SOI ======
    # Trỏ đến file ảnh cô gái (hoặc bạn có thể đổi tên file khác tùy ý)
    img_path = r"C:\Users\Kiet\Downloads\TGMT\result_009.png" 
    
    # Nếu file result_009.png không nằm ở đó, tự động lấy 1 ảnh đầu tiên trong DATASET_DIR để test
    if not os.path.exists(img_path):
        print(f"Không tìm thấy {img_path}, tự động lấy 1 ảnh ngẫu nhiên từ kho dataset...")
        valid_exts = Config.SUPPORTED_EXTENSIONS
        dataset_files = [f for f in os.listdir(Config.DATASET_DIR) if f.lower().endswith(valid_exts)]
        if dataset_files:
            img_path = os.path.join(Config.DATASET_DIR, dataset_files[0])
        else:
            print(" Lỗi: Thư mục dataset trống. Không có ảnh để chạy!")
            return

    print(f" Đang nạp ảnh thật vào hệ thống: {img_path}")
    img_pil = Image.open(img_path).convert('L') # Đưa về ảnh xám (Kênh L)
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)) # Chuẩn hóa về [-1, 1] cho đúng chuẩn U-Net
    ])
    
    real_input = transform(img_pil).unsqueeze(0).to(device)

    # ====== 3. CẮM HOOK ĐỂ BẮT DỮ LIỆU TẦNG ĐẦU TIÊN ======
    print(" Đang cắm Hook vào tầng Conv2d đầu tiên...")
    captured_features = []

    def hook_function(module, input_tensor, output_tensor):
        captured_features.append(output_tensor)

    # Tìm tầng nn.Conv2d đầu tiên và gắn máy quay
    for layer_name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            hook_handle = module.register_forward_hook(hook_function)
            print(f"  → Đã cắm Hook thành công tại: {layer_name}")
            break

    # ====== 4. KÍCH HOẠT LUỒNG CHẠY ======
    with torch.no_grad():
        _ = model(real_input)

    # Tháo Hook ra cho nhẹ máy
    hook_handle.remove()

    if not captured_features:
        print(" Lỗi: Hook không bắt được dữ liệu!")
        return

    # Lấy dữ liệu và loại bỏ các chiều không cần thiết
    first_layer_features = captured_features[0]
    feature_maps = first_layer_features[0].cpu().numpy()
    num_channels = feature_maps.shape[0]
    
    print(f" Trích xuất hoàn tất! Kích thước mảng: {feature_maps.shape} ({num_channels} kênh).")

    # ====== 5. VẼ BẢN ĐỒ NHIỆT (HEATMAP) DÁN SLIDE ======
    num_to_display = 8
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    print(" Đang kết xuất hình ảnh...")
    for i in range(num_to_display):
        if i >= num_channels:
            break
        
        f_map = feature_maps[i]
        
        # Dùng colormap 'viridis' để làm nổi bật các góc cạnh mà AI bắt được
        axes[i].imshow(f_map, cmap='viridis')
        axes[i].set_title(f'Kênh đặc trưng #{i+1}', fontsize=12, fontweight='bold')
        axes[i].axis('off')

    plt.suptitle("TRỰC QUAN HÓA BẢN ĐỒ ĐẶC TRƯNG TẦN THẤP (LOW-LEVEL FEATURE MAPS)\nMạng U-Net đang nhận diện các đường biên, góc cạnh và vân bề mặt", 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()

    # Lưu kết quả
    save_dir = Config.RESULTS_DIR
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "unet_feature_maps_real.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print("\n" + "=" * 60)
    print(f"XONG! File đã sẵn sàng để dán vào PowerPoint.")
    print(f"Đường dẫn: {save_path}")
    print("=" * 60)

if __name__ == '__main__':
    extract_and_save_feature_maps()