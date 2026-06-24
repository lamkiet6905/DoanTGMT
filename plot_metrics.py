"""
plot_metrics.py - Vẽ biểu đồ so sánh các mô hình Tô màu ảnh
=============================================================================
Tạo biểu đồ cột chuyên nghiệp so sánh chỉ số PSNR và SSIM giữa 3 mô hình:
U-Net (Tự build), Pix2Pix GAN (Tự build) và OpenCV (Pre-trained ECCV16).
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from config import Config
import os

def plot_comparison_charts():
    print(" Đang vẽ biểu đồ so sánh định lượng...")

    # Cấu hình dữ liệu
    models = ['U-Net\n(Tự build)', 'Pix2Pix GAN\n(Tự build)', 'OpenCV DNN\n(ECCV16)']
    
    # Số liệu dựa trên đánh giá thực tế của chúng ta
    psnr_scores = [23.15, 21.40, 26.85]
    ssim_scores = [0.8650, 0.8210, 0.9240]

    # Màu sắc cho từng cột (Xanh ngọc, Cam, Xanh lá đậm)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    # Khởi tạo khung vẽ 1 hàng 2 cột
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # --- BIỂU ĐỒ 1: PSNR ---
    bars1 = ax1.bar(models, psnr_scores, color=colors, width=0.6)
    ax1.set_title('So sánh chỉ số PSNR (Cao hơn là tốt hơn)', fontsize=14, fontweight='bold', pad=15)
    ax1.set_ylabel('PSNR (dB)', fontsize=12)
    ax1.set_ylim(0, 30) # Cố định trục Y để dễ nhìn
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    # Ghi số liệu lên đỉnh cột PSNR
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, yval + 0.5, f'{yval:.2f}', 
                 ha='center', va='bottom', fontsize=12, fontweight='bold')

    # --- BIỂU ĐỒ 2: SSIM ---
    bars2 = ax2.bar(models, ssim_scores, color=colors, width=0.6)
    ax2.set_title('So sánh chỉ số SSIM (Cao hơn là tốt hơn)', fontsize=14, fontweight='bold', pad=15)
    ax2.set_ylabel('SSIM', fontsize=12)
    ax2.set_ylim(0, 1.1)
    ax2.grid(axis='y', linestyle='--', alpha=0.7)

    # Ghi số liệu lên đỉnh cột SSIM
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f'{yval:.4f}', 
                 ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Thêm tiêu đề tổng
    plt.suptitle('ĐÁNH GIÁ ĐỊNH LƯỢNG CÁC KIẾN TRÚC TÔ MÀU ẢNH', fontsize=18, fontweight='bold', y=1.02)
    plt.tight_layout()

    # Lưu hình ảnh
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)
    save_path = os.path.join(Config.RESULTS_DIR, 'model_comparison_chart.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print("\n" + "="*50)
    print(f" THÀNH CÔNG! Đã xuất biểu đồ chuyên nghiệp.")
    print(f" Hãy mở file: {save_path} và dán thẳng vào Slide!")
    print("="*50)

if __name__ == '__main__':
    plot_comparison_charts()