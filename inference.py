"""
inference.py - Hàm Inference & Trực quan hóa kết quả (Buổi 5)
===============================================================
Module này thực hiện:
    1. Load model tốt nhất đã huấn luyện
    2. Chọn ngẫu nhiên ảnh từ tập Test
    3. Tô màu ảnh bằng model
    4. Tính toán chỉ số đánh giá PSNR / SSIM cho từng ảnh và toàn tập
    5. Lưu kết quả so sánh: Ảnh xám | Ảnh dự đoán | Ảnh gốc

Tác giả: Kiet
Đồ án: Tô màu ảnh đen trắng - Buổi 5 hoàn thiện chỉ số
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # Dùng backend không cần GUI (phù hợp khi chạy trên server)
import matplotlib.pyplot as plt
from skimage.color import lab2rgb

# ====== TÍCH HỢP BỘ ĐO METRIC CHUẨN QUỐC TẾ ======
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim

from config import Config


class Inferencer:
    """
    Lớp thực hiện Inference (dự đoán) và trực quan hóa kết quả tô màu.

    Quy trình Inference:
        1. Nhận ảnh grayscale (kênh L) từ tập Test
        2. Đưa qua model U-Net để dự đoán kênh ab
        3. Ghép kênh L gốc + kênh ab dự đoán → ảnh Lab hoàn chỉnh
        4. Chuyển Lab → RGB để hiển thị
        5. Tính toán PSNR và SSIM đối chứng với Ground Truth
        6. Lưu ảnh so sánh 3 cột: Grayscale | Predicted | Ground Truth
    """

    def __init__(self, model: torch.nn.Module, config: type = Config):
        self.model = model.to(config.DEVICE)
        self.model.eval()  # Chuyển sang chế độ evaluation
        self.config = config
        self.device = config.DEVICE

    def _denormalize_lab(self, L: np.ndarray, ab: np.ndarray) -> np.ndarray:
        """
        Chuyển đổi ngược từ giá trị chuẩn hóa về không gian Lab gốc.
        """
        # Denormalize kênh L: [-1, 1] → [0, 100]
        L_orig = (L + 1.0) * 50.0

        # Denormalize kênh ab: [-1, 1] → [-128, 128]
        ab_orig = ab * 128.0

        # Ghép thành ảnh Lab hoàn chỉnh (H, W, 3)
        lab_image = np.concatenate([L_orig, ab_orig], axis=2)

        return lab_image

    def _lab_to_rgb(self, lab_image: np.ndarray) -> np.ndarray:
        """
        Chuyển đổi ảnh từ Lab sang RGB để hiển thị.
        """
        rgb = lab2rgb(lab_image)  # skimage tự clip về [0, 1]
        return rgb

    @torch.no_grad()
    def colorize_single(self, L_tensor: torch.Tensor) -> np.ndarray:
        """
        Tô màu cho một ảnh grayscale đơn lẻ.
        """
        L_tensor = L_tensor.to(self.device)

        # Dự đoán kênh ab
        ab_pred = self.model(L_tensor)  # (1, 2, 256, 256)

        # Chuyển về numpy: (C, H, W) → (H, W, C)
        L_np = L_tensor[0].cpu().numpy().transpose(1, 2, 0)     # (256, 256, 1)
        ab_pred_np = ab_pred[0].detach().cpu().numpy().transpose(1, 2, 0)     # (256, 256, 2)

        # Denormalize và chuyển sang RGB sạch sẽ
        lab_image = self._denormalize_lab(L_np, ab_pred_np)
        rgb_image = self._lab_to_rgb(lab_image)

        return rgb_image

    def run_inference(self, test_loader, num_samples: int = 10):
        """
        Thực hiện Inference trên tập Test, tính toán metric và lưu kết quả so sánh.
        """
        print("\n" + "=" * 60)
        print("  🎨 INFERENCE - ĐÁNH GIÁ MÔ HÌNH TRÊN TẬP TEST")
        print("=" * 60)

        os.makedirs(self.config.RESULTS_DIR, exist_ok=True)

        # Khởi tạo danh sách lưu chỉ số để tính toán trung bình cộng
        all_psnr = []
        all_ssim = []

        count = 0
        for i, (L, ab_gt) in enumerate(test_loader):
            if count >= num_samples:
                break

            # ====== 1. Tô màu bằng Model ======
            L = L.to(self.device)
            with torch.no_grad():
                ab_pred = self.model(L)

            # ====== 2. Chuẩn bị ảnh để hiển thị ======

            # Kênh L (numpy) → ảnh grayscale
            L_np = L[0].cpu().numpy().transpose(1, 2, 0)        # (H, W, 1)

            # Ảnh grayscale để hiển thị: denormalize L về [0, 1]
            gray_display = (L_np[:, :, 0] + 1.0) / 2.0          # (H, W)

            # Ảnh dự đoán (Model output) - Đã xử lý .detach() an toàn
            ab_pred_np = ab_pred[0].detach().cpu().numpy().transpose(1, 2, 0)  # (H, W, 2)
            lab_pred = self._denormalize_lab(L_np, ab_pred_np)
            rgb_pred = np.clip(self._lab_to_rgb(lab_pred), 0, 1) # Clip dải [0, 1] phục vụ tính toán chỉ số

            # Ảnh gốc (Ground Truth)
            ab_gt_np = ab_gt[0].cpu().numpy().transpose(1, 2, 0)     # (H, W, 2)
            lab_gt = self._denormalize_lab(L_np, ab_gt_np)
            rgb_gt = np.clip(self._lab_to_rgb(lab_gt), 0, 1) # Clip dải [0, 1] phục vụ tính toán chỉ số

            # ====== 📊 TÍNH TOÁN METRIC CHO TỪNG ẢNH ======
            # data_range=1.0 vì ảnh đã được đưa về dải chuẩn [0, 1]
            current_psnr = calc_psnr(rgb_gt, rgb_pred, data_range=1.0)
            current_ssim = calc_ssim(rgb_gt, rgb_pred, data_range=1.0, channel_axis=-1)
            
            all_psnr.append(current_psnr)
            all_ssim.append(current_ssim)

            # ====== 3. Vẽ và lưu ảnh so sánh ======
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            # Cột 1: Ảnh grayscale (Input)
            axes[0].imshow(gray_display, cmap='gray')
            axes[0].set_title('Ảnh xám (Input)', fontsize=14, fontweight='bold')
            axes[0].axis('off')

            # Cột 2: Ảnh dự đoán (Hiển thị luôn chỉ số PSNR riêng của ảnh này)
            axes[1].imshow(rgb_pred)
            axes[1].set_title(f'Dự đoán (PSNR: {current_psnr:.2f}dB)', fontsize=14, fontweight='bold')
            axes[1].axis('off')

            # Cột 3: Ảnh gốc (Ground Truth)
            axes[2].imshow(rgb_gt)
            axes[2].set_title('Ảnh gốc (Ground Truth)', fontsize=14, fontweight='bold')
            axes[2].axis('off')

            # Đưa SSIM lên tiêu đề tổng của cụm ảnh so sánh
            plt.suptitle(f'Kết quả tô màu - Ảnh #{i+1} (SSIM: {current_ssim:.4f})', fontsize=16, fontweight='bold')
            plt.tight_layout()

            # Lưu ảnh
            save_path = os.path.join(self.config.RESULTS_DIR, f'result_{i+1:03d}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)

            print(f"  → Ảnh #{i+1:02d} xử lý xong | PSNR: {current_psnr:.2f} dB | SSIM: {current_ssim:.4f}")
            count += 1

        # ====== 📈 XUẤT KẾT QUẢ ĐÁNH GIÁ TRUNG BÌNH RA TERMINAL ======
        avg_psnr = sum(all_psnr) / len(all_psnr) if all_psnr else 0
        avg_ssim = sum(all_ssim) / len(all_ssim) if all_ssim else 0
        
        print("\n" + "=" * 60)
        print("  📊 KẾT QUẢ ĐÁNH GIÁ CHỈ SỐ TRUNG BÌNH (TẬP TEST)")
        print("-" * 60)
        print(f"  → PSNR trung bình (Độ nét & Khối tích): {avg_psnr:.2f} dB")
        print(f"  → SSIM trung bình (Tương đồng cấu trúc): {avg_ssim:.4f}")
        print("=" * 60)

    def create_grid_comparison(self, test_loader, num_samples: int = 10):
        """
        Tạo một ảnh lưới (grid) tổng hợp tất cả kết quả so sánh.
        """
        print("\n  📊 Tạo ảnh grid tổng hợp...")

        samples = []
        for i, (L, ab_gt) in enumerate(test_loader):
            if len(samples) >= num_samples:
                break

            L = L.to(self.device)
            with torch.no_grad():
                ab_pred = self.model(L)

            L_np = L[0].cpu().numpy().transpose(1, 2, 0)
            gray = (L_np[:, :, 0] + 1.0) / 2.0

            ab_pred_np = ab_pred[0].detach().cpu().numpy().transpose(1, 2, 0)
            lab_pred = self._denormalize_lab(L_np, ab_pred_np)
            rgb_pred = self._lab_to_rgb(lab_pred)

            ab_gt_np = ab_gt[0].cpu().numpy().transpose(1, 2, 0)
            lab_gt = self._denormalize_lab(L_np, ab_gt_np)
            rgb_gt = self._lab_to_rgb(lab_gt)

            samples.append((gray, rgb_pred, rgb_gt))

        # Vẽ grid
        n = len(samples)
        fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))

        if n == 1:
            axes = axes.reshape(1, -1)

        col_titles = ['Ảnh xám (Input)', 'Ảnh dự đoán (Model)', 'Ảnh gốc (Ground Truth)']

        for row in range(n):
            gray, pred, gt = samples[row]

            axes[row, 0].imshow(gray, cmap='gray')
            axes[row, 1].imshow(np.clip(pred, 0, 1))
            axes[row, 2].imshow(np.clip(gt, 0, 1))

            for col in range(3):
                axes[row, col].axis('off')
                if row == 0:
                    axes[row, col].set_title(col_titles[col], fontsize=12, fontweight='bold')

        plt.suptitle('TỔNG HỢP KẾT QUẢ TÔ MÀU ẢNH', fontsize=18, fontweight='bold', y=1.01)
        plt.tight_layout()

        grid_path = os.path.join(self.config.RESULTS_DIR, 'grid_comparison.png')
        plt.savefig(grid_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        print(f"  → Đã lưu grid tổng hợp: {grid_path}")