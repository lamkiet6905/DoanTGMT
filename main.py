"""
main.py - Entry Point cho đồ án Tô màu ảnh (Image Colorization)
================================================================
File chính điều phối toàn bộ pipeline:
    1. Cấu hình & Chuẩn bị thư mục
    2. Chuẩn bị dữ liệu (Dataset, DataLoader)
    3. Huấn luyện model (Training + Validation)
    4. Inference & Xuất kết quả so sánh

Cách chạy:
    python main.py

Tác giả: Kiet
Đồ án: Tô màu ảnh đen trắng - Buổi 3, 4, 5
"""

import sys
import os
import torch
import warnings

# [TỐI ƯU TỐC ĐỘ 1] Tự động tìm thuật toán Tích chập (Convolution) nhanh nhất 
# phù hợp với phần cứng phần cứng cấu hình RTX 2050 và kích thước ảnh cố định (256x256).
torch.backends.cudnn.benchmark = True

# Fix encoding cho Windows console (hỗ trợ tiếng Việt và emoji)
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

warnings.filterwarnings('ignore')  # Tắt cảnh báo không cần thiết

from config import Config
from dataset import DataManager
from trainer import Trainer
from inference import Inferencer


def main():
    """
    Hàm chính điều phối toàn bộ pipeline Image Colorization.

    Pipeline gồm 4 giai đoạn:
        Giai đoạn 1: Cấu hình → Kiểm tra thiết bị, tạo thư mục
        Giai đoạn 2: Dữ liệu → Load ảnh, augmentation, chia train/val/test
        Giai đoạn 3: Huấn luyện → Train U-Net, lưu best model
        Giai đoạn 4: Inference → Tô màu ảnh test, lưu kết quả so sánh
    """
    print("╔══════════════════════════════════════════════════════════╗")
    print("║       ĐỒ ÁN: TÔ MÀU ẢNH ĐEN TRẮNG                        ║")
    print("║       Image Colorization with U-Net + PyTorch            ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # ===============================================================
    # GIAI ĐOẠN 1: CẤU HÌNH
    # ===============================================================
    Config.create_directories()
    Config.print_config()

    # ===============================================================
    # GIAI ĐOẠN 2: CHUẨN BỊ DỮ LIỆU
    # ===============================================================
    data_manager = DataManager(Config)
    train_loader, val_loader, test_loader = data_manager.prepare_data()

    # ===============================================================
    # GIAI ĐOẠN 3: HUẤN LUYỆN MODEL
    # ===============================================================
    trainer = Trainer(Config)
    trainer.train(train_loader, val_loader)

    # ===============================================================
    # GIAI ĐOẠN 4: INFERENCE & XUẤT KẾT QUẢ
    # ===============================================================
    print("\n LOAD MODEL TỐT NHẤT CHO INFERENCE")
    print("-" * 40)
    best_model = trainer.load_best_model()

    inferencer = Inferencer(best_model, Config)

    # Xuất kết quả từng ảnh riêng lẻ
    inferencer.run_inference(
        test_loader,
        num_samples=Config.NUM_TEST_SAMPLES
    )

    # Xuất ảnh grid tổng hợp (tiện cho báo cáo)
    inferencer.create_grid_comparison(
        test_loader,
        num_samples=Config.NUM_TEST_SAMPLES
    )

    # ===============================================================
    # TỔNG KẾT
    # ===============================================================
    print("\n" + "=" * 60)
    print("   HOÀN TẤT TOÀN BỘ PIPELINE!")
    print("=" * 60)
    print(f"   Kết quả ảnh     : {Config.RESULTS_DIR}")
    print(f"   Model tốt nhất  : {Config.BEST_MODEL_PATH}")
    print(f"   Lịch sử Loss    : {Config.HISTORY_PATH}")
    print("=" * 60)


if __name__ == '__main__':
    main()