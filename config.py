"""
config.py - Cấu hình tham số cho đồ án Tô màu ảnh (Image Colorization)
=========================================================================
File này chứa tất cả các hằng số và tham số huấn luyện, giúp dễ dàng
thay đổi cấu hình mà không cần sửa code ở các module khác.

Tác giả: Kiet
Đồ án: Tô màu ảnh đen trắng - Buổi 3, 4
"""

import os
import torch


class Config:
    """
    Lớp cấu hình chứa toàn bộ hyperparameters và đường dẫn.

    Attributes:
        DATASET_DIR (str): Đường dẫn đến thư mục chứa dataset ảnh màu.
        RESULTS_DIR (str): Đường dẫn lưu kết quả inference (so sánh ảnh).
        CHECKPOINT_DIR (str): Đường dẫn lưu model và history.
        IMAGE_SIZE (int): Kích thước ảnh sau khi resize (256x256).
        BATCH_SIZE (int): Số lượng ảnh trong mỗi batch.
        NUM_EPOCHS (int): Số epoch huấn luyện.
        LEARNING_RATE (float): Tốc độ học cho Adam Optimizer.
        TRAIN_RATIO (float): Tỷ lệ dữ liệu dùng để huấn luyện (80%).
        VAL_RATIO (float): Tỷ lệ dữ liệu dùng để validation (10%).
        TEST_RATIO (float): Tỷ lệ dữ liệu dùng để test (10%).
        NUM_WORKERS (int): Số luồng đọc dữ liệu song song.
        DEVICE (torch.device): Thiết bị tính toán (GPU nếu có, ngược lại CPU).
    """

    # ======================== ĐƯỜNG DẪN ========================
    DATASET_DIR = r'C:\Users\Kiet\Dataset_TGMT'
    RESULTS_DIR = r'C:\Users\Kiet\Project_Results'
    CHECKPOINT_DIR = r'C:\Users\Kiet\Project_Results\checkpoints'

    # ======================== KÍCH THƯỚC ẢNH ========================
    IMAGE_SIZE = 256  # Resize ảnh về 256x256 pixels

    # ======================== HYPERPARAMETERS ========================
    BATCH_SIZE = 4
    NUM_EPOCHS = 50
    LEARNING_RATE = 2e-4  # Tốc độ học phù hợp cho Adam

    # ======================== CHIA DỮ LIỆU ========================
    TRAIN_RATIO = 0.80  # 80% cho Training
    VAL_RATIO = 0.10    # 10% cho Validation
    TEST_RATIO = 0.10   # 10% cho Test

    # ======================== DATALOADER ========================
    NUM_WORKERS = 4  # Số luồng song song để đọc dữ liệu

    # ======================== THIẾT BỊ ========================
    # Tự động phát hiện GPU (CUDA) - Asus TUF F15 có GPU NVIDIA
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ======================== ĐƯỜNG DẪN FILE ========================
    BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, 'best_model.pth')
    HISTORY_PATH = os.path.join(CHECKPOINT_DIR, 'history.csv')

    # ======================== INFERENCE ========================
    NUM_TEST_SAMPLES = 10  # Số ảnh test để hiển thị kết quả

    # ======================== ĐỊNH DẠNG ẢNH HỖ TRỢ ========================
    SUPPORTED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')

    @classmethod
    def create_directories(cls):
        """Tạo các thư mục cần thiết nếu chưa tồn tại."""
        os.makedirs(cls.RESULTS_DIR, exist_ok=True)
        os.makedirs(cls.CHECKPOINT_DIR, exist_ok=True)

    @classmethod
    def print_config(cls):
        """In ra toàn bộ cấu hình hiện tại để kiểm tra."""
        print("=" * 60)
        print("  CẤU HÌNH ĐỒ ÁN TÔ MÀU ẢNH (IMAGE COLORIZATION)")
        print("=" * 60)
        print(f"  Dataset       : {cls.DATASET_DIR}")
        print(f"  Kết quả       : {cls.RESULTS_DIR}")
        print(f"  Checkpoint    : {cls.CHECKPOINT_DIR}")
        print(f"  Kích thước ảnh: {cls.IMAGE_SIZE}x{cls.IMAGE_SIZE}")
        print(f"  Batch size    : {cls.BATCH_SIZE}")
        print(f"  Epochs        : {cls.NUM_EPOCHS}")
        print(f"  Learning rate : {cls.LEARNING_RATE}")
        print(f"  Train/Val/Test: {cls.TRAIN_RATIO}/{cls.VAL_RATIO}/{cls.TEST_RATIO}")
        print(f"  Device        : {cls.DEVICE}")
        print(f"  GPU available : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU name      : {torch.cuda.get_device_name(0)}")
        print("=" * 60)
