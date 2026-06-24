"""
dataset.py - Dataset & DataLoader cho đồ án Tô màu ảnh
========================================================
Module này xử lý việc:
  1. Đọc ảnh màu từ thư mục dataset
  2. Áp dụng Data Augmentation bằng Albumentations (TC2)
  3. Chuyển đổi sang không gian màu Lab
  4. Tách kênh L (đầu vào) và kênh ab (đầu ra mục tiêu)

Không gian màu Lab:
  - L (Lightness): Độ sáng, giá trị [0, 100] → chuẩn hóa về [0, 1]
  - a: Trục màu xanh lá - đỏ, giá trị [-128, 127] → chuẩn hóa về [-1, 1]
  - b: Trục màu xanh dương - vàng, giá trị [-128, 127] → chuẩn hóa về [-1, 1]

Tác giả: Kiet
Đồ án: Tô màu ảnh đen trắng - Buổi 3, 4
"""

import os
import numpy as np
from PIL import Image
from skimage.color import rgb2lab
import albumentations as A
from torch.utils.data import Dataset, DataLoader, random_split
import torch

from config import Config


class ColorizationDataset(Dataset):
    """
    Dataset class cho bài toán tô màu ảnh (Image Colorization).

    Quy trình xử lý mỗi ảnh:
        1. Đọc ảnh RGB từ file
        2. Áp dụng Augmentation (HorizontalFlip, Rotate) - TC2
        3. Chuyển RGB → Lab color space
        4. Tách kênh L (1 kênh, input) và ab (2 kênh, target)
        5. Chuẩn hóa giá trị về phạm vi phù hợp cho mạng neural

    Args:
        image_dir (str): Đường dẫn thư mục chứa ảnh.
        image_size (int): Kích thước ảnh sau khi resize.
        augment (bool): Có áp dụng augmentation hay không (True cho train).
    """

    def __init__(self, image_dir: str, image_size: int = 256, augment: bool = True):
        super().__init__()
        self.image_dir = image_dir
        self.image_size = image_size
        self.augment = augment

        # Thu thập tất cả đường dẫn ảnh hợp lệ
        self.image_paths = self._collect_image_paths()
        print(f"  → Tìm thấy {len(self.image_paths)} ảnh trong '{image_dir}'")

        # Khởi tạo pipeline augmentation bằng Albumentations (TC2)
        self.transform = self._build_augmentation_pipeline()

    def _collect_image_paths(self) -> list:
        """
        Quét thư mục dataset và thu thập đường dẫn các file ảnh.

        Returns:
            list: Danh sách đường dẫn tuyệt đối đến các file ảnh.
        """
        paths = []
        for filename in sorted(os.listdir(self.image_dir)):
            if filename.lower().endswith(Config.SUPPORTED_EXTENSIONS):
                full_path = os.path.join(self.image_dir, filename)
                paths.append(full_path)
        return paths

    def _build_augmentation_pipeline(self) -> A.Compose:
        """
        Xây dựng pipeline Data Augmentation sử dụng Albumentations (TC2).

        Các phép biến đổi được áp dụng:
            - Resize: Đưa ảnh về kích thước chuẩn 256x256
            - HorizontalFlip: Lật ảnh theo chiều ngang (p=0.5)
            - Rotate: Xoay ảnh ngẫu nhiên trong khoảng ±15 độ (p=0.5)

        Returns:
            A.Compose: Pipeline augmentation đã cấu hình.
        """
        if self.augment:
            # Pipeline cho tập TRAIN: có augmentation
            transform = A.Compose([
                A.Resize(self.image_size, self.image_size),
                A.HorizontalFlip(p=0.5),       # Lật ngang ngẫu nhiên
                A.Rotate(limit=15, p=0.5),      # Xoay nhẹ ±15 độ
            ])
        else:
            # Pipeline cho tập VAL/TEST: chỉ resize, KHÔNG augmentation
            transform = A.Compose([
                A.Resize(self.image_size, self.image_size),
            ])
        return transform

    def _rgb_to_lab_tensors(self, image_rgb: np.ndarray):
        """
        Chuyển đổi ảnh RGB sang không gian màu Lab và tách các kênh.

        Quá trình chuyển đổi:
            RGB [0,255] → Lab → L [0,100], a [-128,127], b [-128,127]
            → Chuẩn hóa: L/50 - 1 → [-1,1], ab/128 → [-1,1]

        Args:
            image_rgb (np.ndarray): Ảnh RGB, shape (H, W, 3), dtype uint8.

        Returns:
            tuple: (L_tensor, ab_tensor)
                - L_tensor: Tensor kênh L, shape (1, H, W), giá trị [-1, 1]
                - ab_tensor: Tensor kênh ab, shape (2, H, W), giá trị [-1, 1]
        """
        # Chuẩn hóa ảnh RGB về [0, 1] cho skimage
        image_float = image_rgb.astype(np.float32) / 255.0

        # Chuyển đổi RGB → Lab
        image_lab = rgb2lab(image_float).astype(np.float32)

        # Tách kênh L và chuẩn hóa về [-1, 1]
        # L gốc: [0, 100] → L/50 - 1 → [-1, 1]
        L = image_lab[:, :, 0:1]  # Shape: (H, W, 1)
        L = (L / 50.0) - 1.0

        # Tách kênh ab và chuẩn hóa về [-1, 1]
        # ab gốc: [-128, 127] → ab/128 → [-1, 1]
        ab = image_lab[:, :, 1:3]  # Shape: (H, W, 2)
        ab = ab / 128.0

        # Chuyển từ (H, W, C) sang (C, H, W) cho PyTorch
        L_tensor = torch.from_numpy(L.transpose(2, 0, 1))    # (1, H, W)
        ab_tensor = torch.from_numpy(ab.transpose(2, 0, 1))  # (2, H, W)

        return L_tensor, ab_tensor

    def __len__(self) -> int:
        """Trả về tổng số ảnh trong dataset."""
        return len(self.image_paths)

    def __getitem__(self, index: int):
        """
        Lấy một mẫu dữ liệu theo index.

        Args:
            index (int): Chỉ số của ảnh cần lấy.

        Returns:
            tuple: (L, ab)
                - L: Tensor kênh L (grayscale input), shape (1, 256, 256)
                - ab: Tensor kênh ab (color target), shape (2, 256, 256)
        """
        # Bước 1: Đọc ảnh RGB
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert('RGB')
        image_np = np.array(image)

        # Bước 2: Áp dụng Augmentation (TC2)
        augmented = self.transform(image=image_np)
        image_np = augmented['image']

        # Bước 3: Chuyển RGB → Lab và tách kênh L, ab
        L, ab = self._rgb_to_lab_tensors(image_np)

        return L, ab


class DataManager:
    """
    Quản lý việc chia dữ liệu và tạo DataLoader.

    Chia dataset thành 3 tập:
        - Train (80%): Dùng để huấn luyện model
        - Validation (10%): Dùng để đánh giá trong quá trình train
        - Test (10%): Dùng để đánh giá cuối cùng và tạo kết quả

    Args:
        config (Config): Đối tượng cấu hình chứa các tham số.
    """

    def __init__(self, config: type = Config):
        self.config = config
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.test_dataset = None

    def prepare_data(self):
        """
        Chuẩn bị dữ liệu: tạo dataset, chia tập, và tạo DataLoader.

        Quy trình:
            1. Tạo dataset đầy đủ từ thư mục ảnh
            2. Chia thành Train/Val/Test theo tỷ lệ 80/10/10
            3. Tạo DataLoader cho mỗi tập với cấu hình phù hợp

        Returns:
            tuple: (train_loader, val_loader, test_loader)
        """
        print("\n📂 CHUẨN BỊ DỮ LIỆU")
        print("-" * 40)

        # Tạo dataset với augmentation cho toàn bộ ảnh
        full_dataset = ColorizationDataset(
            image_dir=self.config.DATASET_DIR,
            image_size=self.config.IMAGE_SIZE,
            augment=True  # Augmentation sẽ được bật/tắt theo tập
        )

        # Tính số lượng ảnh cho mỗi tập
        total = len(full_dataset)
        train_size = int(total * self.config.TRAIN_RATIO)
        val_size = int(total * self.config.VAL_RATIO)
        test_size = total - train_size - val_size  # Phần còn lại cho Test

        print(f"  → Tổng ảnh   : {total}")
        print(f"  → Train      : {train_size} ({self.config.TRAIN_RATIO*100:.0f}%)")
        print(f"  → Validation : {val_size} ({self.config.VAL_RATIO*100:.0f}%)")
        print(f"  → Test       : {test_size} ({self.config.TEST_RATIO*100:.0f}%)")

        # Chia dataset ngẫu nhiên với seed cố định để tái tạo kết quả
        generator = torch.Generator().manual_seed(42)
        train_dataset, val_dataset, test_dataset = random_split(
            full_dataset, [train_size, val_size, test_size],
            generator=generator
        )

        # Lưu test_dataset để dùng cho inference sau này
        self.test_dataset = test_dataset

        # Tạo DataLoader cho mỗi tập
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=True,              # Xáo trộn dữ liệu train
            num_workers=self.config.NUM_WORKERS,
            pin_memory=True,           # Tăng tốc chuyển dữ liệu lên GPU
            drop_last=True             # Bỏ batch cuối nếu không đủ
        )

        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False,             
            num_workers=self.config.NUM_WORKERS,
            pin_memory=True
        )

        self.test_loader = DataLoader(
            test_dataset,
            batch_size=1,              
            shuffle=False,
            num_workers=0
        )

        print(f"  → Train batches: {len(self.train_loader)}")
        print(f"  → Val batches  : {len(self.val_loader)}")
        print(f"  → Test batches : {len(self.test_loader)}")

        return self.train_loader, self.val_loader, self.test_loader