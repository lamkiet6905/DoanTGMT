"""
discriminator.py - Mạng Cảnh sát (PatchGAN Discriminator) cho đồ án Pix2Pix GAN
=============================================================================
Module này xây dựng mạng Discriminator làm nhiệm vụ phân biệt ảnh tô màu 
là "Thật" (tập dữ liệu gốc) hay "Giả" (do U-Net sinh ra).

Kiến trúc PatchGAN: Thay vì chấm điểm toàn bộ bức ảnh, mạng này sẽ chia nhỏ 
ảnh thành các vùng (patches) kích thước 70x70 để chấm điểm chi tiết, ép 
Generator phải xử lý tốt cả cấu trúc viền lẫn bề mặt texture.

Đầu vào: 3 kênh (1 kênh L + 2 kênh ab)
Đầu ra: Ma trận xác định Thật/Giả cho từng vùng ảnh.
"""

import torch
import torch.nn as nn


class DiscriminatorBlock(nn.Module):
    """Một khối Convoluton tiêu chuẩn cho Discriminator: Conv -> BatchNorm -> LeakyReLU"""
    def __init__(self, in_channels, out_channels, stride=2):
        super(DiscriminatorBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class PatchGANDiscriminator(nn.Module):
    """
    Kiến trúc PatchGAN Discriminator (70x70) nhận vào cặp kênh (L, ab).
    """
    def __init__(self, in_channels=3): # 1 kênh L + 2 kênh ab = 3 kênh
        super(PatchGANDiscriminator, self).__init__()

        # Tầng 1: Không dùng BatchNorm theo bài báo gốc Pix2Pix
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # Tầng 2, 3, 4: Trích xuất đặc trưng không gian màu sắc
        self.model = nn.Sequential(
            DiscriminatorBlock(64, 128, stride=2),
            DiscriminatorBlock(128, 256, stride=2),
            DiscriminatorBlock(256, 512, stride=1), # Giữ nguyên kích thước ở tầng cuối
        )

        # Tầng 5: Xuất ra ma trận chấm điểm Thật/Giả (Giá trị xác suất)
        self.final = nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)

    def forward(self, L, ab):
        # Nối kênh L và kênh ab theo chiều sâu (channels) để kiểm tra tính logic của màu sắc
        x = torch.cat([L, ab], dim=1) # Shape: (B, 3, 256, 256)
        x = self.initial(x)
        x = self.model(x)
        return self.final(x) # Output shape: (B, 1, 30, 30)


if __name__ == '__main__':
    # Test kiến trúc Discriminator
    print("🧪 KIỂM TRA KIẾN TRÚC PATCHGAN DISCRIMINATOR")
    print("-" * 50)
    disc = PatchGANDiscriminator()
    dummy_L = torch.randn(2, 1, 256, 256)
    dummy_ab = torch.randn(2, 2, 256, 256)
    out = disc(dummy_L, dummy_ab)
    print(f"  Input L shape  : {dummy_L.shape}")
    print(f"  Input ab shape : {dummy_ab.shape}")
    print(f"  Output matrix  : {out.shape} -> Bản đồ chấm điểm 30x30 patches thành công!")