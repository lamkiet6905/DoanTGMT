"""
model.py - Kiến trúc U-Net cho bài toán Tô màu ảnh (TC3)
===========================================================
Module này xây dựng mạng U-Net (Ronneberger et al., 2015) được thiết kế
riêng cho bài toán Image Colorization:
    - Đầu vào: 1 kênh (L - độ sáng grayscale)
    - Đầu ra: 2 kênh (a, b - thông tin màu sắc)

Kiến trúc U-Net:
    ┌─────────────────────────────────────────────────┐
    │                    U-Net                         │
    │                                                  │
    │  Encoder (Mã hóa)         Decoder (Giải mã)     │
    │  ┌──────────┐             ┌──────────┐          │
    │  │ 1 → 64   │────────────│ 64 → 2   │ Output   │
    │  │ MaxPool   │            │ UpConv   │          │
    │  │ 64 → 128  │───────────│ 128→ 64  │          │
    │  │ MaxPool   │            │ UpConv   │          │
    │  │ 128 → 256 │──────────│ 256→ 128 │          │
    │  │ MaxPool   │            │ UpConv   │          │
    │  │ 256 → 512 │─────────│ 512→ 256 │          │
    │  │ MaxPool   │            │ UpConv   │          │
    │  └──────┬───┘            └────┬─────┘          │
    │         │   Bottleneck        │                  │
    │         └──── 512 → 1024 ─────┘                  │
    └─────────────────────────────────────────────────┘
    
    Mũi tên ngang (───) = Skip Connections

Tác giả: Kiet
Đồ án: Tô màu ảnh đen trắng - Buổi 3, 4
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Khối Convolution cơ bản của U-Net (Double Convolution).

    Mỗi khối gồm 2 lớp Conv2d liên tiếp, mỗi lớp đi kèm với:
        - BatchNorm2d: Chuẩn hóa đầu ra, giúp training ổn định hơn
        - ReLU: Hàm kích hoạt phi tuyến, giúp mạng học các đặc trưng phức tạp

    Cấu trúc: Conv3x3 → BN → ReLU → Conv3x3 → BN → ReLU

    Args:
        in_channels (int): Số kênh đầu vào.
        out_channels (int): Số kênh đầu ra.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super(ConvBlock, self).__init__()

        self.conv_block = nn.Sequential(
            # Lớp Conv thứ 1: Biến đổi số kênh từ in → out
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            # Lớp Conv thứ 2: Giữ nguyên số kênh out → out
            # Mục đích: Tăng khả năng trích xuất đặc trưng (feature extraction)
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Lan truyền thuận qua khối Double Convolution."""
        return self.conv_block(x)


class Encoder(nn.Module):
    """
    Phần Encoder (Mã hóa) của U-Net.

    Encoder có nhiệm vụ trích xuất đặc trưng (feature extraction) từ ảnh đầu vào.
    Qua mỗi tầng, ảnh được giảm kích thước (downsampling) nhưng tăng số kênh,
    giúp mạng học các đặc trưng từ chi tiết (low-level) đến tổng quát (high-level).

    Cấu trúc Encoder:
        Tầng 1: 1 kênh → 64 kênh   (256x256 → 128x128)  - Đặc trưng cạnh, biên
        Tầng 2: 64 kênh → 128 kênh  (128x128 → 64x64)    - Đặc trưng texture
        Tầng 3: 128 kênh → 256 kênh (64x64 → 32x32)      - Đặc trưng hình dạng
        Tầng 4: 256 kênh → 512 kênh (32x32 → 16x16)      - Đặc trưng ngữ cảnh

    Args:
        in_channels (int): Số kênh đầu vào (1 cho kênh L).
    """

    def __init__(self, in_channels: int = 1):
        super(Encoder, self).__init__()

        # MaxPool2d: Giảm kích thước spatial đi 2 lần (downsampling)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Tầng 1: Trích xuất đặc trưng cơ bản (cạnh, biên, gradient)
        # Input: (1, 256, 256) → Output: (64, 256, 256) → Pool: (64, 128, 128)
        self.enc1 = ConvBlock(in_channels, 64)

        # Tầng 2: Trích xuất đặc trưng texture (kết cấu bề mặt)
        # Input: (64, 128, 128) → Output: (128, 128, 128) → Pool: (128, 64, 64)
        self.enc2 = ConvBlock(64, 128)

        # Tầng 3: Trích xuất đặc trưng hình dạng (shape, pattern)
        # Input: (128, 64, 64) → Output: (256, 64, 64) → Pool: (256, 32, 32)
        self.enc3 = ConvBlock(128, 256)

        # Tầng 4: Trích xuất đặc trưng ngữ cảnh (semantic context)
        # Input: (256, 32, 32) → Output: (512, 32, 32) → Pool: (512, 16, 16)
        self.enc4 = ConvBlock(256, 512)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Lan truyền thuận qua Encoder.

        Args:
            x: Tensor đầu vào, shape (B, 1, 256, 256).

        Returns:
            tuple: (features, pooled)
                - features: List các feature maps [e1, e2, e3, e4] cho skip connections
                - pooled: Feature map sau pooling cuối, đưa vào bottleneck
        """
        # Tầng 1
        e1 = self.enc1(x)       # (B, 64, 256, 256)
        p1 = self.pool(e1)      # (B, 64, 128, 128)

        # Tầng 2
        e2 = self.enc2(p1)      # (B, 128, 128, 128)
        p2 = self.pool(e2)      # (B, 128, 64, 64)

        # Tầng 3
        e3 = self.enc3(p2)      # (B, 256, 64, 64)
        p3 = self.pool(e3)      # (B, 256, 32, 32)

        # Tầng 4
        e4 = self.enc4(p3)      # (B, 512, 32, 32)
        p4 = self.pool(e4)      # (B, 512, 16, 16)

        # Trả về feature maps cho skip connections và đầu ra cuối
        return [e1, e2, e3, e4], p4


class Decoder(nn.Module):
    """
    Phần Decoder (Giải mã) của U-Net.

    Decoder có nhiệm vụ khôi phục lại kích thước ảnh ban đầu từ feature maps
    đã được nén bởi Encoder. Đặc biệt, Decoder sử dụng Skip Connections
    để kết hợp thông tin chi tiết từ Encoder với thông tin ngữ cảnh từ Bottleneck.

    Skip Connections:
        - Nối (concatenate) feature maps từ Encoder vào Decoder ở cùng tầng
        - Giúp khôi phục thông tin chi tiết bị mất trong quá trình downsampling
        - Là điểm mấu chốt giúp U-Net vượt trội trong các bài toán pixel-wise

    Cấu trúc Decoder:
        Tầng 1: 1024 → 512 kênh (16x16 → 32x32)   + skip từ enc4
        Tầng 2: 512 → 256 kênh  (32x32 → 64x64)   + skip từ enc3
        Tầng 3: 256 → 128 kênh  (64x64 → 128x128)  + skip từ enc2
        Tầng 4: 128 → 64 kênh   (128x128 → 256x256) + skip từ enc1

    Args:
        out_channels (int): Số kênh đầu ra (2 cho kênh a, b).
    """

    def __init__(self, out_channels: int = 2):
        super(Decoder, self).__init__()

        # Upsampling bằng ConvTranspose2d (Transposed Convolution)
        # Tăng kích thước spatial lên 2 lần, giảm số kênh đi 2 lần

        # Tầng 1: Upscale từ bottleneck
        # (B, 1024, 16, 16) → (B, 512, 32, 32) → concat với enc4 → (B, 1024, 32, 32)
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(1024, 512)  # 512 (up) + 512 (skip) = 1024

        # Tầng 2: Khôi phục đặc trưng hình dạng
        # (B, 512, 32, 32) → (B, 256, 64, 64) → concat với enc3 → (B, 512, 64, 64)
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(512, 256)   # 256 (up) + 256 (skip) = 512

        # Tầng 3: Khôi phục đặc trưng texture
        # (B, 256, 64, 64) → (B, 128, 128, 128) → concat với enc2 → (B, 256, 128, 128)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(256, 128)   # 128 (up) + 128 (skip) = 256

        # Tầng 4: Khôi phục chi tiết ở độ phân giải cao nhất
        # (B, 128, 128, 128) → (B, 64, 256, 256) → concat với enc1 → (B, 128, 256, 256)
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(128, 64)    # 64 (up) + 64 (skip) = 128

        # Lớp Conv cuối cùng: Chuyển từ 64 kênh → 2 kênh (a, b)
        # Sử dụng Tanh để giới hạn đầu ra trong khoảng [-1, 1]
        # vì kênh ab đã được chuẩn hóa về [-1, 1]
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, out_channels, kernel_size=1),
            nn.Tanh()  # Đầu ra [-1, 1] khớp với chuẩn hóa ab/128
        )

    def forward(self, x: torch.Tensor, encoder_features: list) -> torch.Tensor:
        """
        Lan truyền thuận qua Decoder với Skip Connections.

        Args:
            x: Feature map từ Bottleneck, shape (B, 1024, 16, 16).
            encoder_features: List [e1, e2, e3, e4] từ Encoder.

        Returns:
            Tensor đầu ra, shape (B, 2, 256, 256) - kênh ab dự đoán.
        """
        e1, e2, e3, e4 = encoder_features

        # Tầng 1: Upsample + Skip Connection từ enc4
        x = self.up1(x)                        # (B, 512, 32, 32)
        x = torch.cat([x, e4], dim=1)          # (B, 1024, 32, 32) - Nối theo kênh
        x = self.dec1(x)                        # (B, 512, 32, 32)

        # Tầng 2: Upsample + Skip Connection từ enc3
        x = self.up2(x)                        # (B, 256, 64, 64)
        x = torch.cat([x, e3], dim=1)          # (B, 512, 64, 64)
        x = self.dec2(x)                        # (B, 256, 64, 64)

        # Tầng 3: Upsample + Skip Connection từ enc2
        x = self.up3(x)                        # (B, 128, 128, 128)
        x = torch.cat([x, e2], dim=1)          # (B, 256, 128, 128)
        x = self.dec3(x)                        # (B, 128, 128, 128)

        # Tầng 4: Upsample + Skip Connection từ enc1
        x = self.up4(x)                        # (B, 64, 256, 256)
        x = torch.cat([x, e1], dim=1)          # (B, 128, 256, 256)
        x = self.dec4(x)                        # (B, 64, 256, 256)

        # Lớp cuối: Tạo đầu ra 2 kênh (a, b) với giá trị [-1, 1]
        output = self.final_conv(x)             # (B, 2, 256, 256)

        return output


class UNetColorizer(nn.Module):
    """
    Mạng U-Net hoàn chỉnh cho bài toán Tô màu ảnh (Image Colorization).

    Kiến trúc tổng quan:
        Input (L channel) → Encoder → Bottleneck → Decoder → Output (ab channels)
                              ↓                       ↑
                          Skip Connections ──────────┘

    Mạng nhận vào ảnh grayscale (kênh L) và dự đoán 2 kênh màu (a, b)
    trong không gian màu Lab. Kết hợp L gốc với ab dự đoán sẽ tạo ra
    ảnh màu hoàn chỉnh.

    Tổng quan tham số:
        - Encoder: 4 tầng downsampling (1 → 64 → 128 → 256 → 512)
        - Bottleneck: 512 → 1024
        - Decoder: 4 tầng upsampling (1024 → 512 → 256 → 128 → 64 → 2)
        - Skip Connections: 4 kết nối ngang giữa Encoder và Decoder

    Args:
        in_channels (int): Số kênh đầu vào (mặc định 1 cho kênh L).
        out_channels (int): Số kênh đầu ra (mặc định 2 cho kênh a, b).
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 2):
        super(UNetColorizer, self).__init__()

        # Phần Encoder: Trích xuất đặc trưng, giảm kích thước dần
        self.encoder = Encoder(in_channels)

        # Phần Bottleneck: Cầu nối giữa Encoder và Decoder
        # Xử lý feature map ở kích thước nhỏ nhất (16x16)
        # Chứa thông tin ngữ cảnh tổng quát nhất của ảnh
        # Input: (B, 512, 16, 16) → Output: (B, 1024, 16, 16)
        self.bottleneck = ConvBlock(512, 1024)

        # Phần Decoder: Khôi phục kích thước ảnh, tạo đầu ra màu
        self.decoder = Decoder(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Lan truyền thuận toàn bộ mạng U-Net.

        Quy trình:
            1. Encoder trích xuất đặc trưng ở nhiều mức độ
            2. Bottleneck xử lý ở mức trừu tượng cao nhất
            3. Decoder khôi phục ảnh với skip connections

        Args:
            x: Ảnh grayscale (kênh L), shape (B, 1, 256, 256).

        Returns:
            Tensor kênh ab dự đoán, shape (B, 2, 256, 256), giá trị [-1, 1].
        """
        # Bước 1: Encoder - Trích xuất đặc trưng đa tầng
        encoder_features, x = self.encoder(x)

        # Bước 2: Bottleneck - Xử lý ở mức trừu tượng cao nhất
        x = self.bottleneck(x)

        # Bước 3: Decoder - Khôi phục ảnh với skip connections
        x = self.decoder(x, encoder_features)

        return x


def count_parameters(model: nn.Module) -> int:
    """
    Đếm tổng số tham số có thể huấn luyện của model.

    Args:
        model: Mạng neural PyTorch.

    Returns:
        int: Tổng số tham số trainable.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # Test kiến trúc model
    print("🧪 KIỂM TRA KIẾN TRÚC U-NET")
    print("-" * 40)

    model = UNetColorizer(in_channels=1, out_channels=2)

    # Tạo input giả để test
    dummy_input = torch.randn(2, 1, 256, 256)  # Batch=2, 1 kênh, 256x256
    output = model(dummy_input)

    print(f"  Input shape  : {dummy_input.shape}")
    print(f"  Output shape : {output.shape}")
    print(f"  Tổng tham số : {count_parameters(model):,}")
    print(f"  Output range : [{output.min().item():.4f}, {output.max().item():.4f}]")
    print("  ✅ Kiến trúc U-Net hoạt động chính xác!")
