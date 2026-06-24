"""
trainer.py - Vòng lặp huấn luyện Pix2Pix GAN cho đồ án Tô màu ảnh (Bản tối thượng)
=============================================================================
Module này thay thế luồng hồi quy cũ bằng thuật toán học đối kháng (GAN):
    1. Huấn luyện Discriminator nhận diện ảnh màu gốc (Thật) và ảnh U-Net tô (Giả).
    2. Huấn luyện Generator (U-Net) vừa phải đánh lừa được Cảnh sát, vừa giữ cấu trúc ảnh bằng L1 Loss.

Tác giả: Kiet
Đồ án: Tô màu ảnh đen trắng - Bản nâng cấp GAN
"""

import os
import csv
import time
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.amp import autocast, GradScaler

from config import Config
from model import UNetColorizer, count_parameters
from discriminator import PatchGANDiscriminator


class Trainer:
    def __init__(self, config: type = Config):
        self.config = config
        self.device = config.DEVICE

        # ==================== KHỞI TẠO HAI MẠNG ĐỐI KHÁNG ====================
        self.net_G = UNetColorizer(in_channels=1, out_channels=2).to(self.device)
        self.net_D = PatchGANDiscriminator(in_channels=3).to(self.device)

        # ==================== HÀM LOSS GAN & L1 LOSS ====================
        self.criterion_GAN = nn.BCEWithLogitsLoss() # Đo lường độ lừa đảo của ảnh
        self.criterion_L1 = nn.L1Loss()             # Giữ nguyên cấu trúc ảnh gốc
        
        # Hệ số Lambda cân bằng giữa việc bung màu rực rỡ và giữ đúng vị trí vật thể
        self.lambda_L1 = 300.0 

        # ==================== BỘ TỐI ƯU HÓA (OPTIMIZERS) ====================
        # Đặt lr=0.0002 và betas=(0.5, 0.999) theo đúng chuẩn bài báo Pix2Pix GAN
        self.optimizer_G = Adam(self.net_G.parameters(), lr=2e-4, betas=(0.5, 0.999))
        self.optimizer_D = Adam(self.net_D.parameters(), lr=2e-4, betas=(0.5, 0.999))

        # Bộ tăng tốc phần cứng AMP
        self.scaler_G = GradScaler()
        self.scaler_D = GradScaler()

        self.best_val_loss = float('inf')
        self.history = []

        print("\n KÍCH HOẠT HỆ THỐNG MẠNG ĐỐI KHÁNG PIX2PIX GAN")
        print("-" * 50)
        print(f"  → Generator (U-Net)       : {count_parameters(self.net_G):,} tham số")
        print(f"  → Discriminator (PatchGAN): {count_parameters(self.net_D):,} tham số")
        print(f"  → Chiến lược học          : Đối kháng ép màu tự nhiên (BCE + L1)")
        print(f"  → Device                  : {self.device}")

    def _train_one_epoch(self, train_loader) -> tuple:
        self.net_G.train()
        self.net_D.train()
        loss_D_total = 0.0
        loss_G_total = 0.0
        num_batches = 0

        for L, ab in train_loader:
            L = L.to(self.device)
            ab = ab.to(self.device)

            # --- VÒNG HỌC 1: HUÂN LUYỆN DISCRIMINATOR (CẢNH SÁT) ---
            self.optimizer_D.zero_grad()
            with autocast(device_type='cuda' if 'cuda' in str(self.device) else 'cpu'):
                # Chấm điểm ảnh Thật (Màu gốc) -> Phải tiệm cận mức 1
                pred_real = self.net_D(L, ab)
                loss_D_real = self.criterion_GAN(pred_real, torch.ones_like(pred_real))

                # Chấm điểm ảnh Giả (Do U-Net sinh ra) -> Phải tiệm cận mức 0
                ab_pred = self.net_G(L)
                pred_fake = self.net_D(L, ab_pred.detach())
                loss_D_fake = self.criterion_GAN(pred_fake, torch.zeros_like(pred_fake))

                # Tổng lỗi mạng Cảnh sát
                loss_D = (loss_D_real + loss_D_fake) * 0.5

            self.scaler_D.scale(loss_D).backward()
            self.scaler_D.step(self.optimizer_D)
            self.scaler_D.update()

            # --- VÒNG HỌC 2: HUẤN LUYỆN GENERATOR (U-NET) ---
            self.optimizer_G.zero_grad()
            with autocast(device_type='cuda' if 'cuda' in str(self.device) else 'cpu'):
                # Ép mạng Cảnh sát phải nhận định ảnh giả này là Thật (mức 1)
                pred_fake_G = self.net_D(L, ab_pred)
                loss_G_GAN = self.criterion_GAN(pred_fake_G, torch.ones_like(pred_fake_G))

                # Kết hợp L1 Loss để giữ chi tiết không bị lem biên
                loss_G_L1 = self.criterion_L1(ab_pred, ab)
                
                # Tổng lỗi mạng U-Net
                loss_G = loss_G_GAN + (loss_G_L1 * self.lambda_L1)

            self.scaler_G.scale(loss_G).backward()
            self.scaler_G.step(self.optimizer_G)
            self.scaler_G.update()

            loss_D_total += loss_D.item()
            loss_G_total += loss_G.item()
            num_batches += 1

        return loss_D_total / num_batches, loss_G_total / num_batches

    @torch.no_grad()
    def _validate(self, val_loader) -> float:
        self.net_G.eval()
        total_l1_loss = 0.0
        num_batches = 0

        for L, ab in val_loader:
            L = L.to(self.device)
            ab = ab.to(self.device)

            with autocast(device_type='cuda' if 'cuda' in str(self.device) else 'cpu'):
                ab_pred = self.net_G(L)
                loss_l1 = self.criterion_L1(ab_pred, ab)

            total_l1_loss += loss_l1.item()
            num_batches += 1

        return total_l1_loss / num_batches

    def _save_best_model(self, val_loss: float, epoch: int) -> bool:
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.net_G.state_dict(), # Chỉ cần lưu weights của U-Net để đem đi xuất ảnh
                'val_loss': val_loss,
            }, self.config.BEST_MODEL_PATH)
            return True
        return False

    def _save_history(self):
        with open(self.config.HISTORY_PATH, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'loss_D', 'loss_G_val'])
            for row in self.history:
                writer.writerow(row)

    def train(self, train_loader, val_loader):
        print("\n" + "=" * 60)
        print("  KHỞI CHẠY CUỘC CHIẾN MẠNG ĐỐI KHÁNG GAN")
        print("=" * 60)

        total_start = time.time()

        for epoch in range(1, self.config.NUM_EPOCHS + 1):
            epoch_start = time.time()

            loss_D, loss_G = self._train_one_epoch(train_loader)
            val_l1_loss = self._validate(val_loader)
            is_best = self._save_best_model(val_l1_loss, epoch)

            self.history.append([epoch, loss_D, val_l1_loss])
            self._save_history()

            epoch_time = time.time() - epoch_start
            best_marker = " Best Model!" if is_best else ""
            print(
                f"  Epoch [{epoch:3d}/{self.config.NUM_EPOCHS}] | "
                f"Loss_D: {loss_D:.4f} | "
                f"Val L1 Loss: {val_l1_loss:.4f} | "
                f"Time: {epoch_time:.1f}s{best_marker}"
            )

        total_time = time.time() - total_start
        print("\n" + "=" * 60)
        print(f" HOÀN TẤT HUẤN LUYỆN GAN")
        print(f"  → Tổng thời gian : {total_time/60:.1f} phút")
        print(f"  → Best Val Loss  : {self.best_val_loss:.4f}")
        print("=" * 60)

    def load_best_model(self):
        if not os.path.exists(self.config.BEST_MODEL_PATH):
            print("   Không tìm thấy best_model.pth!")
            return self.net_G

        checkpoint = torch.load(self.config.BEST_MODEL_PATH, map_location=self.device, weights_only=True)
        self.net_G.load_state_dict(checkpoint['model_state_dict'])
        print(f"  → Đã tải mạng U-Net thành công từ checkpoint GAN (val_loss={checkpoint['val_loss']:.6f})")
        return self.net_G