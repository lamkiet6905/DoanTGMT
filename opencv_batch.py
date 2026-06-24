"""
opencv_batch.py - Tô màu hàng loạt toàn bộ Dataset bằng OpenCV
================================================================
Tự động quét toàn bộ thư mục DATASET_DIR, ép màu và lưu vào thư mục mới.
Tích hợp cơ chế bỏ qua file lỗi để đảm bảo tiến trình chạy xuyên đêm.
"""

import os
import cv2
import numpy as np
import urllib.request
import time
from config import Config

def download_file(url, filename):
    """Tải file an toàn bằng Commit Hash tĩnh"""
    if os.path.exists(filename) and os.path.getsize(filename) > 0:
        return
        
    print(f" Đang kiểm tra và tải {filename}...")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    try:
        with urllib.request.urlopen(req) as response:
            with open(filename, 'wb') as out_file:
                out_file.write(response.read())
    except Exception as e:
        print(f" Lỗi tải file {filename}: {e}")
        if os.path.exists(filename):
            os.remove(filename)

def run_batch_colorization():
    print("=============================================================")
    print(" KHỞI ĐỘNG HỆ THỐNG TÔ MÀU HÀNG LOẠT OPENCV (BATCH MODE)")
    print("=============================================================")
    
    os.makedirs("models", exist_ok=True)
    prototxt = "models/colorization_deploy_v2.prototxt"
    caffemodel = "models/colorization_release_v2.caffemodel"
    pts_npy = "models/pts_in_hull.npy"

    # Đảm bảo model đã được tải đầy đủ
    download_file("https://raw.githubusercontent.com/richzhang/colorization/a1642d6ac6fc80fe08885edba34c166da09465f6/colorization/models/colorization_deploy_v2.prototxt", prototxt)
    download_file("https://dl.opencv.org/models/colorization_release_v2.caffemodel", caffemodel)
    download_file("https://raw.githubusercontent.com/richzhang/colorization/a1642d6ac6fc80fe08885edba34c166da09465f6/colorization/resources/pts_in_hull.npy", pts_npy)

    print("Đang nạp mạng nơ-ron C++ vào bộ nhớ...")
    try:
        net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
        pts = np.load(pts_npy)
    except Exception as e:
        print(f" Lỗi khởi tạo mô hình: {e}")
        return

    # Nạp cấu hình màu
    class8 = net.getLayerId("class8_ab")
    conv8 = net.getLayerId("conv8_313_rh")
    pts = pts.transpose().reshape(2, 313, 1, 1)
    net.getLayer(class8).blobs = [pts.astype("float32")]
    net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]

    # Cấu hình thư mục quét
    input_dir = Config.DATASET_DIR
    output_dir = os.path.join(Config.RESULTS_DIR, "OpenCV_Final_Colors")
    os.makedirs(output_dir, exist_ok=True)

    # Lọc danh sách ảnh
    image_files = [f for f in sorted(os.listdir(input_dir)) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    total_images = len(image_files)

    if total_images == 0:
        print(f" Không tìm thấy ảnh nào trong thư mục {input_dir}")
        return

    print(f"Tổng số ảnh chuẩn bị xử lý: {total_images} ảnh.")
    print(f"Thư mục lưu kết quả: {output_dir}")
    print("-" * 60)

    success_count = 0
    start_time = time.time()

    # Vòng lặp xử lý hàng loạt
    for idx, img_name in enumerate(image_files, 1):
        input_path = os.path.join(input_dir, img_name)
        save_path = os.path.join(output_dir, f"color_{img_name}")

        image = cv2.imread(input_path)
        if image is None:
            print(f" Bỏ qua file lỗi/không đọc được: {img_name}")
            continue

        try:
            # Thuật toán ép màu
            scaled = image.astype("float32") / 255.0
            lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)
            resized = cv2.resize(lab, (224, 224))
            L = cv2.split(resized)[0]
            L -= 50

            net.setInput(cv2.dnn.blobFromImage(L))
            ab = net.forward()[0, :, :, :].transpose((1, 2, 0))
            ab = cv2.resize(ab, (image.shape[1], image.shape[0]))

            L_original = cv2.split(lab)[0]
            colorized = np.concatenate((L_original[:, :, np.newaxis], ab), axis=2)
            colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
            colorized = np.clip(colorized, 0, 1)
            colorized = (255 * colorized).astype("uint8")

            # Lưu ảnh ra ổ cứng
            cv2.imwrite(save_path, colorized)
            success_count += 1

            # In tiến trình (nhảy số sau mỗi 20 ảnh để Terminal không bị trôi quá nhanh)
            if idx % 20 == 0 or idx == total_images:
                print(f" Tiến trình: [{idx:4d}/{total_images:4d}] | Đã lưu thành công: {success_count} ảnh.")

        except Exception as e:
            print(f"Lỗi xử lý tại ảnh {img_name}: {e}")
            continue

    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print(" HOÀN TẤT QUÁ TRÌNH TÔ MÀU TOÀN BỘ DATASET!")
    print(f" Tổng thời gian chạy: {total_time/60:.2f} phút")
    print(f" Toàn bộ ảnh màu đã được lưu an toàn tại: {output_dir}")
    print("=" * 60)

if __name__ == "__main__":
    run_batch_colorization()