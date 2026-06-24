"""
opencv_colorizer.py - Giải pháp tô màu "Bất bại" với OpenCV DNN
================================================================
Sử dụng đường dẫn tĩnh (Commit Hash) vĩnh viễn không bao giờ 404.
Tự động quét và lấy ảnh bất kỳ từ Dataset, không lo sai đường dẫn!
"""

import os
import cv2
import numpy as np
import urllib.request
from config import Config

def download_file(url, filename):
    """Tải file an toàn, bỏ qua nếu file đã tồn tại và tải thành công"""
    if os.path.exists(filename) and os.path.getsize(filename) > 0:
        return
        
    print(f" Đang tải {filename}...")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    try:
        with urllib.request.urlopen(req) as response:
            with open(filename, 'wb') as out_file:
                out_file.write(response.read())
        print(f"  Tải xong: {filename}")
    except Exception as e:
        print(f" Lỗi tải file {filename}: {e}")
        # Dọn dẹp ngay file lỗi (nếu có) để không làm sập hàm load của OpenCV
        if os.path.exists(filename):
            os.remove(filename)

def colorize_instant():
    print("KHỞI ĐỘNG OPENCV COLORIZER...")
    
    os.makedirs("models", exist_ok=True)
    prototxt = "models/colorization_deploy_v2.prototxt"
    caffemodel = "models/colorization_release_v2.caffemodel"
    pts_npy = "models/pts_in_hull.npy"

    # LINK BẤT TỬ: Sử dụng Commit Hash tĩnh của GitHub, vĩnh viễn không bị 404
    download_file("https://raw.githubusercontent.com/richzhang/colorization/a1642d6ac6fc80fe08885edba34c166da09465f6/colorization/models/colorization_deploy_v2.prototxt", prototxt)
    download_file("https://dl.opencv.org/models/colorization_release_v2.caffemodel", caffemodel)
    download_file("https://raw.githubusercontent.com/richzhang/colorization/a1642d6ac6fc80fe08885edba34c166da09465f6/colorization/resources/pts_in_hull.npy", pts_npy)

    print("Đang nạp mạng nơ-ron C++...")
    try:
        net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
        pts = np.load(pts_npy)
    except Exception as e:
        print(f"Lỗi khởi tạo mô hình: {e}")
        return

    # Nạp cụm màu
    class8 = net.getLayerId("class8_ab")
    conv8 = net.getLayerId("conv8_313_rh")
    pts = pts.transpose().reshape(2, 313, 1, 1)
    net.getLayer(class8).blobs = [pts.astype("float32")]
    net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]

    # --- ĐOẠN CODE TỰ ĐỘNG BỐC ẢNH TỪ DATASET CHUẨN XÁC ---
    dataset_dir = Config.DATASET_DIR
    image_files = [f for f in os.listdir(dataset_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if len(image_files) == 0:
        print(f" Lỗi: Thư mục '{dataset_dir}' đang trống không!")
        return
        
    # Tự động lấy file ảnh đầu tiên trong kho
    img_path = os.path.join(dataset_dir, image_files[0])
    print(f" Đang tự động nạp ảnh từ kho: {img_path}")
    
    image = cv2.imread(img_path)
    if image is None:
        print(" Lỗi: File ảnh bị hỏng hoặc OpenCV không đọc được!")
        return
    # --------------------------------------------------------

    scaled = image.astype("float32") / 255.0
    lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)

    resized = cv2.resize(lab, (224, 224))
    L = cv2.split(resized)[0]
    L -= 50

    print(" Đang ép màu thực tế...")
    net.setInput(cv2.dnn.blobFromImage(L))
    ab = net.forward()[0, :, :, :].transpose((1, 2, 0))

    ab = cv2.resize(ab, (image.shape[1], image.shape[0]))

    L_original = cv2.split(lab)[0]
    colorized = np.concatenate((L_original[:, :, np.newaxis], ab), axis=2)

    colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
    colorized = np.clip(colorized, 0, 1)
    colorized = (255 * colorized).astype("uint8")

    output_path = "opencv_success_color.png"
    cv2.imwrite(output_path, colorized)
    print("\n" + "="*50)
    print(f" THÀNH CÔNG! Đã cứu được màu. Mở file '{output_path}' để xem kết quả.")
    print("="*50)

if __name__ == "__main__":
    colorize_instant()