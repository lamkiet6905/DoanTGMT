"""
demo_live.py - Kịch bản trình diễn Live Demo trước Hội đồng
================================================================
Tự động quét thư mục Demo_Images, ép màu bằng OpenCV và 
hiển thị trực tiếp 2 màn hình (Before - After) lên giao diện.
Nhấn phím SPACE để chuyển ảnh, nhấn ESC để thoát.
"""

import os
import cv2
import numpy as np

def run_live_demo():
    print("=============================================================")
    print("KHỞI ĐỘNG HỆ THỐNG LIVE DEMO (OPENCV)")
    print("=============================================================")
    
    # Sử dụng model đã tải sẵn (Không cần mạng Internet lúc báo cáo)
    prototxt = "models/colorization_deploy_v2.prototxt"
    caffemodel = "models/colorization_release_v2.caffemodel"
    pts_npy = "models/pts_in_hull.npy"

    if not os.path.exists(caffemodel):
        print("Lỗi: Không tìm thấy model. Hãy đảm bảo đã chạy file tải model trước đó!")
        return

    print("Đang nạp mạng nơ-ron từ ổ cứng...")
    net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
    pts = np.load(pts_npy)
    
    class8 = net.getLayerId("class8_ab")
    conv8 = net.getLayerId("conv8_313_rh")
    pts = pts.transpose().reshape(2, 313, 1, 1)
    net.getLayer(class8).blobs = [pts.astype("float32")]
    net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]

    demo_dir = "Demo_Images"
    os.makedirs(demo_dir, exist_ok=True)
    images = [f for f in sorted(os.listdir(demo_dir)) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not images:
        print(f"Thư mục '{demo_dir}' đang trống! Hãy chép vài bức ảnh vào đây để Demo.")
        return

    print(f"Đã tìm thấy {len(images)} ảnh Demo. Sẵn sàng trình diễn!")
    print("HƯỚNG DẪN: Nhấn phím SPACE để xem ảnh tiếp theo, nhấn ESC để thoát.")

    for img_name in images:
        img_path = os.path.join(demo_dir, img_name)
        image = cv2.imread(img_path)
        
        if image is None:
            continue

        # Resize ảnh lại một chút để không bị tràn màn hình lúc hiển thị
        max_dim = 600
        h, w = image.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            image = cv2.resize(image, (int(w * scale), int(h * scale)))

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

        # Tạo ảnh xám để đối chứng
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_3ch = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)

        # Ghép 2 ảnh cạnh nhau (Ngang)
        combined = np.hstack((gray_3ch, colorized))

        # Hiển thị
        window_title = f"Live Demo: {img_name} (Space: Next | ESC: Exit)"
        cv2.imshow(window_title, combined)
        
        # Bắt sự kiện bàn phím
        key = cv2.waitKey(0) & 0xFF
        cv2.destroyAllWindows()
        
        if key == 27: # Phím ESC
            print("Đã hủy quá trình Demo.")
            break

    print("KẾT THÚC PHẦN LIVE DEMO!")

if __name__ == "__main__":
    run_live_demo()