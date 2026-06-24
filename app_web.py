"""
app_web.py - Web App Tô màu ảnh AI (Bản Masterpiece: Hệ 3 Chuyên Gia Tuyệt Đối)
=============================================================================================
1 Nút bấm - Xử lý 3 luồng: Da người trắng hồng + Nền tường xám lạnh + Thiên nhiên rực rỡ.
"""

import cv2
import numpy as np
import gradio as gr
from ultralytics import YOLO

# =====================================================================
# 1. KHỞI TẠO HỆ THỐNG
# =====================================================================
print("⏳ Đang nạp Hệ thống AI 3 Chuyên Gia...")
net_color = cv2.dnn.readNetFromCaffe("models/colorization_deploy_v2.prototxt", 
                                     "models/colorization_release_v2.caffemodel")
pts = np.load("models/pts_in_hull.npy")
class8 = net_color.getLayerId("class8_ab")
conv8 = net_color.getLayerId("conv8_313_rh")
pts = pts.transpose().reshape(2, 313, 1, 1)
net_color.getLayer(class8).blobs = [pts.astype("float32")]

model_seg = YOLO('yolov8n-seg.pt') 
print("✅ Nạp thành công! Hệ thống đã sẵn sàng.")

# =====================================================================
# 2. BỘ ĐỊNH TUYẾN NGỮ CẢNH (3-WAY ROUTING)
# =====================================================================
def smart_colorize(image):
    if image is None: return None
    
    gray_base = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray_3ch = cv2.cvtColor(gray_base, cv2.COLOR_GRAY2RGB)

    # ---------------------------------------------------------
    # BƯỚC 1: TÔ MÀU NỀN TẢNG
    # ---------------------------------------------------------
    net_color.getLayer(conv8).blobs = [np.full([1, 313], 1.1, dtype="float32")]
    scaled = image.astype("float32") / 255.0
    lab = cv2.cvtColor(scaled, cv2.COLOR_RGB2LAB)
    resized = cv2.resize(lab, (224, 224))
    L = cv2.split(resized)[0]
    L -= 50

    net_color.setInput(cv2.dnn.blobFromImage(L))
    ab = net_color.forward()[0, :, :, :].transpose((1, 2, 0))
    ab = cv2.resize(ab, (image.shape[1], image.shape[0]))

    L_original = cv2.split(lab)[0]
    colorized = np.concatenate((L_original[:, :, np.newaxis], ab), axis=2)
    colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2RGB)
    colorized = np.clip(colorized, 0, 1)
    base_color_uint8 = (255 * colorized).astype("uint8")
    
    # ---------------------------------------------------------
    # BƯỚC 2: ĐÀO TẠO 3 CHUYÊN GIA TỪ ẢNH GỐC
    # ---------------------------------------------------------
    
    # 👦 CHUYÊN GIA 1 (DA NGƯỜI): Tẩy vàng liều cao
    r, g, b = cv2.split(base_color_uint8)
    r_port = cv2.add(r, 5)
    b_port = cv2.add(b, 25) # Tăng tận +25 Blue để triệt tiêu sạch màu vàng/cam
    portrait_layer = cv2.merge((r_port, g, b_port))
    # Giữ màu da ở mức 90% để có độ sâu
    expert_face = cv2.addWeighted(portrait_layer, 0.90, gray_3ch, 0.10, 0)

    # 🏢 CHUYÊN GIA 2 (NỀN CHÂN DUNG): Đóng băng màu vàng
    # Trộn cực mạnh: Chỉ giữ 20% màu AI (để tường hơi có chút sắc độ), còn lại 80% là xám lạnh
    expert_portrait_bg = cv2.addWeighted(base_color_uint8, 0.20, gray_3ch, 0.80, 0)

    # 🌲 CHUYÊN GIA 3 (THIÊN NHIÊN): Kích bão hòa rực rỡ
    hsv = cv2.cvtColor(base_color_uint8, cv2.COLOR_RGB2HSV).astype("float32")
    h, s, v = cv2.split(hsv)
    s = np.clip(s * 1.30, 0, 255) # Kích lên 30%
    hsv_enhanced = cv2.merge((h, s, v)).astype("uint8")
    expert_nature = cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2RGB)

    # ---------------------------------------------------------
    # BƯỚC 3: YOLOv8 QUYẾT ĐỊNH & HỢP NHẤT
    # ---------------------------------------------------------
    results = model_seg(image, verbose=False)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)

    has_person = False
    if results and results[0].masks is not None:
        for i, cls in enumerate(results[0].boxes.cls):
            if int(cls) == 0:  # Nhận diện được con người
                has_person = True
                m = results[0].masks.data[i].cpu().numpy()
                m = cv2.resize(m, (image.shape[1], image.shape[0]))
                mask = np.maximum(mask, (m * 255).astype(np.uint8))

    # XỬ LÝ THEO NGỮ CẢNH TỐI ƯU:
    if not has_person:
        # Nếu KHÔNG CÓ NGƯỜI -> Giao phó toàn bộ cho Chuyên gia Thiên nhiên
        return expert_nature
    else:
        # Nếu CÓ NGƯỜI -> Mask (Người) nhận màu Tẩy vàng | Background nhận màu Xám lạnh
        mask_blurred = cv2.GaussianBlur(mask, (21, 21), 0)
        mask_3ch = cv2.cvtColor(mask_blurred, cv2.COLOR_RGB2GRAY)
        mask_3ch = cv2.cvtColor(mask_3ch, cv2.COLOR_GRAY2RGB).astype("float32") / 255.0
        
        # Công thức hợp thể Toán học chính xác
        final_canvas = (expert_face * mask_3ch + expert_portrait_bg * (1.0 - mask_3ch)).astype(np.uint8)
        return final_canvas

# =====================================================================
# 3. GIAO DIỆN WEB
# =====================================================================
interface = gr.Interface(
    fn=smart_colorize,
    inputs=gr.Image(type="numpy", label="Tải ảnh đen trắng lên đây"),
    outputs=gr.Image(type="numpy", label="Kết quả: Hệ 3 Chuyên Gia (Tẩy Vàng Chân Dung)"),
    title="🎨 ỨNG DỤNG TÔ MÀU ẢNH AI ĐA PHÂN LUỒNG",
    description="Hệ thống tự động sử dụng YOLOv8 để phân tích ngữ cảnh. Áp dụng thuật toán cân bằng trắng liều cao (+Blue) cho da người và kéo Saturation cho thiên nhiên."
)

if __name__ == "__main__":
    interface.launch()