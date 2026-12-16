import io
import os
import unicodedata
from PIL import Image, ImageOps

# Giữ độ nét cho trang A4 nhiều dòng: nâng ngưỡng resize lên 2480px.
# Có thể ghi đè qua biến môi trường MAX_IMAGE_SIDE khi chạy backend.
MAX_IMAGE_SIDE = int(os.getenv("MAX_IMAGE_SIDE", "2480"))
MIN_IMAGE_SIDE = 32

def prepare_image(image_bytes: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(image_bytes))
    
    # 1. Tự động xoay ảnh đúng hướng nếu ảnh upload có metadata EXIF
    img = ImageOps.exif_transpose(img)

    # 2. Ghép nền trắng nếu ảnh có kênh trong suốt (từ HTML5 Canvas hoặc PNG)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        alpha_img = img.convert("RGBA")
        white_bg = Image.new("RGBA", alpha_img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white_bg, alpha_img).convert("RGB")
    else:
        img = img.convert("RGB")

    # 3. Chuẩn hóa kích thước trong khoảng [MIN_IMAGE_SIDE, MAX_IMAGE_SIDE] giữ nguyên tỷ lệ
    width, height = img.size
    longest_side = max(width, height)
    shortest_side = min(width, height)

    if longest_side > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / longest_side
        img = img.resize(
            (max(MIN_IMAGE_SIDE, int(width * scale)), max(MIN_IMAGE_SIDE, int(height * scale))),
            Image.Resampling.LANCZOS,
        )
    elif shortest_side < MIN_IMAGE_SIDE:
        scale = MIN_IMAGE_SIDE / max(1, shortest_side)
        img = img.resize(
            (int(width * scale), int(height * scale)),
            Image.Resampling.LANCZOS,
        )

    return img

def normalize_vietnamese_text(raw_text: str) -> str:
    # Đưa toàn bộ dấu tiếng Việt về chuẩn dựng sẵn NFC
    return unicodedata.normalize("NFC", raw_text.strip())