import io
import os
from typing import Optional

import httpx
from fastapi import HTTPException
from PIL import Image

from app.preprocess import normalize_vietnamese_text

# Tự động nạp biến môi trường từ file backend/.env (nếu có cài python-dotenv)
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


class OCREngine:
    def __init__(self):
        # Mặc định dùng chế độ "remote" gọi sang Modal GPU Cloud.
        # Vẫn giữ nhánh "stub" để test luồng web offline khi chưa bật remote OCR.
        self.mode = os.getenv("OCR_MODE", "remote").lower()

        # URL công khai cố định từ lệnh `modal deploy modal_ocr.py`
        self.remote_url = os.getenv("REMOTE_OCR_URL", "").strip().rstrip("/")
        # Đặt mặc định 120s để đủ thời gian cold-start GPU ở request đầu tiên
        self.timeout = float(os.getenv("REMOTE_TIMEOUT", "120.0"))

        # Connection pool HTTP dùng chung cho toàn bộ vòng đời server
        self.client: Optional[httpx.Client] = None
        self.is_loaded = False

        # Giữ nguyên thuộc tính self.model_name để khớp với schema OcrResponse trong main.py
        if self.mode == "remote":
            self.model_name = os.getenv("MODEL_NAME", "Qwen3-VL-8B-Instruct + LoRA (Modal)")
        else:
            self.model_name = "Backend-Stub-Pipeline"

    def load(self):
        """
        Khởi tạo HTTP Client dùng chung 1 lần duy nhất khi FastAPI khởi động (lifespan).
        Tái sử dụng kết nối TCP/TLS giúp các lần bấm nhận diện sau phản hồi nhanh hơn.
        """
        if self.mode != "remote" or self.is_loaded:
            return

        if not self.remote_url:
            raise RuntimeError(
                "Thiếu REMOTE_OCR_URL. Hãy dán link endpoint từ Modal vào file backend/.env."
            )

        self.client = httpx.Client(
            timeout=self.timeout,
            follow_redirects=True,
        )
        self.is_loaded = True
        print(f"[OCREngine] Đã sẵn sàng kết nối tới Modal GPU: {self.remote_url}")

    def unload(self):
        """Đóng connection pool sạch sẽ khi tắt server (Ctrl + C)."""
        if self.client is not None:
            self.client.close()
            self.client = None
        self.is_loaded = False

    def predict(self, image: Image.Image) -> str:
        """
        Nhận ảnh PIL đã tiền xử lý nền trắng RGB, gửi sang Modal suy luận
        và chuẩn hóa Unicode NFC trước khi trả kết quả về main.py.
        """
        # Chế độ giả lập để kiểm thử giao diện khi không dùng GPU Cloud
        if self.mode != "remote":
            w, h = image.size
            return normalize_vietnamese_text(
                f"Kết nối Backend thành công (Ảnh đã xử lý: {w}x{h}px)"
            )

        # Phòng hờ trường hợp main.py chưa gọi load() lúc startup
        if not self.is_loaded or self.client is None:
            self.load()

        # Mã hóa ảnh PIL trên RAM thành luồng byte PNG (không cần lưu file tạm ra ổ cứng)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        buffer.seek(0)

        files = {"file": ("handwriting.png", buffer, "image/png")}

        # Gửi request sang endpoint /predict trên Modal và bắt các lỗi mạng phổ biến
        try:
            response = self.client.post(f"{self.remote_url}/predict", files=files)
            response.raise_for_status()
        except httpx.ConnectError:
            raise HTTPException(
                status_code=503,
                detail="Không kết nối được tới Modal Endpoint. Kiểm tra lại REMOTE_OCR_URL hoặc mạng internet.",
            )
        except httpx.TimeoutException:
            raise HTTPException(
                status_code=504,
                detail=f"Modal GPU xử lý quá thời gian cho phép ({self.timeout}s).",
            )
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Modal server trả về lỗi HTTP {exc.response.status_code}.",
            )

        raw_output = response.json().get("text", "")

        # Giữ bước chuẩn hóa Unicode dựng sẵn (NFC) ở backend để đảm bảo không lỗi dấu tiếng Việt
        return normalize_vietnamese_text(raw_output)


ocr_engine = OCREngine()