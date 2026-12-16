import base64
import binascii
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import UnidentifiedImageError

from app.ocr_engine import ocr_engine
from app.preprocess import prepare_image
from app.schemas import OcrResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Nạp mô hình một lần duy nhất khi khởi động server
    ocr_engine.load()
    yield
    # Dọn dẹp VRAM khi dừng server
    ocr_engine.unload()


app = FastAPI(
    title="Vietnamese Handwriting OCR API",
    version="1.0.0",
    lifespan=lifespan,
)

# Mở CORS cho Vite dev server (5173/5174) và các domain thử nghiệm
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_origin_regex=r"https://.*\.trycloudflare\.com",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _decode_base64_image(image_base64: str) -> bytes:
    # Cắt tiền tố "data:image/png;base64," nếu có
    clean_b64 = image_base64.split(",", 1)[-1].strip()
    try:
        return base64.b64decode(clean_b64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="Chuỗi Base64 của ảnh không hợp lệ.")


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "mode": ocr_engine.mode,
        "model_name": ocr_engine.model_name,
        "model_loaded": ocr_engine.is_loaded,
    }


@app.post("/api/ocr", response_model=OcrResponse)
async def recognize_handwriting(
    request: Request,
    file: Optional[UploadFile] = File(default=None, description="File ảnh viết tay (PNG, JPG, WebP)"),
    image_base64: Optional[str] = Form(default=None, description="Hoặc chuỗi ảnh mã hóa Base64"),
):
    start_time = time.perf_counter()

    # Hỗ trợ thêm trường hợp client gửi JSON body: {"image_base64": "..."}
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            body = await request.json()
            image_base64 = body.get("image_base64")
        except Exception:
            raise HTTPException(status_code=400, detail="JSON body không hợp lệ.")

    try:
        if file is not None:
            image_bytes = await file.read()
        elif image_base64:
            image_bytes = _decode_base64_image(image_base64)
        else:
            raise HTTPException(
                status_code=400,
                detail="Vui lòng tải lên tệp ảnh ('file') hoặc gửi chuỗi ('image_base64').",
            )

        if not image_bytes:
            raise HTTPException(status_code=400, detail="Dữ liệu ảnh rỗng.")

        processed_image = prepare_image(image_bytes)
        recognized_text = ocr_engine.predict(processed_image)
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Không thể giải mã tệp hình ảnh hợp lệ.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý suy luận: {str(exc)}")

    elapsed_ms = int(round((time.perf_counter() - start_time) * 1000))

    return OcrResponse(
        text=recognized_text,
        inference_time_ms=elapsed_ms,
        model_name=ocr_engine.model_name,
    )