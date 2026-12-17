import io
import os
import unicodedata
from typing import Optional
import modal

# ==============================================================================
# 1. CẤU HÌNH IMAGE & VOLUMES (Gộp thư viện cho DocLayout-YOLO, Qwen3-VL & Pillow)
# ==============================================================================
ocr_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "numpy<2.0",
        "torch",
        "torchvision",
        "transformers>=4.57.0",
        "accelerate",
        "bitsandbytes",
        "peft",
        "pillow",
        "doclayout-yolo",
        "huggingface-hub",
        "opencv-python-headless",
        "python-multipart",
        "fastapi[standard]",
    )
    .env({
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)

# Image nhẹ riêng cho web endpoint: chỉ nhận request + polling, KHÔNG cần GPU/torch/pillow
web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi[standard]",
        "python-multipart",
    )
)

app = modal.App("vietnamese-hw-ocr", image=ocr_image)

# Volume duy nhất chứa cả trọng số Qwen3-VL + LoRA adapter lẫn DocLayout-YOLO
weights_vol = modal.Volume.from_name("vn-ocr-weights", create_if_missing=True)


# ==============================================================================
# 2. CẤU HÌNH THAM SỐ TIỀN XỬ LÝ & MÔ HÌNH
# ==============================================================================
# --- Tiền xử lý ảnh (gộp từ preprocess.py) ---
# Giữ độ nét cho trang A4 nhiều dòng: ngưỡng resize tối đa 2480px.
# Nếu muốn ghi đè MAX_IMAGE_SIDE trên cloud, hãy khai báo trong ocr_image.env(...) hoặc Modal Secret.
MIN_IMAGE_SIDE = 32
MAX_IMAGE_SIDE = max(MIN_IMAGE_SIDE, int(os.getenv("MAX_IMAGE_SIDE", "2480")))

# --- Mô hình layout & OCR ---
YOLO_MODEL_PATH = "/weights/doclayout_yolo/best.pt"

OCR_PROMPT = (
    "Đọc chính xác dòng chữ viết tay tiếng Việt trong ảnh. "
    "Chỉ trả về duy nhất nội dung văn bản, không giải thích hay thêm ký tự khác."
)
MIN_PIXELS = 384 * 28 * 28
MAX_PIXELS = 1280 * 28 * 28
MAX_NEW_TOKENS = 512


# ==============================================================================
# 3. TIỀN XỬ LÝ ẢNH & CHUẨN HÓA VĂN BẢN (Gộp từ preprocess.py)
# ==============================================================================
def prepare_image(image_bytes: bytes) -> "Image.Image":
    """
    Chuẩn hóa ảnh đầu vào (upload hoặc HTML5 Canvas) trước khi đưa vào YOLO/Qwen:
    1. Xoay đúng chiều theo EXIF.
    2. Ghép nền trắng cho ảnh có kênh trong suốt (tránh biến thành nền đen mất nét bút).
    3. Resize giữ tỷ lệ nằm gọn trong khoảng [MIN_IMAGE_SIDE, MAX_IMAGE_SIDE].
    """
    # Import Pillow bên trong hàm để tránh lỗi thiếu thư viện khi parse file ở máy local
    from PIL import Image, ImageOps

    if not image_bytes:
        raise ValueError("Dữ liệu ảnh trống.")

    img = Image.open(io.BytesIO(image_bytes))

    # 1. Tự động xoay ảnh đúng hướng nếu ảnh upload có metadata EXIF
    img = ImageOps.exif_transpose(img)

    # 2. Ghép nền trắng nếu ảnh có kênh trong suốt (từ HTML5 Canvas hoặc PNG)
    if img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info
    ):
        alpha_img = img.convert("RGBA")
        white_bg = Image.new("RGBA", alpha_img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white_bg, alpha_img).convert("RGB")
    else:
        img = img.convert("RGB")

    # 3. Chuẩn hóa kích thước trong khoảng [MIN_IMAGE_SIDE, MAX_IMAGE_SIDE], giữ nguyên tỷ lệ
    width, height = img.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Kích thước ảnh không hợp lệ: {width}x{height}")

    longest_side = max(width, height)
    shortest_side = min(width, height)

    if longest_side > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / longest_side
        new_w = max(MIN_IMAGE_SIDE, int(round(width * scale)))
        new_h = max(MIN_IMAGE_SIDE, int(round(height * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    elif shortest_side < MIN_IMAGE_SIDE:
        scale = MIN_IMAGE_SIDE / shortest_side
        # Chặn trần MAX_IMAGE_SIDE phòng trường hợp ảnh quá dẹt (ví dụ 10x1000)
        new_w = min(MAX_IMAGE_SIDE, max(MIN_IMAGE_SIDE, int(round(width * scale))))
        new_h = min(MAX_IMAGE_SIDE, max(MIN_IMAGE_SIDE, int(round(height * scale))))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    return img


def normalize_vietnamese_text(raw_text: str) -> str:
    """Loại bỏ khoảng trắng thừa và đưa toàn bộ dấu tiếng Việt về chuẩn dựng sẵn NFC."""
    return unicodedata.normalize("NFC", raw_text.strip())


# ==============================================================================
# 4. HÀM HẬU XỬ LÝ CẮT KHỐI DÒNG (TÁCH RANH GIỚI THEO KHE TRẮNG NÉT MỰC)
# ==============================================================================
def snap_to_ink_valley(
    gray_img,
    target_y: int,
    x1: int,
    x2: int,
    search_radius: int = 25,
    min_y: Optional[int] = None,
    max_y: Optional[int] = None,
) -> int:
    """Dò tìm hàng ngang ít mực chữ nhất quanh target_y để cắt gọn vào khe giữa 2 dòng."""
    import numpy as np

    h, w = gray_img.shape
    safe_target_y = max(0, min(h - 1, target_y))

    y_min = max(0, safe_target_y - search_radius)
    y_max = min(h - 1, safe_target_y + search_radius)
    if min_y is not None:
        y_min = max(y_min, min_y)
    if max_y is not None:
        y_max = min(y_max, max_y)
    if y_max <= y_min:
        return safe_target_y

    roi = gray_img[y_min:y_max, max(0, x1):min(w, x2)]
    if roi.size == 0:
        return safe_target_y

    # Lọc bỏ dòng kẻ ngang nhạt màu của vở học sinh, chỉ giữ lại nét mực đậm
    ink_mask = (roi < 140).astype(np.float32)
    row_ink = ink_mask.sum(axis=1)

    kernel = np.ones(3) / 3.0
    smooth_ink = np.convolve(row_ink, kernel, mode="same")

    best_offset = int(np.argmin(smooth_ink))
    return y_min + best_offset


def resolve_overlapping_blocks(boxes, scores, gray_img):
    """Loại bỏ box lồng nhau và cắt tách phẳng ranh giới các box chồng lấn."""
    import numpy as np

    if len(boxes) == 0:
        return np.empty((0, 5))

    items = np.hstack([boxes, scores[:, None]])
    items = items[np.argsort(items[:, 1])]

    # Bước 1: Loại bỏ box con nằm lọt (>85%) trong box lớn/tốt hơn
    cleaned = []
    for i in range(len(items)):
        x1, y1, x2, y2, conf_i = items[i]
        area_i = (x2 - x1) * (y2 - y1)
        if area_i <= 0:
            continue

        is_contained = False
        for j in range(len(items)):
            if i == j:
                continue
            kx1, ky1, kx2, ky2, conf_j = items[j]
            area_j = (kx2 - kx1) * (ky2 - ky1)
            if area_j <= 0:
                continue

            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if (inter / area_i) > 0.85:
                # Thứ tự chặt (diện tích, conf, -index) để không bao giờ xóa nhầm cả 2 box trùng khít
                if (
                    area_j > area_i
                    or (area_j == area_i and conf_j > conf_i)
                    or (area_j == area_i and conf_j == conf_i and j < i)
                ):
                    is_contained = True
                    break
        if not is_contained:
            cleaned.append(items[i])

    if not cleaned:
        return np.empty((0, 5))

    # Bước 2: Tách ranh giới chồng lấn giữa các block kế tiếp nhau
    cleaned = sorted(cleaned, key=lambda b: (b[1], b[0]))
    resolved = [cleaned[0].copy()]

    for curr in cleaned[1:]:
        prev = resolved[-1]
        px1, py1, px2, py2, p_conf = prev
        cx1, cy1, cx2, cy2, c_conf = curr

        x_overlap = min(px2, cx2) - max(px1, cx1)
        min_w = min(px2 - px1, cx2 - cx1)

        if min_w > 0 and x_overlap > 0.3 * min_w and py2 > cy1:
            if cy2 <= py2 + 10:
                continue

            raw_split_y = int(py2) if p_conf >= c_conf else int(cy1)
            raw_split_y = max(int(cy1), min(int(py2), raw_split_y))

            # Giới hạn vùng dò khe trắng để không ăn lẹm toàn bộ block trước hoặc sau
            safe_min_y = max(int(cy1), int(py1) + 18)
            safe_max_y = min(int(py2), int(cy2) - 18)

            shared_x1 = int(min(px1, cx1))
            shared_x2 = int(max(px2, cx2))
            if safe_min_y <= safe_max_y:
                clean_split_y = snap_to_ink_valley(
                    gray_img,
                    raw_split_y,
                    shared_x1,
                    shared_x2,
                    min_y=safe_min_y,
                    max_y=safe_max_y,
                )
            else:
                clean_split_y = max(int(py1) + 1, min(int(cy2) - 1, raw_split_y))

            # Chỉ cập nhật ranh giới khi phần còn lại của curr đủ chứa tối thiểu 1 dòng (>18px)
            if (curr[3] - clean_split_y) > 18:
                prev[3] = clean_split_y
                curr_copy = curr.copy()
                curr_copy[1] = clean_split_y
                resolved.append(curr_copy)
        else:
            resolved.append(curr.copy())

    return np.array(resolved)


# ==============================================================================
# 5. GPU WORKER: TIỀN XỬ LÝ -> DETECT & CROP -> QWEN3-VL OCR -> CHUẨN HÓA NFC
# ==============================================================================
@app.cls(
    gpu="L40S",         # T thích siêu xịn cơ
    volumes={"/weights": weights_vol},
    scaledown_window=30,
)
class OCRService:
    @modal.enter()
    def load_models(self):
        import torch
        from doclayout_yolo import YOLOv10
        from peft import PeftModel
        from transformers import (
            AutoProcessor,
            Qwen3VLForConditionalGeneration,
        )

        # --- 1. Load DocLayout-YOLO ---
        if not os.path.exists(YOLO_MODEL_PATH):
            raise FileNotFoundError(f"Không tìm thấy weights YOLO tại {YOLO_MODEL_PATH}")
        self.detector = YOLOv10(YOLO_MODEL_PATH)
        print("[INIT] Đã load xong DocLayout-YOLO.")

        # --- 2. Load Qwen3-VL-8B + LoRA Adapter ---
        base_model_id = "/weights/base_model"
        if not os.path.exists(os.path.join(base_model_id, "config.json")):
            base_model_id = os.path.join(base_model_id, "qwen3-vl-8b-base")
        if not os.path.exists(os.path.join(base_model_id, "config.json")):
            raise FileNotFoundError(f"Không tìm thấy base model Qwen3-VL tại {base_model_id}")

        adapter_path = "/weights/lora_adapter_multiline"
        if not os.path.exists(adapter_path):
            raise FileNotFoundError(f"Không tìm thấy LoRA adapter tại {adapter_path}")

        processor_source = (
            adapter_path
            if os.path.exists(os.path.join(adapter_path, "preprocessor_config.json"))
            else base_model_id
        )
        self.processor = AutoProcessor.from_pretrained(
            processor_source,
            min_pixels=MIN_PIXELS,
            max_pixels=MAX_PIXELS,
            local_files_only=True,
        )

        base_model = Qwen3VLForConditionalGeneration.from_pretrained(
            base_model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
            local_files_only=True,
        )

        self.model = PeftModel.from_pretrained(
            base_model,
            adapter_path,
            local_files_only=True,
        )
        self.model.eval()
        print("[INIT] Đã load xong Qwen3-VL-8B OCR.")

    def _crop_blocks(self, pil_image, conf: float = 0.40, pad_x_ratio: float = 0.015):
        """Chạy YOLO để cắt trang ảnh thành danh sách các ảnh PIL theo đúng thứ tự đọc."""
        import cv2
        import numpy as np
        from PIL import Image

        img_rgb = np.array(pil_image)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        results = self.detector.predict(
            source=img_bgr,
            imgsz=1024,
            conf=conf,
            nms=True,
            iou=0.45,
            verbose=False,
        )[0]

        raw_boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()

        clean_blocks = resolve_overlapping_blocks(raw_boxes, scores, gray)

        # Fallback: nếu không detect được khung nào (VD: ảnh đầu vào đã cắt sẵn 1 dòng)
        if len(clean_blocks) == 0:
            return [{"index": 0, "bbox": [0, 0, w, h], "conf": 1.0, "image": pil_image}]

        crops = []
        for item in clean_blocks:
            x1, y1, x2, y2, score = item
            bw = x2 - x1

            nx1 = max(0, int(x1 - bw * pad_x_ratio))
            ny1 = max(0, int(y1 - 2))
            nx2 = min(w, int(x2 + bw * pad_x_ratio))
            ny2 = min(h, int(y2 + 2))

            if nx2 <= nx1 or ny2 <= ny1:
                continue

            crop_rgb = img_rgb[ny1:ny2, nx1:nx2]
            crops.append({
                "index": len(crops),
                "bbox": [nx1, ny1, nx2, ny2],
                "conf": round(float(score), 3),
                "image": Image.fromarray(crop_rgb),
            })

        if not crops:
            return [{"index": 0, "bbox": [0, 0, w, h], "conf": 1.0, "image": pil_image}]

        return crops

    def _generate_batch(self, pil_images: list, batch_size: int = 4) -> list[str]:
        """Chạy OCR theo từng batch trên GPU L40S (có thể tăng batch_size=8 nếu cần)."""
        import torch

        if not pil_images:
            return []

        results = []
        orig_padding_side = self.processor.tokenizer.padding_side
        self.processor.tokenizer.padding_side = "left"

        try:
            for start in range(0, len(pil_images), batch_size):
                batch_imgs = pil_images[start : start + batch_size]
                texts = []
                for img in batch_imgs:
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": img},
                                {"type": "text", "text": OCR_PROMPT},
                            ],
                        }
                    ]
                    texts.append(
                        self.processor.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True
                        )
                    )

                inputs = self.processor(
                    text=texts,
                    images=batch_imgs,
                    padding=True,
                    return_tensors="pt",
                ).to("cuda:0")

                with torch.inference_mode():
                    generated_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=False,
                    )

                trimmed_ids = [
                    out_ids[len(in_ids) :]
                    for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                decoded = self.processor.batch_decode(
                    trimmed_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                # Chuẩn hóa Unicode dựng sẵn NFC cho cả từng block và văn bản ghép
                results.extend([normalize_vietnamese_text(t) for t in decoded])
        finally:
            self.processor.tokenizer.padding_side = orig_padding_side

        return results

    @modal.method()
    def process_image_bytes(
        self,
        image_bytes: bytes,
        use_crop: bool = True,
        conf: float = 0.40,
    ) -> dict:
        import time

        # Tiền xử lý EXIF + nền trắng cho ảnh Canvas/PNG + chuẩn hóa kích thước
        image = prepare_image(image_bytes)

        t0 = time.perf_counter()
        if use_crop:
            blocks = self._crop_blocks(image, conf=conf)
        else:
            w, h = image.size
            blocks = [{"index": 0, "bbox": [0, 0, w, h], "conf": 1.0, "image": image}]
        detect_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        crop_images = [b["image"] for b in blocks]
        texts = self._generate_batch(crop_images, batch_size=4)
        ocr_ms = (time.perf_counter() - t1) * 1000

        block_results = []
        for b, txt in zip(blocks, texts):
            block_results.append({
                "index": b["index"],
                "bbox": b["bbox"],
                "conf": b["conf"],
                "text": txt,
            })

        full_text = "\n".join([t for t in texts if t])
        print(
            f"[PIPELINE] size={image.size} | blocks={len(blocks)} "
            f"| detect={detect_ms:.0f}ms | ocr={ocr_ms:.0f}ms"
        )

        return {
            "text": full_text,
            "blocks": block_results,
            "timing_ms": {
                "detect": round(detect_ms, 1),
                "ocr": round(ocr_ms, 1),
            },
        }


# ==============================================================================
# 6. CPU WEB GATEWAY: NHẬN ẢNH BẤT ĐỒNG BỘ & POLL KẾT QUẢ (TRÁNH 303 SEE OTHER)
# ==============================================================================
@app.function(image=web_image)
@modal.concurrent(max_inputs=10)
@modal.asgi_app()
def api():
    from fastapi import FastAPI, File, HTTPException, Query, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse

    web_app = FastAPI()

    web_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @web_app.post("/accept")
    async def accept_job(
        file: UploadFile = File(...),
        use_crop: bool = Query(True, description="Bật/tắt bước tự động cắt khối dòng bằng YOLO"),
        conf: float = Query(0.40, ge=0.0, le=1.0, description="Ngưỡng độ tự tin của YOLO"),
    ):
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="File ảnh trống.")

        # Spawn job GPU bất đồng bộ, trả ngay call_id để client poll
        try:
            call = OCRService().process_image_bytes.spawn(
                image_bytes=image_bytes,
                use_crop=use_crop,
                conf=conf,
            )
            return {"call_id": call.object_id}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Không thể khởi tạo tác vụ OCR: {exc}")

    @web_app.get("/result/{call_id}")
    async def poll_results(call_id: str):
        # Lấy lại FunctionCall theo id để hỏi kết quả (hoặc báo "pending" khi chưa xong)
        try:
            function_call = modal.FunctionCall.from_id(call_id)
            raw = function_call.get(timeout=0)
        except TimeoutError:
            return JSONResponse({"status": "pending"}, status_code=202)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Lỗi xử lý OCR: {exc}")

        timing = raw.get("timing_ms") or {}
        inference_time_ms = round(float(timing.get("detect", 0)) + float(timing.get("ocr", 0)))
        return {
            "status": "done",
            "text": raw.get("text", ""),
            "inference_time_ms": inference_time_ms,
            "model_name": "Qwen3-VL-8B-Instruct + LoRA (Modal)",
            "blocks": raw.get("blocks", []),
        }

    return web_app


# ==============================================================================
# 7. ENTRYPOINT CHẠY THỬ NGHIỆM TRỰC TIẾP TỪ MÁY LOCAL
# ==============================================================================
@app.local_entrypoint()
def main(img_path: str, conf: float = 0.40):
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Không tìm thấy ảnh tại: {img_path}")

    with open(img_path, "rb") as f:
        image_bytes = f.read()

    print(f"Đang xử lý toàn trang '{img_path}' qua DocLayout-YOLO + Qwen3-VL...")
    service = OCRService()
    res = service.process_image_bytes.remote(image_bytes=image_bytes, use_crop=True, conf=conf)

    print("\n" + "=" * 60)
    print(
        f"KẾT QUẢ NHẬN DIỆN ({len(res['blocks'])} khối "
        f"| Detect: {res['timing_ms']['detect']}ms | OCR: {res['timing_ms']['ocr']}ms)"
    )
    print("=" * 60)
    for b in res["blocks"]:
        print(f"\n--- [Khối #{b['index']} | conf={b['conf']} | bbox={b['bbox']}] ---")
        print(b["text"])

    print("\n" + "=" * 60)
    print("VĂN BẢN HOÀN CHỈNH:")
    print("=" * 60)
    print(res["text"])
