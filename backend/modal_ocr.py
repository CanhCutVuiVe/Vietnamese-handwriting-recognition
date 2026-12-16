import os
import modal

# ==============================================================================
# 1. CẤU HÌNH IMAGE & VOLUMES (Gộp thư viện cho cả DocLayout-YOLO và Qwen3-VL)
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

# Image nhẹ riêng cho web endpoint: chỉ proxy + polling, KHÔNG cần GPU/torch
web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi[standard]",
        "python-multipart",
    )
)

app = modal.App("vietnamese-hw-ocr", image=ocr_image)

# Mount cả 2 Volume để lấy weights của Qwen và weights của DocLayout-YOLO
weights_vol = modal.Volume.from_name("vn-ocr-weights", create_if_missing=True)

# ==============================================================================
# 2. CẤU HÌNH THAM SỐ MÔ HÌNH
# ==============================================================================
YOLO_MODEL_PATH = "/weights/doclayout_yolo/best.pt"

OCR_PROMPT = (
    "Đọc chính xác dòng chữ viết tay tiếng Việt trong ảnh. "
    "Chỉ trả về duy nhất nội dung văn bản, không giải thích hay thêm ký tự khác."
)
MIN_PIXELS = 384 * 28 * 28
MAX_PIXELS = 1280 * 28 * 28
MAX_NEW_TOKENS = 512


# ==============================================================================
# 3. HÀM HẬU XỬ LÝ CẮT KHỐI DÒNG (TÁCH RANH GIỚI THEO KHE TRẮNG NÉT MỰC)
# ==============================================================================
def snap_to_ink_valley(gray_img, target_y: int, x1: int, x2: int, search_radius: int = 25) -> int:
    """Dò tìm hàng ngang ít mực chữ nhất quanh target_y để cắt gọn vào khe giữa 2 dòng."""
    import numpy as np

    h, w = gray_img.shape
    y_min = max(0, target_y - search_radius)
    y_max = min(h - 1, target_y + search_radius)
    if y_max <= y_min:
        return target_y

    roi = gray_img[y_min:y_max, max(0, x1):min(w, x2)]
    if roi.size == 0:
        return target_y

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

    # Bước 1: Loại bỏ box con nằm lọt hoàn toàn (>85%) trong box lớn hơn
    cleaned = []
    for i in range(len(items)):
        x1, y1, x2, y2, _ = items[i]
        area_i = (x2 - x1) * (y2 - y1)
        is_contained = False
        for j in range(len(items)):
            if i == j:
                continue
            kx1, ky1, kx2, ky2, _ = items[j]
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if area_i > 0 and (inter / area_i) > 0.85:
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

        if x_overlap > 0.3 * min_w and py2 > cy1:
            if cy2 <= py2 + 10:
                continue

            raw_split_y = int(py2) if p_conf >= c_conf else int(cy1)
            raw_split_y = max(int(cy1), min(int(py2), raw_split_y))

            shared_x1 = int(min(px1, cx1))
            shared_x2 = int(max(px2, cx2))
            clean_split_y = snap_to_ink_valley(gray_img, raw_split_y, shared_x1, shared_x2)

            prev[3] = clean_split_y
            curr_copy = curr.copy()
            curr_copy[1] = clean_split_y

            if (curr_copy[3] - curr_copy[1]) > 18:
                resolved.append(curr_copy)
        else:
            resolved.append(curr.copy())

    return np.array(resolved)


# ==============================================================================
# 4. SERVICE CHÍNH: DETECT + CROP + OCR
# ==============================================================================
@app.cls(
    gpu="L40S",         # T thích siêu xịn cơ
    volumes={"/weights": weights_vol,},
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
            BitsAndBytesConfig,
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

        adapter_path = "/weights/lora_adapter_multiline"
        if not os.path.exists(adapter_path) and os.path.exists("/data/lora_adapter_multiline"):
            adapter_path = "/data/lora_adapter_multiline"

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
        for idx, item in enumerate(clean_blocks):
            x1, y1, x2, y2, score = item
            bw = x2 - x1

            nx1 = max(0, int(x1 - bw * pad_x_ratio))
            ny1 = max(0, int(y1 - 2))
            nx2 = min(w, int(x2 + bw * pad_x_ratio))
            ny2 = min(h, int(y2 + 2))

            crop_rgb = img_rgb[ny1:ny2, nx1:nx2]
            crops.append({
                "index": idx,
                "bbox": [nx1, ny1, nx2, ny2],
                "conf": round(float(score), 3),
                "image": Image.fromarray(crop_rgb),
            })

        return crops

    def _generate_batch(self, pil_images: list, batch_size: int = 4) -> list[str]:
        """Chạy OCR theo từng batch nhỏ để tối ưu tốc độ trên GPU L4 mà không tràn VRAM."""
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
                results.extend([t.strip() for t in decoded])
        finally:
            self.processor.tokenizer.padding_side = orig_padding_side

        return results

    @modal.method()
    def process_image_bytes(self, image_bytes: bytes, use_crop: bool = True, conf: float = 0.40) -> dict:
        import io
        import time
        from PIL import Image

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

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
        print(f"[PIPELINE] blocks={len(blocks)} | detect={detect_ms:.0f}ms | ocr={ocr_ms:.0f}ms")

        return {
            "text": full_text,
            "blocks": block_results,
            "timing_ms": {
                "detect": round(detect_ms, 1),
                "ocr": round(ocr_ms, 1),
            },
        }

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
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @web_app.post("/accept")
    async def accept_job(
        file: UploadFile = File(...),
        use_crop: bool = Query(True, description="Bật/tắt bước tự động cắt khối dòng bằng YOLO"),
        conf: float = Query(0.40, description="Ngưỡng độ tự tin của YOLO"),
    ):
        # Đọc ảnh và spawn job GPU bất đồng bộ, trả ngay call_id để client poll
        image_bytes = await file.read()
        call = OCRService().process_image_bytes.spawn(
            image_bytes=image_bytes,
            use_crop=use_crop,
            conf=conf,
        )
        return {"call_id": call.object_id}

    @web_app.get("/result/{call_id}")
    async def poll_results(call_id: str):
        # Lấy lại FunctionCall theo id để hỏi kết quả (hoặc báo "chưa xong")
        function_call = modal.FunctionCall.from_id(call_id)
        try:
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
# 5. ENTRYPOINT CHẠY THỬ NGHIỆM TRỰC TIẾP TỪ MÁY LOCAL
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
    print(f"KẾT QUẢ NHẬN DIỆN ({len(res['blocks'])} khối | Detect: {res['timing_ms']['detect']}ms | OCR: {res['timing_ms']['ocr']}ms)")
    print("=" * 60)
    for b in res["blocks"]:
        print(f"\n--- [Khối #{b['index']} | conf={b['conf']} | bbox={b['bbox']}] ---")
        print(b["text"])

    print("\n" + "=" * 60)
    print("VĂN BẢN HOÀN CHỈNH:")
    print("=" * 60)
    print(res["text"])
