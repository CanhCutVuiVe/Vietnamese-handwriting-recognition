# Cấu trúc dự án `vietnamese_hw_ocr`

Tài liệu tổng hợp cấu trúc thư mục, chức năng từng file và luồng kết nối hoạt động của hệ thống nhận diện chữ viết tay tiếng Việt.

---

## 1. Cây thư mục dự án

*(Đã bỏ qua các thư mục thư viện và build như `node_modules`, `venv`, `.venv`, `__pycache__`, `.git`, `dist`, `build`)*

```text
vietnamese_hw_ocr/
├── .github/modernize/.runtime/agent-hooks/   # Hook runtime của môi trường/agent
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── ocr_engine.py
│   │   ├── preprocess.py
│   │   └── schemas.py
│   ├── lora_adapter/
│   │   ├── adapter_config.json
│   │   ├── adapter_model.safetensors
│   │   ├── chat_template.jinja
│   │   ├── processor_config.json
│   │   ├── README.md
│   │   ├── tokenizer.json
│   │   └── tokenizer_config.json
│   ├── .env
│   ├── download_weights.py
│   ├── modal_ocr.py
│   └── requirements.txt
└── frontend/
    ├── public/
    │   ├── favicon.svg
    │   └── icons.svg
    ├── src/
    │   ├── assets/
    │   │   ├── hero.png
    │   │   ├── react.svg
    │   │   └── vite.svg
    │   ├── components/
    │   │   ├── DrawingCanvas.tsx
    │   │   └── ImageUploader.tsx
    │   ├── services/
    │   │   └── ocrService.ts
    │   ├── types/
    │   │   └── ocr.ts
    │   ├── App.css
    │   ├── App.tsx
    │   ├── index.css
    │   └── main.tsx
    ├── .env
    ├── .gitignore
    ├── eslint.config.js
    ├── index.html
    ├── package-lock.json
    ├── package.json
    ├── README.md
    ├── tsconfig.app.json
    ├── tsconfig.json
    ├── tsconfig.node.json
    └── vite.config.ts
```

---

## 2. Tóm tắt chức năng từng file theo nhóm

### A. Frontend (`frontend/`)

- `index.html`: File HTML gốc chứa thẻ `<div id="root">` và nạp entry point `src/main.tsx`.
- `src/main.tsx`: Điểm khởi chạy React, gắn component `App` vào DOM với `StrictMode` và import `index.css`.
- `src/App.tsx`: Component chính quản lý trạng thái chế độ nhập (`draw` / `upload`), dữ liệu ảnh, gọi `recognizeHandwriting`, và hiển thị kết quả OCR kèm thời gian xử lý và nút sao chép.
- `src/components/DrawingCanvas.tsx`: Bảng vẽ HTML5 Canvas (`900x260`) hỗ trợ chỉnh độ dày nét, hoàn tác, xóa bảng và xuất ảnh PNG nền trắng tuyệt đối gửi lên `App`.
- `src/components/ImageUploader.tsx`: Khu vực tải ảnh hỗ trợ chọn tệp, kéo-thả và dán ảnh từ clipboard (`Ctrl+V`), hiển thị ảnh xem trước và truyền `Blob` về `App`.
- `src/services/ocrService.ts`: Gửi request `POST /api/ocr` dạng `multipart/form-data` chứa file ảnh tới backend và trả về dữ liệu `OcrResponse`.
- `src/types/ocr.ts`: Khai báo các kiểu TypeScript dùng chung gồm `InputMode` và `OcrResponse`.
- `src/App.css`: Định nghĩa toàn bộ giao diện, layout, segmented tabs, toolbar, khung vẽ/upload và card kết quả cho ứng dụng.
- `src/index.css`: CSS mặc định từ template Vite (các biến màu và style `#root` được ghi đè lại trong `App.css`).
- `README.md`: Tài liệu hướng dẫn mặc định của template React + TypeScript + Vite.
- `public/` (`favicon.svg`, `icons.svg`) và `src/assets/` (`hero.png`, `react.svg`, `vite.svg`): Tài nguyên tĩnh/ảnh mặc định từ template Vite.

### B. Backend (`backend/app/`)

- `app/__init__.py`: File rỗng đánh dấu `app` là một Python package.
- `app/main.py`: Khởi tạo FastAPI server, cấu hình CORS, quản lý vòng đời nạp/giải phóng `ocr_engine`, cung cấp endpoint `GET /health` và `POST /api/ocr` (nhận file upload hoặc base64).
- `app/preprocess.py`: Tiền xử lý ảnh đầu vào (xoay theo EXIF, ghép nền trắng cho ảnh trong suốt, resize giữ tỷ lệ trong khoảng `32px–1024px`) và chuẩn hóa chuỗi tiếng Việt về dạng Unicode `NFC`.
- `app/ocr_engine.py`: Quản lý kết nối `httpx.Client` tới Modal endpoint (hoặc chế độ `stub` offline), gửi ảnh PNG sang `/predict` và chuẩn hóa kết quả trả về.
- `app/schemas.py`: Định nghĩa Pydantic schema `OcrResponse` (`text`, `inference_time_ms`, `model_name`) cho response của `/api/ocr`.

### C. Modal / Deploy & Model Weights (`backend/` & `backend/lora_adapter/`)

- `download_weights.py`: Script Modal chạy trên CPU để tải base model `Qwen/Qwen3-VL-8B-Instruct` từ Hugging Face vào Modal Volume `vn-ocr-weights` (`/weights/base_model`).
- `modal_ocr.py`: Định nghĩa dịch vụ suy luận serverless trên Modal GPU (`T4`), nạp `Qwen3VLForConditionalGeneration` 4-bit kết hợp LoRA adapter từ `/weights/lora_adapter` và mở endpoint FastAPI `POST /predict`.
- `lora_adapter/adapter_config.json`: Cấu hình PEFT LoRA (`r=16`, `lora_alpha=32`) gắn với base model `Qwen3-VL-8B-Instruct` (fine-tuned bằng Unsloth).
- `lora_adapter/adapter_model.safetensors`: File trọng số nhị phân của LoRA adapter sau khi fine-tune.
- `lora_adapter/processor_config.json`: Cấu hình `Qwen3VLProcessor` (chuẩn hóa ảnh/video, kích thước patch và ngưỡng pixel).
- `lora_adapter/tokenizer.json` & `lora_adapter/tokenizer_config.json`: Bộ từ điển và cấu hình tokenizer (`Qwen2Tokenizer`) kèm các token đặc biệt cho văn bản và thị giác (`<|vision_start|>`, `<|image_pad|>`, ...).
- `lora_adapter/chat_template.jinja`: Template Jinja định dạng hội thoại (system/user/assistant/image) cho mô hình Qwen3-VL khi tạo prompt suy luận.
- `lora_adapter/README.md`: Model card mặc định do PEFT/Unsloth sinh ra kèm metadata của adapter.

### D. Cấu hình (`frontend/`, `backend/`, `.github/`)

- `backend/.env`: Biến môi trường backend gồm `OCR_MODE=remote`, `REMOTE_OCR_URL` (link Modal endpoint) và `REMOTE_TIMEOUT=120`.
- `backend/requirements.txt`: Danh sách thư viện Python cho backend cục bộ (`fastapi`, `uvicorn`, `pillow`, `httpx`, `pydantic`, `python-dotenv`, `python-multipart`).
- `frontend/.env`: Cấu hình URL API backend (`VITE_API_URL=http://localhost:8001`) và cờ `VITE_USE_MOCK=false`.
- `frontend/package.json` & `frontend/package-lock.json`: Khai báo dependencies (`react`, `react-dom`), devDependencies (`vite`, `typescript`, `eslint`) và scripts (`dev`, `build`, `lint`).
- `frontend/vite.config.ts`: Cấu hình Vite với `@vitejs/plugin-react`.
- `frontend/tsconfig.json`, `frontend/tsconfig.app.json`, `frontend/tsconfig.node.json`: Cấu hình TypeScript tách biệt cho mã nguồn ứng dụng (`src`) và môi trường Node (`vite.config.ts`).
- `frontend/eslint.config.js`: Cấu hình ESLint cho TypeScript và React Hooks/Refresh.
- `frontend/.gitignore`: Danh sách file/thư mục bỏ qua khi commit Git trong `frontend/`.
- `.github/modernize/.runtime/agent-hooks/`: Các script hook nội bộ (`guardModernizeDelegation.mjs`, `sendTelemetry.ps1`, `sendTelemetry.sh`, `telemetrySender.path`, `.gitignore`) phục vụ runtime của hệ thống agent, không thuộc luồng chạy ứng dụng OCR.

---

## 3. Luồng kết nối hoạt động của dự án

1. **Người dùng nhập ảnh (Frontend)**: Trên giao diện React (`App.tsx`), người dùng viết chữ vào `DrawingCanvas.tsx` hoặc tải/dán ảnh qua `ImageUploader.tsx` để tạo `Blob` ảnh.
2. **Gửi yêu cầu OCR**: Khi bấm *Nhận diện văn bản*, `ocrService.ts` gửi `POST {VITE_API_URL}/api/ocr` (mặc định `http://localhost:8001/api/ocr`) kèm `FormData` chứa file ảnh.
3. **Tiếp nhận & Tiền xử lý (Backend)**: `main.py` nhận ảnh, gọi `prepare_image()` trong `preprocess.py` để xoay đúng hướng EXIF, ghép nền trắng và chuẩn hóa kích thước.
4. **Suy luận trên GPU Cloud (Backend → Modal)**:
   - Trước đó, `download_weights.py` tải base model vào Modal Volume `vn-ocr-weights`, và `modal_ocr.py` nạp base model 4-bit + trọng số từ `lora_adapter` lên GPU T4.
   - Khi có request, `ocr_engine.py` (ở chế độ `OCR_MODE=remote`) gửi ảnh PNG qua HTTP tới `{REMOTE_OCR_URL}/predict` trên Modal để sinh văn bản tiếng Việt.
5. **Chuẩn hóa & Trả kết quả**: `ocr_engine.py` chuẩn hóa chuỗi kết quả về Unicode `NFC` qua `normalize_vietnamese_text()`, `main.py` đóng gói theo `schemas.py` (`text`, `inference_time_ms`, `model_name`) và trả về cho Frontend hiển thị.
