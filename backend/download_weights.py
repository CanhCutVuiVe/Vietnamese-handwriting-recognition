import modal

# Image gọn nhẹ chỉ cần huggingface_hub
dl_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "huggingface_hub[hf_transfer]"
).env({"HF_HUB_ENABLE_HF_TRANSFER": "1"}) # Tăng tốc độ tải tối đa trên server

app = modal.App("download-ocr-weights", image=dl_image)
weights_vol = modal.Volume.from_name("vn-ocr-weights", create_if_missing=True)

# Không truyền tham số gpu= để chạy bằng CPU tiết kiệm chi phí
@app.function(
    volumes={"/weights": weights_vol},
    timeout=1800,  # Cho phép chạy tối đa 30 phút nếu model rất lớn
)
def fetch_from_hf():
    from huggingface_hub import snapshot_download

    print("Đang tải base model vào Volume...")
    snapshot_download(
        repo_id="Qwen/Qwen3-VL-8B-Instruct", # Thay bằng tên repo model của bạn
        local_dir="/weights/base_model",
        local_dir_use_symlinks=False,
    )

    # Bắt buộc gọi commit() để lưu chắc chắn dữ liệu xuống ổ đĩa mạng
    weights_vol.commit()
    print("Đã lưu xong weights vào /weights/base_model!")

@app.local_entrypoint()
def main():
    fetch_from_hf.remote()