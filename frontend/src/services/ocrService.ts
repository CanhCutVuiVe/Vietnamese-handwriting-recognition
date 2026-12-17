import type { OcrResponse } from "../types/ocr";

const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8001";

const POLL_INTERVAL_MS = 3000;
const MAX_WAIT_MS = 10 * 60 * 1000; // 10 phút: đủ cho GPU cold-start ở lần gọi đầu

interface AcceptResponse {
  call_id: string;
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export async function recognizeHandwriting(
  imageBlob: Blob,
  onStatus?: (message: string) => void,
  useCrop: boolean = true,
): Promise<OcrResponse> {
  onStatus?.("Đang gửi ảnh lên máy chủ…");

  // 1) Nộp ảnh, nhận ngay call_id (không chờ GPU xử lý xong)
  const formData = new FormData();
  formData.append("file", imageBlob, "handwriting.png");

  const params = new URLSearchParams();
  params.append("use_crop", useCrop.toString());

  const acceptResponse = await fetch(`${API_BASE_URL}/accept?${params.toString()}`, {
    method: "POST",
    body: formData,
  });

  if (!acceptResponse.ok) {
    const errText = await acceptResponse.text();
    throw new Error(`Lỗi máy chủ (${acceptResponse.status}): ${errText}`);
  }

  const { call_id } = (await acceptResponse.json()) as AcceptResponse;
  if (!call_id) {
    throw new Error("Máy chủ không trả về call_id hợp lệ.");
  }

  onStatus?.("GPU đang khởi động và xử lý (lần đầu có thể mất vài phút)…");

  // 2) Poll kết quả cho tới khi xong (202 = vẫn đang xử lý)
  const startedAt = Date.now();
  while (true) {
    if (Date.now() - startedAt > MAX_WAIT_MS) {
      throw new Error("Hết thời gian chờ kết quả OCR. Vui lòng thử lại.");
    }

    const resultResponse = await fetch(
      `${API_BASE_URL}/result/${encodeURIComponent(call_id)}`,
    );

    if (resultResponse.status === 202) {
      await delay(POLL_INTERVAL_MS);
      continue;
    }

    if (!resultResponse.ok) {
      const errText = await resultResponse.text();
      throw new Error(`Lỗi máy chủ (${resultResponse.status}): ${errText}`);
    }

    return (await resultResponse.json()) as OcrResponse;
  }
}