import { useCallback, useState } from "react";
import "./App.css";
import { DrawingCanvas } from "./components/DrawingCanvas";
import { ImageUploader } from "./components/ImageUploader";
import { recognizeHandwriting } from "./services/ocrService";
import type { InputMode, OcrResponse } from "./types/ocr";

export function App() {
  const [mode, setMode] = useState<InputMode>("draw");
  const [imageBlob, setImageBlob] = useState<Blob | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [result, setResult] = useState<OcrResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState<boolean>(false);
  const [status, setStatus] = useState<string | null>(null);

  const handleModeChange = (nextMode: InputMode) => {
    setMode(nextMode);
    setImageBlob(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
  };

  const handleImageReady = useCallback((blob: Blob | null, url: string | null) => {
    setImageBlob(blob);
    setPreviewUrl(url);
    setError(null);
  }, []);

  const handleRecognize = async () => {
    if (!imageBlob) return;
    setIsLoading(true);
    setError(null);
    setCopied(false);

    try {
      const data = await recognizeHandwriting(imageBlob, setStatus, false);
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Không thể kết nối tới máy chủ OCR.");
    } finally {
      setStatus(null);
      setIsLoading(false);
    }
  };

  const handleCopy = async () => {
    if (!result?.text) return;
    await navigator.clipboard.writeText(result.text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleDownload = () => {
    if (!result?.text) return;
    const blob = new Blob([result.text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "ket-qua-nhan-dien.txt";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="page-shell">
      <main className="container">
        <header className="header">
          <div className="model-pill">
            <span className="model-dot" aria-hidden="true" />
            <span>Qwen3-VL-8B · QLoRA</span>
          </div>
          <h1>Nhận diện chữ viết tay tiếng Việt</h1>
          <p className="subtitle">
            Viết trực tiếp trên bảng hoặc tải lên ảnh chữ viết 
          </p>
        </header>

        <div className="ocr-workspace">
          <section className="card input-card">
            <div className="tabs-wrapper">
              <div className="tabs" role="tablist" aria-label="Chế độ nhập liệu">
                <button
                  type="button"
                  role="tab"
                  aria-selected={mode === "draw"}
                  className={`tab ${mode === "draw" ? "active" : ""}`}
                  onClick={() => handleModeChange("draw")}
                >
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                    <path d="M12 20h9" />
                    <path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4Z" />
                  </svg>
                  <span>Viết trực tiếp trên bảng</span>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={mode === "upload"}
                  className={`tab ${mode === "upload" ? "active" : ""}`}
                  onClick={() => handleModeChange("upload")}
                >
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                    <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
                    <circle cx="8.5" cy="8.5" r="1.5" />
                    <path d="m21 15-5-5L5 21" />
                  </svg>
                  <span>Tải ảnh lên</span>
                </button>
              </div>
            </div>

            {mode === "draw" ? (
              <DrawingCanvas onImageReady={handleImageReady} />
            ) : (
              <ImageUploader previewUrl={previewUrl} onImageReady={handleImageReady} />
            )}

            <div className="submit-row">
              <button
                type="button"
                className="btn-primary"
                disabled={!imageBlob || isLoading}
                onClick={handleRecognize}
              >
                {isLoading ? (
                  <>
                    <span className="spinner" aria-hidden="true" />
                    <span>{status ?? "Đang nhận diện..."}</span>
                  </>
                ) : (
                  <span>Nhận diện văn bản</span>
                )}
              </button>
            </div>
          </section>

          <section className="card result-card">
            <div className="result-header">
              <span className="result-label">Kết quả nhận diện</span>
              <div className="result-meta">
                {result && (
                  <span className="badge">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                      <circle cx="12" cy="12" r="10" />
                      <polyline points="12 6 12 12 16 14" />
                    </svg>
                    <span>{result.inference_time_ms} ms</span>
                  </span>
                )}
                <button
                  type="button"
                  className={`btn-secondary btn-icon ${copied ? "copied" : ""}`}
                  onClick={handleCopy}
                  disabled={!result?.text}
                  title={copied ? "Đã sao chép" : "Sao chép"}
                  aria-label={copied ? "Đã sao chép" : "Sao chép"}
                >
                  {copied ? (
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                      <polyline points="20 6 9 17 4 12" />
                    </svg>
                  ) : (
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                      <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
                      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
                    </svg>
                  )}
                </button>
                <button
                  type="button"
                  className="btn-secondary btn-icon"
                  onClick={handleDownload}
                  disabled={!result?.text}
                  title="Tải xuống dạng văn bản"
                  aria-label="Tải xuống dạng văn bản"
                >
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                    <polyline points="7 10 12 15 17 10" />
                    <line x1="12" y1="15" x2="12" y2="3" />
                  </svg>
                </button>
              </div>
            </div>

            {error && (
              <div className="error-box" role="alert">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                  <circle cx="12" cy="12" r="10" />
                  <line x1="12" y1="8" x2="12" y2="12" />
                  <line x1="12" y1="16" x2="12.01" y2="16" />
                </svg>
                <span>{error}</span>
              </div>
            )}

            <textarea
              className="result-output"
              value={result?.text ?? ""}
              readOnly={!result}
              onChange={(e) => {
                if (result) setResult({ ...result, text: e.target.value });
              }}
              placeholder="Kết quả nhận diện sẽ hiển thị tại đây…"
              aria-label="Kết quả nhận diện"
            />
          </section>
        </div>
      </main>
    </div>
  );
}

export default App;
