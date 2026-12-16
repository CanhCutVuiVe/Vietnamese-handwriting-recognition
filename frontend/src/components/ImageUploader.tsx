import React, { useCallback, useEffect, useRef, useState } from "react";
import ReactCrop, { type Crop, type PixelCrop } from "react-image-crop";
import "react-image-crop/dist/ReactCrop.css";

interface ImageUploaderProps {
  previewUrl: string | null;
  onImageReady: (blob: Blob | null, previewUrl: string | null) => void;
}

interface PercentBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface HistoryStep {
  sourceUrl: string;
  crop?: PercentBox;
}

// Xoay ảnh gốc theo góc 90 / -90 độ bằng Canvas
async function rotateImageFromUrl(
  imageUrl: string,
  degrees: number
): Promise<{ blob: Blob; url: string }> {
  const img = new Image();
  img.src = imageUrl;
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error("Không thể tải ảnh để xoay"));
  });

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Trình duyệt không hỗ trợ Canvas");

  const isVertical = Math.abs(degrees) % 180 === 90;
  canvas.width = isVertical ? img.height : img.width;
  canvas.height = isVertical ? img.width : img.height;

  ctx.translate(canvas.width / 2, canvas.height / 2);
  ctx.rotate((degrees * Math.PI) / 180);
  ctx.drawImage(img, -img.width / 2, -img.height / 2);

  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((b) => {
      if (b) resolve(b);
      else reject(new Error("Lỗi xuất ảnh sau khi xoay"));
    }, "image/png");
  });

  return { blob, url: URL.createObjectURL(blob) };
}

// Cắt ảnh theo tọa độ phần trăm trên độ phân giải gốc (naturalWidth/Height)
async function cropImageByPercent(
  imageUrl: string,
  box: PercentBox
): Promise<{ blob: Blob; url: string }> {
  const img = new Image();
  img.src = imageUrl;
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error("Không thể tải ảnh để cắt"));
  });

  const sx = (box.x / 100) * img.naturalWidth;
  const sy = (box.y / 100) * img.naturalHeight;
  const sw = Math.max(1, Math.round((box.width / 100) * img.naturalWidth));
  const sh = Math.max(1, Math.round((box.height / 100) * img.naturalHeight));

  const canvas = document.createElement("canvas");
  canvas.width = sw;
  canvas.height = sh;

  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Trình duyệt không hỗ trợ Canvas");

  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, sw, sh);

  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((b) => {
      if (b) resolve(b);
      else reject(new Error("Lỗi xuất ảnh sau khi cắt"));
    }, "image/png");
  });

  return { blob, url: URL.createObjectURL(blob) };
}

function isSameBox(a?: PercentBox, b?: PercentBox): boolean {
  if (!a && !b) return true;
  if (!a || !b) return false;
  return (
    Math.abs(a.x - b.x) < 0.1 &&
    Math.abs(a.y - b.y) < 0.1 &&
    Math.abs(a.width - b.width) < 0.1 &&
    Math.abs(a.height - b.height) < 0.1
  );
}

export const ImageUploader: React.FC<ImageUploaderProps> = ({
  previewUrl,
  onImageReady,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const emittedUrlRef = useRef<string | null>(null);
  const trackedSourceUrlsRef = useRef<Set<string>>(new Set());

  const [isDragging, setIsDragging] = useState(false);
  const [fileName, setFileName] = useState<string | null>(null);
  const [sourceUrl, setSourceUrl] = useState<string | null>(null);
  const [crop, setCrop] = useState<Crop>();
  const [history, setHistory] = useState<HistoryStep[]>([]);
  const [isProcessing, setIsProcessing] = useState(false);

  const trackSourceUrl = (url: string) => {
    if (url.startsWith("blob:")) {
      trackedSourceUrlsRef.current.add(url);
    }
    return url;
  };

  const cleanupAllTrackedUrls = useCallback(() => {
    trackedSourceUrlsRef.current.forEach((url) => URL.revokeObjectURL(url));
    trackedSourceUrlsRef.current.clear();
  }, []);

  // Gửi ảnh kết quả ra ngoài và dọn dẹp URL output cũ
  const emitReady = useCallback(
    (blob: Blob | null, nextPreviewUrl: string | null) => {
      if (
        emittedUrlRef.current &&
        emittedUrlRef.current !== nextPreviewUrl &&
        emittedUrlRef.current.startsWith("blob:")
      ) {
        URL.revokeObjectURL(emittedUrlRef.current);
      }
      emittedUrlRef.current = nextPreviewUrl;
      onImageReady(blob, nextPreviewUrl);
    },
    [onImageReady]
  );

  // Xuất đúng Blob tương ứng với một bước trong lịch sử
  const emitHistoryStep = useCallback(
    async (step: HistoryStep) => {
      if (step.crop && step.crop.width > 0 && step.crop.height > 0) {
        const { blob, url } = await cropImageByPercent(step.sourceUrl, step.crop);
        emitReady(blob, url);
      } else {
        const res = await fetch(step.sourceUrl);
        const blob = await res.blob();
        emitReady(blob, URL.createObjectURL(blob));
      }
    },
    [emitReady]
  );

  const processFile = useCallback(
    (file: File) => {
      if (!file.type.startsWith("image/")) return;
      cleanupAllTrackedUrls();

      const nextSourceUrl = trackSourceUrl(URL.createObjectURL(file));
      const nextOutUrl = URL.createObjectURL(file);

      setFileName(file.name || "Ảnh đã dán");
      setSourceUrl(nextSourceUrl);
      setCrop(undefined);
      setHistory([{ sourceUrl: nextSourceUrl }]);
      emitReady(file, nextOutUrl);
    },
    [cleanupAllTrackedUrls, emitReady]
  );

  const handleClear = () => {
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
    cleanupAllTrackedUrls();
    setFileName(null);
    setSourceUrl(null);
    setCrop(undefined);
    setHistory([]);
    emitReady(null, null);
  };

  // Xoay ảnh 90 độ (trái: -90, phải: 90)
  const handleRotate = async (degrees: number) => {
    if (!sourceUrl || isProcessing) return;
    setIsProcessing(true);
    try {
      const { blob, url } = await rotateImageFromUrl(sourceUrl, degrees);
      const trackedUrl = trackSourceUrl(url);
      const nextOutUrl = URL.createObjectURL(blob);

      setSourceUrl(trackedUrl);
      setCrop(undefined);
      setHistory((prev) => [...prev.slice(-19), { sourceUrl: trackedUrl }]);
      emitReady(blob, nextOutUrl);
    } finally {
      setIsProcessing(false);
    }
  };

  // Lưu bước khi kéo xong khung cắt
  const handleCropComplete = async (
    pixelCrop: PixelCrop,
    percentCrop: Crop
  ) => {
    if (!sourceUrl || pixelCrop.width < 5 || pixelCrop.height < 5) return;

    const box: PercentBox = {
      x: percentCrop.x,
      y: percentCrop.y,
      width: percentCrop.width,
      height: percentCrop.height,
    };

    const lastStep = history[history.length - 1];
    if (lastStep && lastStep.sourceUrl === sourceUrl && isSameBox(lastStep.crop, box)) {
      return;
    }

    setHistory((prev) => [...prev.slice(-19), { sourceUrl, crop: box }]);
    const { blob, url } = await cropImageByPercent(sourceUrl, box);
    emitReady(blob, url);
  };

  // Hủy khung cắt hiện tại (Esc hoặc nút Bỏ vùng cắt)
  const handleResetCrop = useCallback(async () => {
    if (!sourceUrl || isProcessing) return;
    const hasCrop = Boolean(crop && crop.width > 0 && crop.height > 0);
    if (!hasCrop) return;

    setCrop(undefined);
    setHistory((prev) => [...prev.slice(-19), { sourceUrl, crop: undefined }]);
    const res = await fetch(sourceUrl);
    const blob = await res.blob();
    emitReady(blob, URL.createObjectURL(blob));
  }, [crop, emitReady, isProcessing, sourceUrl]);

  // Hoàn tác về bước trước (Ctrl + Z hoặc nút Hoàn tác)
  const handleUndo = useCallback(async () => {
    if (history.length <= 1 || isProcessing) return;
    setIsProcessing(true);
    try {
      const nextHistory = history.slice(0, -1);
      const target = nextHistory[nextHistory.length - 1];

      setHistory(nextHistory);
      setSourceUrl(target.sourceUrl);
      setCrop(
        target.crop
          ? {
              unit: "%",
              x: target.crop.x,
              y: target.crop.y,
              width: target.crop.width,
              height: target.crop.height,
            }
          : undefined
      );
      await emitHistoryStep(target);
    } finally {
      setIsProcessing(false);
    }
  }, [emitHistoryStep, history, isProcessing]);

  const hasActiveCrop = Boolean(crop && crop.width > 0 && crop.height > 0);
  const canUndo = history.length > 1;

  // Phím tắt Ctrl + Z (Hoàn tác) và Esc (Bỏ vùng cắt)
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isTypingField =
        target?.tagName === "INPUT" ||
        target?.tagName === "TEXTAREA" ||
        target?.isContentEditable;
      if (isTypingField) return;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !e.shiftKey) {
        if (canUndo) {
          e.preventDefault();
          handleUndo();
        }
      } else if (e.key === "Escape" && hasActiveCrop) {
        e.preventDefault();
        handleResetCrop();
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [canUndo, handleResetCrop, handleUndo, hasActiveCrop]);

  // Đồng bộ nếu component cha reset previewUrl về null
  useEffect(() => {
    if (!previewUrl && sourceUrl) {
      cleanupAllTrackedUrls();
      setSourceUrl(null);
      setFileName(null);
      setCrop(undefined);
      setHistory([]);
    }
  }, [cleanupAllTrackedUrls, previewUrl, sourceUrl]);

  // Dán ảnh từ clipboard (Ctrl + V)
  useEffect(() => {
    const handlePaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            processFile(file);
            break;
          }
        }
      }
    };
    window.addEventListener("paste", handlePaste);
    return () => window.removeEventListener("paste", handlePaste);
  }, [processFile]);

  // Dọn dẹp toàn bộ URL tạm khi component bị hủy
  useEffect(() => {
    return () => {
      cleanupAllTrackedUrls();
    };
  }, [cleanupAllTrackedUrls]);

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) processFile(file);
  };

  return (
    <div className="input-panel">
      <div className="panel-toolbar">
        <div className="file-status">
          <span
            className={`status-dot ${sourceUrl ? "ready" : ""}`}
            aria-hidden="true"
          />
          <span className="toolbar-label file-name">
            {sourceUrl ? `Đã chọn: ${fileName ?? "ảnh"}` : "Chưa chọn ảnh"}
          </span>
        </div>

        <div className="toolbar-actions">
          <button
            type="button"
            className="btn-secondary"
            onClick={() => fileInputRef.current?.click()}
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="17 8 12 3 7 8" />
              <line x1="12" y1="3" x2="12" y2="15" />
            </svg>
            <span>Chọn ảnh</span>
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={() => handleRotate(-90)}
            disabled={!sourceUrl || isProcessing}
            title="Xoay trái 90°"
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8" />
              <path d="M3 3v5h5" />
            </svg>
            <span>Xoay trái</span>
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={() => handleRotate(90)}
            disabled={!sourceUrl || isProcessing}
            title="Xoay phải 90°"
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8" />
              <path d="M21 3v5h-5" />
            </svg>
            <span>Xoay phải</span>
          </button>

          <button
            type="button"
            className="btn-secondary"
            onClick={handleUndo}
            disabled={!canUndo || isProcessing}
            title="Hoàn tác thao tác trước (Ctrl + Z)"
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <polyline points="9 14 4 9 9 4" />
              <path d="M20 20v-7a4 4 0 0 0-4-4H4" />
            </svg>
            <span>Hoàn tác</span>
          </button>

        
          <button
            type="button"
            className="btn-secondary btn-danger-ghost"
            onClick={handleClear}
            disabled={!sourceUrl}
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <polyline points="3 6 5 6 21 6" />
              <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
            </svg>
            <span>Xóa ảnh</span>
          </button>
        </div>
      </div>

      <div
        className={`upload-zone ${isDragging ? "dragging" : ""} ${sourceUrl ? "has-preview" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => {
          if (!sourceUrl) fileInputRef.current?.click();
        }}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) processFile(file);
          }}
        />

        {sourceUrl ? (
          <ReactCrop
            crop={crop}
            onChange={(_, percentCrop) => setCrop(percentCrop)}
            onComplete={(pixelCrop, percentCrop) =>
              handleCropComplete(pixelCrop, percentCrop)
            }
            className="crop-container"
          >
            <img
              src={sourceUrl}
              alt="Ảnh chữ viết tay"
              className="uploaded-preview"
            />
          </ReactCrop>
        ) : (
          <div className="upload-placeholder">
            <div className="upload-icon-wrap" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                <polyline points="17 8 12 3 7 8" />
                <line x1="12" y1="3" x2="12" y2="15" />
              </svg>
            </div>
            <p className="upload-title">
              Kéo thả ảnh vào đây hoặc <span>bấm để chọn tệp</span>
            </p>
            <p className="upload-shortcut">
              Hoặc dán trực tiếp từ bộ nhớ tạm bằng <kbd>Ctrl</kbd> + <kbd>V</kbd>
            </p>
          </div>
        )}
      </div>

      <p className="hint-text">
        {sourceUrl
          ? "Kéo chuột trên ảnh để khoanh vùng chữ. Nhấn Ctrl+Z để hoàn tác hoặc Esc để bỏ vùng cắt."
          : "Hỗ trợ PNG, JPG, WEBP (kéo thả, chọn tệp hoặc dán Ctrl+V)."}
      </p>
    </div>
  );
};