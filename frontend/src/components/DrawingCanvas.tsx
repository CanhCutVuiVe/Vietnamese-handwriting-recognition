import { useEffect, useRef, useState } from "react";
import type React from "react";

interface DrawingCanvasProps {
  onImageReady: (blob: Blob | null, previewUrl: string | null) => void;
}

const CANVAS_WIDTH = 900;
const CANVAS_HEIGHT = 260;

export const DrawingCanvas: React.FC<DrawingCanvasProps> = ({ onImageReady }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const [isEraser, setIsEraser] = useState(false);
  const [lineWidth, setLineWidth] = useState(5);
  const [history, setHistory] = useState<ImageData[]>([]);

  const fillWhiteBackground = (ctx: CanvasRenderingContext2D) => {
    ctx.fillStyle = "#FFFFFF";
    ctx.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    fillWhiteBackground(ctx);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#111827";
  }, []);

  const exportCanvasImage = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    // Tạo canvas phụ để đảm bảo 100% nền trắng tuyệt đối trước khi xuất PNG
    const exportCanvas = document.createElement("canvas");
    exportCanvas.width = CANVAS_WIDTH;
    exportCanvas.height = CANVAS_HEIGHT;
    const exportCtx = exportCanvas.getContext("2d");
    if (!exportCtx) return;

    exportCtx.fillStyle = "#FFFFFF";
    exportCtx.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);
    exportCtx.drawImage(canvas, 0, 0);

    exportCanvas.toBlob((blob) => {
      if (blob) {
        const url = URL.createObjectURL(blob);
        onImageReady(blob, url);
      }
    }, "image/png");
  };

  const getCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    const scaleX = CANVAS_WIDTH / rect.width;
    const scaleY = CANVAS_HEIGHT / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;

    canvas.setPointerCapture(e.pointerId);
    const snapshot = ctx.getImageData(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);
    setHistory((prev) => [...prev.slice(-19), snapshot]);

    const { x, y } = getCoords(e);
    ctx.globalCompositeOperation = isEraser ? "destination-out" : "source-over";
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x, y); // Chấm được cả dấu chấm (i, j, dấu nặng)
    ctx.stroke();
    setIsDrawing(true);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawing) return;
    const ctx = canvasRef.current?.getContext("2d");
    if (!ctx) return;

    const { x, y } = getCoords(e);
    ctx.lineTo(x, y);
    ctx.stroke();
  };

  const handlePointerUp = () => {
    if (!isDrawing) return;
    setIsDrawing(false);
    exportCanvasImage();
  };

  const handleUndo = () => {
    const ctx = canvasRef.current?.getContext("2d");
    if (!ctx || history.length === 0) return;

    const lastState = history[history.length - 1];
    ctx.putImageData(lastState, 0, 0);
    const nextHistory = history.slice(0, -1);
    setHistory(nextHistory);

    if (nextHistory.length === 0) {
      onImageReady(null, null);
    } else {
      exportCanvasImage();
    }
  };

  const handleClear = () => {
    const ctx = canvasRef.current?.getContext("2d");
    if (!ctx) return;

    fillWhiteBackground(ctx);
    setHistory([]);
    onImageReady(null, null);
  };

  return (
    <div className="input-panel">
      <div className="panel-toolbar">
        <label className="stroke-control">
          <span className="stroke-preview" aria-hidden="true">
            <span
              className="stroke-dot"
              style={{ width: `${lineWidth + 2}px`, height: `${lineWidth + 2}px` }}
            />
          </span>
          <span className="toolbar-label">Độ dày nét</span>
          <input
            className="stroke-slider"
            type="range"
            min={2}
            max={12}
            value={lineWidth}
            onChange={(e) => setLineWidth(Number(e.target.value))}
          />
          <span className="size-badge">{lineWidth}px</span>
        </label>

        <div className="toolbar-actions">
          <button
            type="button"
            className={`btn-secondary ${isEraser ? "active" : ""}`}
            onClick={() => setIsEraser((prev) => !prev)}
            title={isEraser ? "Đang bật tẩy" : "Bật tẩy"}
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <path d="m7 21-4.3-4.3c-1-1-1-2.5 0-3.4l9.6-9.6c1-1 2.5-1 3.4 0l5.6 5.6c1 1 1 2.5 0 3.4L13 21" />
              <path d="M22 21H7" />
              <path d="m5 11 9 9" />
            </svg>
            <span>Tẩy</span>
          </button>
          <button
            type="button"
            className="btn-secondary"
            onClick={handleUndo}
            disabled={history.length === 0}
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <path d="M3 7v6h6" />
              <path d="M21 17a9 9 0 0 0-9-9 9 9 0 0 0-6 2.3L3 13" />
            </svg>
            <span>Hoàn tác</span>
          </button>
          <button
            type="button"
            className="btn-secondary btn-danger-ghost"
            onClick={handleClear}
            disabled={history.length === 0}
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <polyline points="3 6 5 6 21 6" />
              <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
            </svg>
            <span>Xóa bảng</span>
          </button>
        </div>
      </div>

      <canvas
        ref={canvasRef}
        width={CANVAS_WIDTH}
        height={CANVAS_HEIGHT}
        className={`drawing-board ${isEraser ? "eraser-active" : ""}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
      />

      <p className="hint-text">
        Viết chữ theo một dòng ngang vào khung trắng phía trên.
      </p>
    </div>
  );
};
