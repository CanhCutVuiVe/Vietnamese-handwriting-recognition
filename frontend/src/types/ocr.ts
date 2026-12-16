export type InputMode = "draw" | "upload";

export interface OcrResponse {
  text: string;
  inference_time_ms: number;
  model_name?: string;
}





