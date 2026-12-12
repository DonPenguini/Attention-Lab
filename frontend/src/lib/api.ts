import type {
  GenerateResponse,
  Health,
  InterveneResponse,
  InterventionSpec,
  ModelInfo,
} from "./types";

const BASE_URL: string = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const TIMEOUT_MS = 180_000; // first request may load Pythia-160M weights

export class ApiError extends Error {
  status?: number;
  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  let res: Response;
  try {
    res = await fetch(`${BASE_URL}${path}`, {
      ...init,
      signal: controller.signal,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError(
        "Request timed out. The backend may still be loading the model — try again, or check the server logs."
      );
    }
    throw new ApiError(
      `Cannot reach the AttentionLab backend at ${BASE_URL}. Start it with: uvicorn app.main:app --port 8000 (from backend/).`
    );
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    let detail = `Backend returned HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
      else if (Array.isArray(body?.detail)) detail = body.detail.map((d: { msg?: string }) => d?.msg ?? JSON.stringify(d)).join("; ");
    } catch {
      /* keep default */
    }
    if (res.status === 503) detail = `Model backend unavailable: ${detail}`;
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

function post<T>(path: string, body: unknown): Promise<T> {
  return request<T>(path, { method: "POST", body: JSON.stringify(body) });
}

export interface GenerationSettings {
  temperature: number;
  top_k: number;
  top_p: number;
  max_new_tokens: number;
  seed: number | null;
}

export const api = {
  baseUrl: BASE_URL,
  health: () => request<Health>("/api/health"),
  modelInfo: () => request<ModelInfo>("/api/model/info"),

  /**
   * Generate continuation from exact `token_ids` (preferred for token-by-token
   * clients) or from `prompt` text. `max_new_tokens: 0` returns only the
   * next-token distribution without appending any token.
   */
  generate: (input: {
    prompt?: string;
    token_ids?: number[];
    intervention?: InterventionSpec | null;
  } & GenerationSettings) => post<GenerateResponse>("/api/generate", { intervention: null, ...input }),

  /** Compare original vs intervened predictions/attention. max_new_tokens defaults to a pure snapshot (0). */
  intervene: (input: {
    prompt?: string;
    token_ids?: number[];
    intervention: InterventionSpec;
  } & GenerationSettings) => post<InterveneResponse>("/api/attention/intervene", input),
};

export const GREEDY: GenerationSettings = { temperature: 0, top_k: 0, top_p: 1, max_new_tokens: 1, seed: null };
