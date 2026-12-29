export const MAX_CHARACTERS = 10_000;

export interface Analysis {
  request_id: string;
  model_version: string;
  top: { label: string; score: number }[];
  needs_review: boolean;
  review_threshold: number | null;
}

export interface LabelMetrics {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface Metrics {
  rows: number;
  macro_f1: number;
  accuracy: number;
  top_3_accuracy: number;
  per_label: Record<string, LabelMetrics>;
  confusion_matrix: number[][];
}

export interface Report {
  available: boolean;
  split: string | null;
  first_date: string | null;
  last_date: string | null;
  champion: string | null;
  results: Record<string, { run_id: string; metrics: Metrics }>;
}

/** An error whose message can be shown to the user. */
export class ApiError extends Error {}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError("The service cannot be reached. Check that it is running, then try again.");
  }
  if (response.ok) return (await response.json()) as T;
  if (response.status === 422) {
    throw new ApiError(
      `The text was not accepted. Use 1 to ${MAX_CHARACTERS.toLocaleString("en")} characters.`,
    );
  }
  // The development proxy answers 502 or 500 when the API is not running.
  if (response.status >= 502) {
    throw new ApiError("The model is unavailable right now. Your text is still here, so you can try again.");
  }
  throw new ApiError("Something went wrong in the service. Please try again.");
}

export function analyze(text: string): Promise<Analysis> {
  return request("/v1/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
}

export function fetchReport(): Promise<Report> {
  return request("/v1/metrics");
}
