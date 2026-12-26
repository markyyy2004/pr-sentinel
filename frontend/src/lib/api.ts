import type {
  AnalyzeRequest,
  FeedbackRead,
  FeedbackRequest,
  ReviewDetail,
  ReviewList,
  StatsResponse,
} from "./types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(
  /\/+$/,
  "",
);

/** An HTTP error from the API (status > 0) or a network failure (status 0). */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly detail?: unknown,
  ) {
    super(message);
    this.name = "ApiError";
  }

  /** Short label such as "422 Unprocessable" for error banners. */
  get label(): string {
    if (this.status === 0) return "Network error";
    const names: Record<number, string> = {
      400: "Bad Request",
      404: "Not Found",
      409: "Conflict",
      413: "Payload Too Large",
      422: "Unprocessable",
      429: "Rate Limited",
      500: "Server Error",
      502: "Bad Gateway",
      503: "Unavailable",
      504: "Gateway Timeout",
    };
    return `${this.status} ${names[this.status] ?? "Error"}`;
  }
}

interface ValidationIssue {
  loc?: (string | number)[];
  msg?: string;
}

/** Turn FastAPI's `detail` (string, or a list of validation issues) into readable text. */
function describeDetail(detail: unknown): string | null {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const parts = (detail as ValidationIssue[]).map((issue) => {
      const loc = (issue.loc ?? []).filter((p) => p !== "body").join(".");
      const msg = (issue.msg ?? "invalid value").replace(/^Value error, /, "");
      return loc ? `${loc}: ${msg}` : msg;
    });
    return parts.join("; ") || null;
  }
  return null;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      ...init,
      headers: { Accept: "application/json", ...(init?.body ? { "Content-Type": "application/json" } : {}), ...init?.headers },
      cache: "no-store",
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(
      `Could not reach the PR Sentinel API at ${API_URL}. Is the backend running?`,
      0,
    );
  }

  const text = await res.text();
  let body: unknown = null;
  if (text) {
    try {
      body = JSON.parse(text);
    } catch {
      body = text;
    }
  }

  if (!res.ok) {
    const detail = body && typeof body === "object" && "detail" in body ? (body as { detail: unknown }).detail : body;
    const message = describeDetail(detail) ?? res.statusText ?? "Request failed";
    throw new ApiError(message, res.status, detail);
  }
  return body as T;
}

export const api = {
  /** POST /api/reviews/analyze — exactly one of `raw_diff` / `pr_url` is required. */
  analyze(body: AnalyzeRequest, signal?: AbortSignal): Promise<ReviewDetail> {
    return request("/api/reviews/analyze", { method: "POST", body: JSON.stringify(body), signal });
  },

  /** GET /api/reviews?page=&page_size= (page >= 1, 1 <= page_size <= 100). */
  listReviews(page = 1, pageSize = 20, signal?: AbortSignal): Promise<ReviewList> {
    const qs = new URLSearchParams({ page: String(page), page_size: String(pageSize) });
    return request(`/api/reviews?${qs}`, { signal });
  },

  /** GET /api/reviews/{id} */
  getReview(id: number | string, signal?: AbortSignal): Promise<ReviewDetail> {
    return request(`/api/reviews/${encodeURIComponent(String(id))}`, { signal });
  },

  /** POST /api/findings/{id}/feedback — creates or replaces the finding's feedback. */
  submitFeedback(findingId: number, body: FeedbackRequest): Promise<FeedbackRead> {
    return request(`/api/findings/${findingId}/feedback`, {
      method: "POST",
      body: JSON.stringify(body),
    });
  },

  /** GET /api/stats */
  getStats(signal?: AbortSignal): Promise<StatsResponse> {
    return request("/api/stats", { signal });
  },
};
