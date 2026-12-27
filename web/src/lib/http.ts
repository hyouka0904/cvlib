// The one place that knows where the server is and how it answers. Every other file asks through these functions
// (http.test.ts checks that), so the interface can be hosted apart from the server: see docs/en/guides/setup.md.

/** The address of the API: a path of the page's own host unless the build says otherwise. */
export const API = (import.meta.env.VITE_API_BASE || "/api").replace(/\/+$/, "");

/** The address of a route, for links, pictures and downloads. */
export const apiUrl = (path: string): string => API + path;

/** The same as a WebSocket address. */
export function socketUrl(path: string): string {
  const url = new URL(apiUrl(path), location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.href;
}

export class ApiError extends Error {
  /** ``by``: who changed what a save was refused for (409). */
  constructor(public status: number, message: string, public by = "") {
    super(message);
  }
}

/** An answer of the server; anything but a success is an ApiError with the server's reason. */
export async function ask(path: string, init?: RequestInit): Promise<Response> {
  const res = await fetch(apiUrl(path), init);
  if (res.ok) return res;
  let msg = res.statusText;
  try {
    const body = await res.json();
    msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
  } catch {
    /* not JSON */
  }
  throw new ApiError(res.status, msg, decodeURIComponent(res.headers.get("x-changed-by") ?? ""));
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await ask(path, init);
  if (res.status === 204) return undefined as T; // the server calls the empty answer JSON
  const type = res.headers.get("content-type") ?? "";
  return (type.includes("json") ? res.json() : res.text()) as Promise<T>;
}

/** The options of a request with a JSON body. */
export const json = (method: string, body: unknown, headers: Record<string, string> = {}): RequestInit =>
  ({ method, headers: { "content-type": "application/json", ...headers }, body: JSON.stringify(body) });

export const post = <T>(path: string, body: unknown) => request<T>(path, json("POST", body));
