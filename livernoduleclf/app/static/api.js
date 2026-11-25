// Calls to the backend. Every request carries the session token from the page address.

const token = new URLSearchParams(location.search).get("token") || "";

export class ApiError extends Error {}

async function request(method, path, {json, body, binary = false} = {}) {
  const headers = {"X-Token": token};
  if (json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(json);
  }
  let response;
  try {
    response = await fetch(`/api${path}`, {method, headers, body});
  } catch {
    throw new ApiError("The app is not responding. Check that it is still running in the terminal.");
  }
  if (!response.ok) {
    const detail = await response.json().then((answer) => answer.detail, () => null);
    throw new ApiError(typeof detail === "string" ? detail : `The request failed (${response.status}).`);
  }
  if (response.status === 204) return null;
  return binary ? response.arrayBuffer() : response.json();
}

export const api = {
  get: (path) => request("GET", path),
  post: (path, json = {}) => request("POST", path, {json}),
  put: (path, body) => request("PUT", path, {body}),
  remove: (path) => request("DELETE", path),
  bytes: (path) => request("GET", path, {binary: true}),
  // For <img> and links, which cannot send the token header.
  url: (path) => `/api${path}?token=${encodeURIComponent(token)}`,
};

export async function gzip(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// Poll a background job until it ends. Resolves with its last snapshot; a failed job rejects.
export async function follow(job, onUpdate = () => {}, interval = 500) {
  onUpdate(job);
  while (job.state === "queued" || job.state === "running") {
    await new Promise((resolve) => setTimeout(resolve, interval));
    job = await api.get(`/jobs/${job.id}`);
    onUpdate(job);
  }
  if (job.state === "error") throw new ApiError(job.error);
  return job;
}
