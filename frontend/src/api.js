const SESSION_KEY = 'quarry-workspace';
const API_BASE = (import.meta.env.VITE_API_BASE || '').replace(/\/$/, '');
let opening;

export async function api(path, { id, method = 'GET', body, signal } = {}) {
  const headers = { Accept: 'application/json' };
  if (id) headers['X-Workspace-Session'] = id;
  if (body !== undefined && !(body instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(body);
  }
  const response = await fetch(`${API_BASE}/api${path}`, { method, body, headers, signal, cache: 'no-store' });
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    const error = new Error(typeof data?.detail === 'string' ? data.detail : 'The workspace server did not respond. Make sure FastAPI is running.');
    error.status = response.status;
    throw error;
  }
  return data;
}

async function resumeOrCreate() {
  const saved = sessionStorage.getItem(SESSION_KEY);
  if (saved) {
    try {
      return await api('/session', { id: saved });
    } catch (error) {
      if (error.status !== 404) throw error;
      sessionStorage.removeItem(SESSION_KEY);
    }
  }
  const session = await api('/session', { method: 'POST' });
  sessionStorage.setItem(SESSION_KEY, session.id);
  return session;
}

export function openSession() {
  opening ??= resumeOrCreate().finally(() => { opening = null; });
  return opening;
}
