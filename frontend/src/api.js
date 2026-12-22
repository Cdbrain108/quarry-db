const SESSION_KEY = 'quarry-workspace';
const OWNER_KEY = 'quarry-owner';
const AUTH_OWNER_KEY = 'quarry-auth-owner';
const CACHE_PREFIX = 'quarry-ws-cache:';
const API_BASE = (import.meta.env.VITE_API_BASE || '').replace(/\/$/, '');
const opening = new Map();
let signedInUser = null;

export function setAuthOwner(user) {
  signedInUser = user;
  const uid = user?.uid;
  try {
    if (uid) {
      window.localStorage.setItem(AUTH_OWNER_KEY, `firebase:${uid}`);
    } else {
      window.localStorage.removeItem(AUTH_OWNER_KEY);
    }
  } catch { /* ignore */ }
}

export function getActiveOwner() {
  try {
    const authed = window.localStorage.getItem(AUTH_OWNER_KEY);
    if (authed) return authed;
    let existing = window.localStorage.getItem(OWNER_KEY);
    if (!existing) {
      existing = (crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(16).slice(2)}`);
      window.localStorage.setItem(OWNER_KEY, existing);
    }
    return existing;
  } catch {
    return null;
  }
}

export function hasSavedAccount() {
  try { return Boolean(localStorage.getItem(AUTH_OWNER_KEY)); }
  catch { return false; }
}

function sessionStorageKey(owner) {
  return `${SESSION_KEY}:${owner || 'local'}`;
}

export function rememberSession(id, owner) {
  const key = sessionStorageKey(owner);
  try {
    sessionStorage.setItem(key, id);
    localStorage.setItem(key, id);
  } catch { /* Storage is optional. */ }
}

export async function uploadFormWithProgress(path, formData, { id, onProgress, owner = getActiveOwner() } = {}) {
  const token = signedInUser && owner === `firebase:${signedInUser.uid}`
    ? await signedInUser.getIdToken()
    : null;
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE}/api${path}`);
    xhr.setRequestHeader('Accept', 'application/json');
    xhr.setRequestHeader('X-Workspace-View', 'compact');
    if (token) xhr.setRequestHeader('Authorization', `Bearer ${token}`);
    if (owner) xhr.setRequestHeader('X-Workspace-Owner', owner);
    if (id) xhr.setRequestHeader('X-Workspace-Session', id);
    xhr.upload.onprogress = event => {
      if (event.lengthComputable && onProgress) {
        onProgress({
          loaded: event.loaded,
          total: event.total,
          pct: Math.min(100, Math.round((event.loaded / event.total) * 100)),
        });
      }
    };
    xhr.onerror = () => reject(new Error('Could not connect to the workspace server.'));
    xhr.onload = () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch { data = null; }
      if (xhr.status >= 200 && xhr.status < 300 && data) resolve(data);
      else {
        const err = new Error(typeof data?.detail === 'string' ? data.detail : 'Import failed to start.');
        err.status = xhr.status;
        reject(err);
      }
    };
    xhr.send(formData);
  });
}

export function cacheWorkspaceState(data, owner) {
  try {
    window.localStorage.setItem(`${CACHE_PREFIX}${owner || 'local'}`, JSON.stringify(data));
  } catch { /* ignore */ }
}

export function readCachedWorkspaceState() {
  try {
    const owner = getActiveOwner() || 'local';
    const raw = window.localStorage.getItem(`${CACHE_PREFIX}${owner}`);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export async function api(path, { id, method = 'GET', body, signal, timeoutMs, owner = getActiveOwner() } = {}) {
  const headers = { Accept: 'application/json', 'X-Workspace-View': 'compact' };
  if (signedInUser && owner === `firebase:${signedInUser.uid}`) {
    headers.Authorization = `Bearer ${await signedInUser.getIdToken()}`;
  }
  if (owner) headers['X-Workspace-Owner'] = owner;
  if (id) headers['X-Workspace-Session'] = id;
  if (body !== undefined && !(body instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(body);
  }
  const deadline = timeoutMs && AbortSignal.timeout?.(timeoutMs);
  const requestSignal = signal && deadline ? (AbortSignal.any?.([signal, deadline]) ?? signal) : signal || deadline;
  let response;
  let data;
  try {
    response = await fetch(`${API_BASE}/api${path}`, { method, body, headers, signal: requestSignal, cache: 'no-store' });
    data = await response.json().catch(error => {
      if (requestSignal?.aborted) throw error;
      return null;
    });
  } catch (error) {
    if (deadline?.aborted && !signal?.aborted) {
      throw new Error('The workspace server took too long to respond.');
    }
    if (!requestSignal?.aborted && error instanceof TypeError) {
      throw new Error('Could not connect to the workspace server.');
    }
    throw error;
  }
  if (!response.ok || !data) {
    const error = new Error(typeof data?.detail === 'string' ? data.detail : 'The workspace server did not respond. Make sure FastAPI is running.');
    error.status = response.status;
    throw error;
  }
  return data;
}

async function resumeOrCreate(owner) {
  const key = sessionStorageKey(owner);
  let saved = null;
  try {
    saved = sessionStorage.getItem(key) || localStorage.getItem(key);
    if (!saved && !owner?.startsWith('firebase:')) saved = sessionStorage.getItem(SESSION_KEY);
  } catch { /* ignore */ }
  if (saved) {
    try {
      const resumed = await api('/session', { id: saved, owner, timeoutMs: 10000 });
      rememberSession(resumed.id, owner);
      return resumed;
    } catch (error) {
      if (error.status !== 404 && error.status !== 403) throw error;
      try {
        sessionStorage.removeItem(key);
        localStorage.removeItem(key);
      } catch { /* ignore */ }
    }
  }
  const session = await api('/session', { method: 'POST', owner, timeoutMs: 10000 });
  rememberSession(session.id, owner);
  return session;
}

export function openSession(owner = getActiveOwner()) {
  if (!opening.has(owner)) opening.set(owner, resumeOrCreate(owner).finally(() => opening.delete(owner)));
  return opening.get(owner);
}
