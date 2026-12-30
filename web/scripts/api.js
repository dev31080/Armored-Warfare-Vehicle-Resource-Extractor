/**
 * REST API client for Armored Warfare Vehicle Resource Extractor.
 * Aligns strictly with `工具测试/specs/api_contract.md`.
 */

export class ApiError extends Error {
  /**
   * @param {string} message
   * @param {{ status?: number, code?: string, details?: unknown }} [meta]
   */
  constructor(message, meta = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = meta.status ?? 0;
    this.code = meta.code ?? 'API_ERROR';
    this.details = meta.details ?? null;
  }
}

/**
 * Perform a JSON HTTP request against the local backend.
 * @param {string} url
 * @param {RequestInit} [init]
 * @returns {Promise<any>}
 */
async function requestJson(url, init = {}) {
  const headers = new Headers(init.headers || {});
  if (init.body !== undefined && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json; charset=utf-8');
  }
  if (!headers.has('Accept')) {
    headers.set('Accept', 'application/json');
  }

  let response;
  try {
    response = await fetch(url, { ...init, headers });
  } catch (err) {
    if (err && err.name === 'AbortError') {
      throw err;
    }
    throw new ApiError('无法连接到本地后端服务，请确认提取器服务正在运行。', {
      status: 0,
      code: 'NETWORK_ERROR',
      details: err ? String(err.message || err) : null,
    });
  }

  const rawText = await response.text();
  let payload = null;
  if (rawText) {
    try {
      payload = JSON.parse(rawText);
    } catch {
      payload = null;
    }
  }

  if (!response.ok) {
    const errObj = payload && typeof payload === 'object' ? payload.error : null;
    const message =
      (errObj && typeof errObj.message === 'string' && errObj.message) ||
      `请求失败 (HTTP ${response.status})`;
    const code = (errObj && typeof errObj.code === 'string' && errObj.code) || `HTTP_${response.status}`;
    const details = (errObj && errObj.details) || (rawText && !payload ? rawText : null);
    throw new ApiError(message, { status: response.status, code, details });
  }

  return payload;
}

/**
 * Build a URL query string from a plain params object.
 * Arrays are joined with commas; empty/nullish values are omitted.
 * @param {Record<string, unknown>} params
 * @returns {string}
 */
function buildQueryString(params = {}) {
  const sp = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === undefined || value === null || value === '') continue;
    if (Array.isArray(value)) {
      const cleaned = value.map((v) => String(v).trim()).filter(Boolean);
      if (cleaned.length > 0) {
        sp.set(key, cleaned.join(','));
      }
      continue;
    }
    sp.set(key, String(value));
  }
  const qs = sp.toString();
  return qs ? `?${qs}` : '';
}

/**
 * GET /api/config
 * @param {{ signal?: AbortSignal }} [options]
 */
export function fetchConfig(options = {}) {
  return requestJson('/api/config', {
    method: 'GET',
    signal: options.signal,
  });
}

/**
 * POST /api/config
 * @param {Record<string, unknown>} patch
 * @param {{ signal?: AbortSignal }} [options]
 */
export function saveConfig(patch, options = {}) {
  return requestJson('/api/config', {
    method: 'POST',
    body: JSON.stringify(patch || {}),
    signal: options.signal,
  });
}

export function pickPath(field, current) {
  return requestJson('/api/pick_path', {
    method: 'POST',
    body: JSON.stringify({ field, current, language: document.documentElement.lang }),
  });
}

/**
 * GET /api/vehicles
 * @param {Record<string, unknown>} [params]
 * @param {{ signal?: AbortSignal }} [options]
 */
export function fetchVehicles(params = {}, options = {}) {
  const qs = buildQueryString(params);
  return requestJson(`/api/vehicles${qs}`, {
    method: 'GET',
    signal: options.signal,
  });
}

/**
 * GET /api/vehicles/{tag}
 * @param {string} tag
 * @param {{ signal?: AbortSignal }} [options]
 */
export function fetchVehicleDetail(tag, options = {}) {
  if (!tag) {
    return Promise.reject(new ApiError('缺少载具标识 vehicle_tag', { status: 400, code: 'INVALID_TAG' }));
  }
  return requestJson(`/api/vehicles/${encodeURIComponent(tag)}`, {
    method: 'GET',
    signal: options.signal,
  });
}

/**
 * POST /api/preview
 * @param {{
 *   vehicle_tag: string,
 *   mode?: 'intact' | 'armor' | 'wreck',
 *   skin_tag?: string,
 *   module_tags?: string[],
 *   force_rebuild?: boolean,
 *   include_collision_proxies?: boolean,
 * }} payload
 * @param {{ signal?: AbortSignal }} [options]
 */
export function requestPreview(payload, options = {}) {
  const body = {
    vehicle_tag: payload.vehicle_tag,
    mode: payload.mode || 'intact',
    skin_tag: payload.skin_tag || '__default__',
    module_tags: Array.isArray(payload.module_tags) ? payload.module_tags : [],
    force_rebuild: Boolean(payload.force_rebuild),
    ...(payload.mode === 'armor' ? { include_collision_proxies: payload.include_collision_proxies !== false } : {}),
  };
  return requestJson('/api/preview', {
    method: 'POST',
    body: JSON.stringify(body),
    signal: options.signal,
  });
}

/**
 * GET /api/jobs/{id}
 * Supports either `fetchJob(jobId, logOffset, options)` or `fetchJob(jobId, { logOffset, signal })`.
 * @param {string} jobId
 * @param {number | { logOffset?: number, signal?: AbortSignal }} [logOffsetOrOptions]
 * @param {{ signal?: AbortSignal }} [options]
 */
export function fetchJob(jobId, logOffsetOrOptions = 0, options = {}) {
  if (!jobId) {
    return Promise.reject(new ApiError('缺少任务标识 job_id', { status: 400, code: 'INVALID_JOB_ID' }));
  }
  let logOffset = 0;
  let signal = options.signal;
  if (typeof logOffsetOrOptions === 'object' && logOffsetOrOptions !== null) {
    logOffset = Number(logOffsetOrOptions.logOffset ?? 0) || 0;
    signal = logOffsetOrOptions.signal ?? signal;
  } else {
    logOffset = Number(logOffsetOrOptions ?? 0) || 0;
  }
  const qs = buildQueryString({ log_offset: logOffset });
  return requestJson(`/api/jobs/${encodeURIComponent(jobId)}${qs}`, {
    method: 'GET',
    signal,
  });
}

/**
 * POST /api/extract
 * @param {{
 *   vehicle_tag: string,
 *   mode?: 'intact' | 'armor' | 'wreck',
 *   skin_tag?: string,
 *   module_tags?: string[],
 *   export_dir?: string | null,
 *   include_collision_proxies?: boolean,
 *   pack_textures_in_blend?: boolean,
 * }} payload
 * @param {{ signal?: AbortSignal }} [options]
 */
export function requestExtract(payload, options = {}) {
  const body = {
    vehicle_tag: payload.vehicle_tag,
    mode: payload.mode || 'intact',
    skin_tag: payload.skin_tag || '__default__',
    module_tags: Array.isArray(payload.module_tags) ? payload.module_tags : [],
    export_dir: payload.export_dir ? String(payload.export_dir) : null,
    include_collision_proxies: payload.include_collision_proxies ?? true,
    pack_textures_in_blend: Boolean(payload.pack_textures_in_blend),
  };
  return requestJson('/api/extract', {
    method: 'POST',
    body: JSON.stringify(body),
    signal: options.signal,
  });
}

/**
 * POST /api/open_folder
 * @param {string} [path]
 * @param {{ signal?: AbortSignal }} [options]
 */
export function openFolder(path = '', options = {}) {
  return requestJson('/api/open_folder', {
    method: 'POST',
    body: JSON.stringify({ path: path || '' }),
    signal: options.signal,
  });
}
