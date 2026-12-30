/**
 * Lightweight reactive store for Armored Warfare Vehicle Resource Extractor.
 * Exports `store` with `getState()`, `setState(patch)`, `subscribe(listener)`.
 */

export function createDefaultFilters() {
  return {
    q: '',
    dealers: [],
    nationalities: [],
    tiers: [],
    classes: [],
    other: {
      has_skins: false,
      has_geom_modules: false,
    },
    sort: 'tier',
    order: 'desc',
    page: 1,
    pageSize: 40,
  };
}

export function createDefaultWorkbench() {
  return {
    mode: 'intact',
    moduleConfigId: 'default',
    moduleTags: [],
    skinTag: '__default__',
    includeCollisionProxies: true,
    overrideExportDir: null,
  };
}

export function createDefaultPreview() {
  return {
    status: 'idle',
    cacheKey: null,
    previewUrl: null,
    jobId: null,
    message: '',
    stats: null,
    warnings: [],
  };
}

export function createDefaultExtractJob() {
  return {
    jobId: null,
    status: 'idle',
    progress: 0,
    stage: '',
    logs: [],
    nextLogOffset: 0,
    result: null,
    error: null,
    startedAt: null,
  };
}

export function createInitialState() {
  return {
    view: 'list',
    config: null,
    configLoading: false,
    configError: null,
    settingsOpen: false,

    filters: createDefaultFilters(),
    catalog: {
      totalCatalog: 0,
      totalFiltered: 0,
      page: 1,
      pageSize: 40,
      totalPages: 1,
      items: [],
      facets: null,
      loading: false,
      error: null,
    },

    selectedVehicleTag: null,
    vehicleDetail: null,
    vehicleLoading: false,
    vehicleError: null,

    workbench: createDefaultWorkbench(),
    preview: createDefaultPreview(),
    extractJob: createDefaultExtractJob(),
  };
}

/**
 * Create a minimal observable state store.
 * @param {ReturnType<typeof createInitialState>} [initialState]
 */
export function createStore(initialState = createInitialState()) {
  let state = initialState;
  /** @type {Set<(nextState: any, prevState: any, changedKeys: string[]) => void>} */
  const listeners = new Set();

  function getState() {
    return state;
  }

  /**
   * Merge a partial patch (or updater function returning a partial patch) into state.
   * @param {Record<string, any> | ((prevState: any) => Record<string, any>)} patch
   */
  function setState(patch) {
    const resolved = typeof patch === 'function' ? patch(state) : patch;
    if (!resolved || typeof resolved !== 'object') {
      return state;
    }

    const prevState = state;
    const changedKeys = [];
    let hasChange = false;

    for (const key of Object.keys(resolved)) {
      if (!Object.is(prevState[key], resolved[key])) {
        changedKeys.push(key);
        hasChange = true;
      }
    }

    if (!hasChange) {
      return state;
    }

    state = { ...prevState, ...resolved };

    for (const listener of Array.from(listeners)) {
      try {
        listener(state, prevState, changedKeys);
      } catch (err) {
        console.error('[store] listener error:', err);
      }
    }

    return state;
  }

  /**
   * Subscribe to state changes.
   * @param {(nextState: any, prevState: any, changedKeys: string[]) => void} listener
   * @returns {() => void} unsubscribe function
   */
  function subscribe(listener) {
    if (typeof listener !== 'function') {
      throw new TypeError('store.subscribe(listener) requires a function');
    }
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  }

  return {
    getState,
    setState,
    subscribe,
  };
}

export const store = createStore();
