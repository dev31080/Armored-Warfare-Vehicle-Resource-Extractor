/**
 * Application entry point for Armored Warfare Vehicle Resource Extractor.
 * Coordinates topbar, settings modal, hash routing, List View (Page 1),
 * Workbench View (Page 2), and Three.js 3D Preview Viewport.
 */

import { initLanguage, uiText } from "./i18n.js?v=20261230-root-index";

import * as api from './api.js?v=20261230-lang';
import { store } from './state.js?v=20261229-nations';
import { initListView, vehicleSummary } from './list_view.js?v=20261230-root-index';
import { initWorkbenchView } from './workbench_view.js?v=20261230-root-index';
import { createPreviewViewport } from './preview_3d.js?v=20261230-root-index';

function $(id) {
  return document.getElementById(id);
}

/**
 * Parse window.location.hash into route descriptor.
 * @param {string} hash
 * @returns {{ view: 'list' | 'workbench', vehicleTag: string | null }}
 */
function parseHashRoute(hash) {
  const raw = (hash || '').replace(/^#/, '').trim();
  if (raw.startsWith('vehicle/')) {
    const encoded = raw.slice('vehicle/'.length).trim();
    if (encoded) {
      try {
        return { view: 'workbench', vehicleTag: decodeURIComponent(encoded) };
      } catch {
        return { view: 'workbench', vehicleTag: encoded };
      }
    }
  }
  return { view: 'list', vehicleTag: null };
}

/**
 * Create a safe fallback viewport if WebGL / Three.js initialization fails.
 * @param {HTMLElement | null} overlayEl
 * @param {HTMLElement | null} statusEl
 * @param {string} reason
 */
function createFallbackViewport(overlayEl, statusEl, reason) {
  const showMsg = (msg) => {
    if (overlayEl) overlayEl.hidden = false;
    if (statusEl) uiText(statusEl, msg);
  };
  showMsg(reason || '3D 预览初始化不可用，仍可正常提取整车资源。');
  return {
    loadGlb: () => showMsg(reason || '3D 预览不可用'),
    setLoading: (text) => showMsg(text || '正在生成预览...'),
    setError: (text) => showMsg(text || reason || '预览加载失败'),
    setModeStyle: () => {},
    resetCamera: () => {},
    setWireframe: () => {},
    setAutoRotate: () => {},
    setGridVisible: () => {},
    resize: () => {},
    dispose: () => {},
  };
}

function renderTopbarEnv(state, els) {
  const { envStatusDot, envStatusText } = els;
  if (!envStatusDot || !envStatusText) return;

  const { config, configLoading, configError } = state;
  if (configLoading && !config) {
    envStatusDot.dataset.state = 'warn';
    uiText(envStatusText, '正在探测环境配置...');
    return;
  }

  if (configError && !config) {
    envStatusDot.dataset.state = 'err';
    uiText(envStatusText, '后端配置连接异常 · 点击检查');
    return;
  }

  if (!config) {
    envStatusDot.dataset.state = 'warn';
    uiText(envStatusText, '环境未检测 · 点击设置');
    return;
  }

  const checks = config.checks || {};
  if (checks.paths_configured === false) {
    envStatusDot.dataset.state = 'warn';
    uiText(envStatusText, '路径未配置 · 点击设置');
    return;
  }
  const pakOk = Boolean(checks.game_pak_root_exists);
  const blenderOk = Boolean(checks.blender_exe_exists);
  const cgfOk = Boolean(checks.cgf_converter_exe_exists);
  const exportOk = Boolean(checks.export_dir_writable);

  if (pakOk && blenderOk && cgfOk && exportOk) {
    if (checks.pak_index_exists === false) {
      envStatusDot.dataset.state = checks.pak_index_failed ? 'err' : 'warn';
      uiText(envStatusText, checks.pak_index_failed ? '索引失败 · 检查路径' : '正在建立资源索引…');
      return;
    }
    envStatusDot.dataset.state = 'ok';
    uiText(envStatusText, '环境就绪');
    return;
  }

  if (!pakOk) {
    envStatusDot.dataset.state = 'err';
    uiText(envStatusText, '未找到游戏根目录 · 点击配置');
    return;
  }

  const missing = [];
  if (!blenderOk) missing.push('Blender');
  if (!cgfOk) {
    envStatusDot.dataset.state = 'err';
    uiText(envStatusText, '提取器缺少 tools/cgf-converter.exe');
    return;
  }
  if (!exportOk) missing.push('导出目录');
  envStatusDot.dataset.state = 'warn';
  uiText(envStatusText, `待补全: ${missing.join(' / ')} · 点击设置`);
}

function renderTopbarCrumb(state, els) {
  const { btnTopbarBack, topbarCrumbVehicle } = els;
  const inWorkbench = state.view === 'workbench';
  if (btnTopbarBack) btnTopbarBack.hidden = !inWorkbench;
  if (!topbarCrumbVehicle) return;

  topbarCrumbVehicle.hidden = !inWorkbench;
  if (!inWorkbench) {
    topbarCrumbVehicle.textContent = '';
    return;
  }

  const detail = state.vehicleDetail;
  if (detail && detail.vehicle_tag === state.selectedVehicleTag) {
    uiText(topbarCrumbVehicle, `${detail.name || detail.vehicle_tag} · ${vehicleSummary(detail)}`.trim());
  } else {
    uiText(topbarCrumbVehicle, state.selectedVehicleTag || '');
  }
}

function formatEnvProbesSummary(config, overrideMsg = null, isError = false) {
  if (overrideMsg) {
    return { text: overrideMsg, isError };
  }
  if (!config) {
    return { text: '环境状态待检测', isError: false };
  }
  const c = config.checks || {};
  if (c.cgf_converter_exe_exists === false) {
    return { text: '请将 cgf-converter.exe 放回提取器的 tools 文件夹。', isError: true };
  }
  if (c.paths_configured === false) {
    return { text: '请填写前三项路径，缓存和临时工作目录可按需修改。', isError: false };
  }
  const mark = (ok) => (ok ? '✓' : '✗');
  if (c.pak_index_failed) {
    return { text: '索引建立失败，请检查游戏包和提取器根目录的写入权限，保存后重试。', isError: true };
  }
  const text = [
    `游戏根目录 ${mark(c.game_pak_root_exists)}`,
    `Blender ${mark(c.blender_exe_exists)}`,
    `导出目录 ${mark(c.export_dir_writable)}`,
  ].join(' · ');
  const hasErr = !c.game_pak_root_exists || !c.export_dir_writable;
  return { text, isError: hasErr };
}

function initSettingsModal(els) {
  const {
    settingsDialog,
    settingsProbes,
    cfgPakRoot,
    cfgExportDir,
    cfgBlenderPath,
    cfgCacheDir,
    cfgWorkDir,
    btnSettingsClose,
    btnSettingsCancel,
    btnSettingsSave,
  } = els;

  let lastTriggerEl = null;
  let saving = false;
  let browsing = false;
  let session = 0;
  const browseButtons = settingsDialog?.querySelectorAll('[data-browse]') || [];

  function applyProbeBadge(text, isError) {
    if (!settingsProbes) return;
    uiText(settingsProbes, text);
    settingsProbes.style.color = isError ? 'var(--status-err-fg)' : '';
    settingsProbes.style.borderColor = isError ? 'var(--status-err-border)' : '';
    settingsProbes.style.backgroundColor = isError ? 'var(--status-err-bg)' : '';
  }

  function populateFromConfig(config) {
    if (!config) return;
    if (cfgPakRoot) cfgPakRoot.value = config.game_pak_root || '';
    if (cfgExportDir) cfgExportDir.value = config.export_dir || '';
    if (cfgBlenderPath) cfgBlenderPath.value = config.blender_exe || '';
    if (cfgCacheDir) cfgCacheDir.value = config.preview_cache_dir || '';
    if (cfgWorkDir) cfgWorkDir.value = config.temp_work_dir || '';
    const summary = formatEnvProbesSummary(config);
    applyProbeBadge(summary.text, summary.isError);
  }

  async function open(options = {}) {
    if (!settingsDialog) return;
    lastTriggerEl = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    settingsDialog.hidden = false;
    store.setState({ settingsOpen: true });

    let { config } = store.getState();
    if (!config) {
      applyProbeBadge('正在加载配置...', false);
      try {
        config = await api.fetchConfig();
        store.setState({ config, configError: null });
      } catch (err) {
        applyProbeBadge(err?.message || '读取配置失败', true);
      }
    }
    if (config) {
      populateFromConfig(config);
    }

    const focusMap = {
      pak_root: cfgPakRoot,
      export_dir: cfgExportDir,
      blender_exe: cfgBlenderPath,
      preview_cache_dir: cfgCacheDir,
      temp_work_dir: cfgWorkDir,
    };
    const targetInput = focusMap[options.focus] || cfgPakRoot;
    if (targetInput) {
      requestAnimationFrame(() => targetInput.focus());
    }
  }

  function close() {
    if (!settingsDialog || settingsDialog.hidden) return;
    session += 1;
    settingsDialog.hidden = true;
    store.setState({ settingsOpen: false });
    if (lastTriggerEl && typeof lastTriggerEl.focus === 'function') {
      lastTriggerEl.focus();
    }
    lastTriggerEl = null;
  }

  async function browse(button) {
    if (browsing || saving) return;
    const input = $(button.getAttribute('aria-controls'));
    if (!input) return;
    const opened = session;
    const original = input.value;
    browsing = true;
    for (const btn of browseButtons) btn.disabled = true;
    btnSettingsSave.disabled = true;
    uiText(button, '选择中');
    try {
      const { path } = await api.pickPath(button.dataset.browse, original.trim());
      if (opened !== session || !path || input.value !== original) return;
      input.value = path;
      input.focus();
      input.setSelectionRange(path.length, path.length);
      applyProbeBadge('已选择路径，点击“保存配置”后生效。', false);
    } catch (err) {
      if (opened === session) applyProbeBadge(err.message || '请选择路径或手动输入。', true);
    } finally {
      browsing = false;
      uiText(button, '浏览');
      for (const btn of browseButtons) btn.disabled = false;
      btnSettingsSave.disabled = false;
    }
  }

  for (const button of browseButtons) {
    button.addEventListener('click', () => browse(button));
  }

  async function handleSave() {
    if (saving || browsing) return;
    const missing = [cfgPakRoot, cfgExportDir, cfgBlenderPath, cfgCacheDir, cfgWorkDir]
      .find(input => !input.value.trim());
    if (missing) {
      applyProbeBadge('请填写完整的五项路径后再保存。', true);
      missing.focus();
      return;
    }
    saving = true;
    if (btnSettingsSave) {
      btnSettingsSave.disabled = true;
      uiText(btnSettingsSave, '保存中...');
    }
    applyProbeBadge('正在校验并保存配置...', false);

    const patch = {
      game_pak_root: cfgPakRoot?.value.trim() || '',
      export_dir: cfgExportDir?.value.trim() || '',
      blender_exe: cfgBlenderPath?.value.trim() || '',
      preview_cache_dir: cfgCacheDir?.value.trim() || '',
      temp_work_dir: cfgWorkDir?.value.trim() || '',
    };

    try {
      const updated = await api.saveConfig(patch);
      store.setState({ config: updated, configError: null });
      populateFromConfig(updated);
      close();
    } catch (err) {
      applyProbeBadge(err?.message || '保存配置失败，请检查路径有效性。', true);
    } finally {
      saving = false;
      if (btnSettingsSave) {
        btnSettingsSave.disabled = false;
        uiText(btnSettingsSave, '保存配置');
      }
    }
  }

  btnSettingsClose?.addEventListener('click', close);
  btnSettingsCancel?.addEventListener('click', close);
  btnSettingsSave?.addEventListener('click', handleSave);

  settingsDialog?.addEventListener('click', (event) => {
    if (event.target === settingsDialog) {
      close();
    }
  });

  window.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && settingsDialog && !settingsDialog.hidden) {
      event.preventDefault();
      close();
    }
  });

  return { open, close, populateFromConfig };
}

async function loadInitialConfig() {
  store.setState({ configLoading: true, configError: null });
  try {
    const config = await api.fetchConfig();
    store.setState({ config, configLoading: false, configError: null });
    return config;
  } catch (err) {
    store.setState({
      configLoading: false,
      configError: err?.message || '读取配置失败',
    });
    return null;
  }
}

// A background rebuild can finish (or start after deletion) without navigation.
async function trackIndex() {
  const current = store.getState().config;
  try {
    if (!document.hidden && current?.checks?.paths_configured) {
      const next = await api.fetchConfig();
      if (store.getState().config === current &&
          ['pak_index_exists', 'pak_index_failed', 'paths_configured'].some(
            key => current.checks[key] !== next.checks[key])) {
        store.setState({ config: next });
      }
    }
  } catch {
    // A transient connection failure is not an indexing failure.
  } finally {
    window.setTimeout(trackIndex, store.getState().config?.checks?.pak_index_exists === false ? 2000 : 10000);
  }
}

function bootstrap() {
  initLanguage();
  const els = {
    btnTopbarBack: $('btn-topbar-back'),
    topbarCrumbVehicle: $('topbar-crumb-vehicle'),
    envStatusPill: $('env-status-pill'),
    envStatusDot: $('env-status-dot'),
    envStatusText: $('env-status-text'),
    btnOpenSettings: $('btn-open-settings'),

    pageList: $('page-list'),
    pageWorkbench: $('page-workbench'),

    threeCanvas: $('three-canvas'),
    wbCenterViewport: $('wb-center-viewport'),
    wbViewportOverlay: $('wb-viewport-overlay'),
    wbViewportStatus: $('wb-viewport-status'),
    btnVpRetry: $('btn-vp-retry'),

    settingsDialog: $('settings-dialog'),
    settingsProbes: $('settings-env-probes'),
    cfgPakRoot: $('cfg-pak-root'),
    cfgExportDir: $('cfg-export-dir'),
    cfgBlenderPath: $('cfg-blender-path'),
    cfgCacheDir: $('cfg-cache-dir'),
    cfgWorkDir: $('cfg-work-dir'),
    btnSettingsClose: $('btn-settings-close'),
    btnSettingsCancel: $('btn-settings-cancel'),
    btnSettingsSave: $('btn-settings-save'),
  };

  const settingsModal = initSettingsModal(els);

  let previewViewport;
  try {
    previewViewport = createPreviewViewport(els.threeCanvas, {
      containerEl: els.wbCenterViewport,
      overlayEl: els.wbViewportOverlay,
      statusEl: els.wbViewportStatus,
      retryBtn: els.btnVpRetry,
      overlay: els.wbViewportOverlay,
      status: els.wbViewportStatus,
    });
  } catch (err) {
    console.error('[app] createPreviewViewport failed:', err);
    previewViewport = createFallbackViewport(
      els.wbViewportOverlay,
      els.wbViewportStatus,
      `3D 视口初始化失败: ${err?.message || 'WebGL 不可用'}`
    );
  }

  let listInitialized = false;
  let listView = null;
  let workbenchView = null;

  function showListView({ updateHash = true } = {}) {
    if (els.pageWorkbench) els.pageWorkbench.hidden = true;
    if (els.pageList) els.pageList.hidden = false;
    store.setState({ view: 'list' });

    if (updateHash && window.location.hash !== '#list') {
      window.location.hash = '#list';
    }

    if (!listInitialized) {
      listInitialized = true;
      listView?.refresh?.();
    } else {
      listView?.render?.();
    }
  }

  function showWorkbenchView(vehicleTag, { updateHash = true } = {}) {
    if (!vehicleTag) {
      showListView({ updateHash });
      return;
    }

    const prevState = store.getState();
    const alreadyShowingSame =
      prevState.view === 'workbench' &&
      prevState.selectedVehicleTag === vehicleTag &&
      els.pageWorkbench &&
      !els.pageWorkbench.hidden;

    if (els.pageList) els.pageList.hidden = true;
    if (els.pageWorkbench) els.pageWorkbench.hidden = false;

    store.setState({
      view: 'workbench',
      selectedVehicleTag: vehicleTag,
    });

    const targetHash = `#vehicle/${encodeURIComponent(vehicleTag)}`;
    if (updateHash && window.location.hash !== targetHash) {
      window.location.hash = targetHash;
    }

    requestAnimationFrame(() => {
      previewViewport?.resize?.();
    });

    if (!alreadyShowingSame) {
      workbenchView?.openVehicle?.(vehicleTag);
    } else {
      workbenchView?.render?.();
    }
  }

  listView = initListView({
    api,
    store,
    onSelectVehicle: (vehicleTag) => showWorkbenchView(vehicleTag, { updateHash: true }),
  });

  workbenchView = initWorkbenchView({
    vehicleSummary,
    api,
    store,
    previewViewport,
    onBack: () => showListView({ updateHash: true }),
    onOpenSettings: (options) => settingsModal.open(options),
  });

  // Topbar bindings
  els.btnTopbarBack?.addEventListener('click', () => showListView({ updateHash: true }));
  els.envStatusPill?.addEventListener('click', () => settingsModal.open());
  els.btnOpenSettings?.addEventListener('click', () => settingsModal.open());

  // Reactive topbar sync
  store.subscribe((state, _prevState, changedKeys) => {
    if (
      changedKeys.includes('config') ||
      changedKeys.includes('configLoading') ||
      changedKeys.includes('configError')
    ) {
      renderTopbarEnv(state, els);
    }
    if (
      changedKeys.includes('view') ||
      changedKeys.includes('selectedVehicleTag') ||
      changedKeys.includes('vehicleDetail')
    ) {
      renderTopbarCrumb(state, els);
    }
  });

  // Sync browser hash navigation
  window.addEventListener('hashchange', () => {
    const route = parseHashRoute(window.location.hash);
    if (route.view === 'workbench' && route.vehicleTag) {
      showWorkbenchView(route.vehicleTag, { updateHash: false });
    } else {
      showListView({ updateHash: false });
    }
  });

  // Initial render + config probe + initial route
  renderTopbarEnv(store.getState(), els);
  loadInitialConfig();
  window.setTimeout(trackIndex, 2000);

  const initialRoute = parseHashRoute(window.location.hash);
  if (initialRoute.view === 'workbench' && initialRoute.vehicleTag) {
    // Also prime catalog in background so returning to list feels instant
    listInitialized = true;
    listView?.refresh?.();
    showWorkbenchView(initialRoute.vehicleTag, { updateHash: false });
  } else {
    if (!window.location.hash) {
      history.replaceState(null, '', '#list');
    }
    showListView({ updateHash: false });
  }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrap, { once: true });
} else {
  bootstrap();
}
