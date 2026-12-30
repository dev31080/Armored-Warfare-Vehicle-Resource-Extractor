/**
 * 页面 2：单车提取工作台控制器
 * Owner: @hydrogen-15 (exclusive)
 *
 * 契约对齐：
 * - 工具测试/specs/ui_design_spec.md
 * - 工具测试/specs/api_contract.md
 */

import { uiText } from "./i18n.js?v=20261230-root-index";

const MODE_NOTES = {
  intact: "提取完整外观、烘焙材质贴图，并生成骨架和基础动作。",
  armor: "从游戏碰撞数据中提取三角网格、盒体和圆柱体，并应用白色装甲材质。",
  wreck: "提取战损后的车体和部件，并应用损毁与烧蚀贴图。",
};

const STAGE_LABELS = {
  queued: "排队中", initializing: "初始化", init: "初始化",
  pak_index: "加载资源索引", resolve: "解析装配", pak_extract: "解包资源",
  texture_pipeline: "处理贴图", geometry_converter: "转换模型",
  armor_physics: "解析装甲", wreck_pipeline: "构建残骸",
  blender_build: "组装场景", export_glb: "生成预览模型",
  manifest: "写入导出清单", done: "已完成", error: "失败",
};

const MODE_LABELS = {
  intact: "完好",
  armor: "装甲",
  wreck: "残骸",
};

const POLL_PREVIEW_MS = 600;
const POLL_EXTRACT_MS = 500;

function formatElapsed(totalSeconds) {
  const sec = Math.max(0, Math.floor(totalSeconds));
  const m = String(Math.floor(sec / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function createEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined && text !== null) uiText(el, String(text));
  return el;
}

function normalizeDisplayText(text, singleLine = false) {
  if (text === undefined || text === null) return "";
  const normalized = String(text)
    .replace(/\\r\\n|\\n|\\r/g, "\n")
    .replace(/\r\n|\r/g, "\n");
  const lines = normalized
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);
  return singleLine ? lines.join(" / ") : lines.join("\n");
}

function normalizeSkins(vehicle) {
  const rawSkins = Array.isArray(vehicle?.skins) ? vehicle.skins : [];
  const rawDefault = rawSkins.find((s) => s && s.skin_tag === "__default__") || {
    skin_tag: "__default__",
    name: "默认涂装",
    index: null,
    is_default_skin: true,
    classification_code: "DEFAULT",
    confirmation_status: "出厂默认",
    skin_effect_type: "default",
    forced_modules: [],
    excluded_modules: [],
    geometry_substitutions: [],
    notes: "",
  };
  const exclusives = rawSkins.filter((s) => s && s.skin_tag !== "__default__");
  const allSkins = [rawDefault, ...exclusives];

  let defaultSkinTag = "__default__";
  const declaredDefault = vehicle?.default_skin_tag;
  if (
    declaredDefault &&
    allSkins.some((s) => s.skin_tag === declaredDefault)
  ) {
    defaultSkinTag = declaredDefault;
  } else {
    const nativeDefault = exclusives.find((s) => Boolean(s.is_default_skin));
    if (nativeDefault) {
      defaultSkinTag = nativeDefault.skin_tag;
    }
  }

  if (defaultSkinTag !== "__default__") {
    const defObj = allSkins.find((s) => s.skin_tag === defaultSkinTag);
    const rest = allSkins.filter(
      (s) => s.skin_tag !== defaultSkinTag && s.skin_tag !== "__default__"
    );
    return {
      skins: [defObj, rawDefault, ...rest],
      defaultSkinTag,
    };
  }

  return {
    skins: allSkins,
    defaultSkinTag: "__default__",
  };
}

function getSkinBadgeSpec(skin, defaultSkinTag = "__default__") {
  if (skin.region_availability?.region_code === "cn_only" &&
      (skin.classification_code === "C" || skin.skin_effect_type === "unconfirmed" || skin.skin_effect_type === "user_confirmed")) {
    return { label: "国服专属", cls: "skin-badge--region" };
  }
  if (skin.skin_tag === "__default__") {
    return defaultSkinTag !== "__default__"
      ? { label: "无涂装", cls: "skin-badge--default" }
      : { label: "默认", cls: "skin-badge--default" };
  }
  if (skin.classification_code === "C" || skin.skin_effect_type === "unconfirmed") {
    return { label: "C类外观待核对", cls: "skin-badge--err" };
  }
  if (skin.skin_effect_type === "geometry_and_material") {
    return { label: "几何替换", cls: "skin-badge--geom" };
  }
  if (skin.skin_effect_type === "material_only") {
    return { label: "纯材质", cls: "skin-badge--mat" };
  }
  if (skin.skin_effect_type === "user_confirmed") {
    return null;
  }
  return { label: skin.classification_code || "涂装", cls: "skin-badge--default" };
}

// The full upgrade graph stays in the catalog. Only show related model options here.
export function getUpgradeEvidenceLines(entry, isSkin = false, isVisible = () => true) {
  const profile = entry.upgrade_source_profile;
  if (!profile) return null;
  const lines = [];
  for (const [key, label] of [
    ["requires_equipped", "装配需要"],
    ["enables_equipped", "装配后可使用"],
    ["exclusive_peers", "互斥配置"],
  ]) {
    const names = (profile[key] || []).filter((peer) => isVisible(peer.tag)).map((peer) => peer.name || peer.tag);
    if (names.length) lines.push(`${label}：${names.join("、")}`);
  }
  if (!lines.length) return null;
  return { headline: isSkin ? "外观配置" : "关联可选模块", lines };
}

export function initWorkbenchView({
  vehicleSummary = (v) => `${v.tier ?? "--"} 级`,
  api,
  store,
  previewViewport,
  onBack,
  onOpenSettings,
}) {
  // DOM 挂点（全部对齐 index.html 与 ui_design_spec.md）
  const els = {
    page: document.getElementById("page-workbench"),
    btnBack: document.getElementById("btn-back-to-list"),
    vehicleName: document.getElementById("wb-vehicle-name"),
    vehicleMeta: document.getElementById("wb-vehicle-meta"),
    vehicleTag: document.getElementById("wb-vehicle-tag"),
    modeSelect: document.getElementById("wb-mode-select"),
    modeNote: document.getElementById("wb-mode-note"),
    chkCollisionProxies: document.getElementById("wb-chk-collision-proxies"),
    collisionField: document.getElementById("wb-chk-collision-proxies")?.closest(".wb-field"),
    moduleConfigField: document.getElementById("wb-module-config-field"),
    moduleConfigSelect: document.getElementById("wb-module-config-select"),
    forcedBanner: document.getElementById("wb-forced-modules-banner"),
    moduleList: document.getElementById("wb-module-list"),
    exportDirDisplay: document.getElementById("wb-export-dir-display"),
    btnChangeDir: document.getElementById("btn-wb-change-dir"),
    progressBox: document.getElementById("wb-progress-box"),
    progressStage: document.getElementById("wb-progress-stage"),
    elapsedTime: document.getElementById("wb-elapsed-time"),
    progressBar: document.getElementById("wb-progress-bar"),
    btnCancelExtract: document.getElementById("btn-cancel-extract"),
    btnOpenExportDir: document.getElementById("btn-open-export-dir"),
    btnToggleLogs: document.getElementById("btn-toggle-logs"),
    logDrawer: document.getElementById("wb-log-drawer"),
    btnExtract: document.getElementById("btn-extract-vehicle"),
    previewBadge: document.getElementById("wb-preview-badge"),
    viewportOverlay: document.getElementById("wb-viewport-overlay"),
    btnVpReset: document.getElementById("btn-vp-reset"),
    btnVpWireframe: document.getElementById("btn-vp-wireframe"),
    btnVpAutorotate: document.getElementById("btn-vp-autorotate"),
    btnVpGrid: document.getElementById("btn-vp-grid"),
    btnVpRetry: document.getElementById("btn-vp-retry"),
    skinCount: document.getElementById("wb-skin-count"),
    skinList: document.getElementById("wb-skin-list"),
    skinDetailBox: document.getElementById("wb-skin-detail-box"),
  };

  if (els.collisionField && !els.collisionField.id) {
    els.collisionField.id = "wb-chk-collision-proxies-field";
  }

  // 工作台局部状态
  const wb = {
    vehicleTag: null,
    vehicle: null,
    skins: [],
    modulesByTag: new Map(),
    mode: "intact",
    skinTag: "__default__",
    defaultSkinTag: "__default__",
    configPreset: "default",
    selectedModuleTags: new Set(),
    presets: [],
    includeCollisionProxies: false,
    loadSeq: 0,
    previewSeq: 0,
    previewIdentity: null,
    extractJobId: null,
    extractPolling: false,
    extractTimerId: null,
    extractStartTs: 0,
    extractLogs: [],
    lastOutputDir: null,
    logsExpanded: false,
    vpWireframe: false,
    vpAutorotate: false,
    vpGrid: true,
  };

  function getConfiguredExportDir() {
    const st = store?.getState?.();
    return (
      st?.config?.export_dir ||
      st?.exportDir ||
      "尚未设置导出目录"
    );
  }

  function updateExportDirDisplay() {
    if (els.exportDirDisplay) {
      const path = getConfiguredExportDir();
      if (path === "尚未设置导出目录") uiText(els.exportDirDisplay, path);
      else els.exportDirDisplay.textContent = path;
    }
  }

  function getActiveSkin() {
    return (
      wb.skins.find((s) => s.skin_tag === wb.skinTag) ||
      wb.skins[0] || {
        skin_tag: "__default__",
        name: "默认涂装",
        is_default_skin: true,
        forced_modules: [],
        excluded_modules: [],
        geometry_substitutions: [],
        notes: "",
      }
    );
  }

  // Display only verified model choices. Keep the complete selection for both requests.
  function isModelModule(tag) {
    const mod = wb.modulesByTag.get(tag);
    return mod?.classification_code === "A" && !mod.disabled && !mod.selection_review_pending;
  }

  function shownOnSkin(tag, skin) {
    if (!isModelModule(tag) || skin.model_hidden_modules?.includes(tag)) return false;
    // A background-only forced upgrade may occupy the same exclusive slot.
    // It gets no visual badge, and its displaced option cannot be toggled.
    const group = wb.modulesByTag.get(tag).weapon_group;
    return !group || !(skin.forced_modules || []).some((t) =>
      t !== tag && !isModelModule(t) && wb.modulesByTag.get(t)?.weapon_group === group
    );
  }

  function hasModelChoice(tag, active) {
    return shownOnSkin(tag, getActiveSkin()) &&
      !wb.modulesByTag.get(tag).model_covered_by?.some((t) => active.has(t));
  }

  function modelLinks(skin) {
    const allowed = skin.model_forced_modules && new Set(skin.model_forced_modules);
    return {
      forced: (skin.forced_modules || []).filter((tag) => shownOnSkin(tag, skin) && (!allowed || allowed.has(tag))),
      excluded: [...new Set([...(skin.excluded_modules || []), ...(skin.model_excluded_modules || [])])]
        .filter((tag) => shownOnSkin(tag, skin)),
    };
  }

  function getEffectiveModuleTags(selected = wb.selectedModuleTags) {
    const skin = getActiveSkin();
    const forced = Array.isArray(skin.forced_modules) ? skin.forced_modules : [];
    const excluded = new Set(
      Array.isArray(skin.excluded_modules) ? skin.excluded_modules : []
    );

    const effective = new Set();
    for (const tag of selected) {
      if (!excluded.has(tag)) {
        effective.add(tag);
      }
    }
    for (const tag of forced) {
      if (!excluded.has(tag)) {
        // 若强制联动模块属于互斥武器组，替换掉同组其他模块
        const mod = wb.modulesByTag.get(tag);
        if (mod?.weapon_group) {
          for (const existingTag of Array.from(effective)) {
            const existingMod = wb.modulesByTag.get(existingTag);
            if (existingMod?.weapon_group === mod.weapon_group) {
              effective.delete(existingTag);
            }
          }
        }
        effective.add(tag);
      }
    }
    return Array.from(effective);
  }

  function buildModulePresets(vehicle) {
    const modules = Array.isArray(vehicle?.modules) ? vehicle.modules : [];
    const presets = [];
    const skin = getActiveSkin();
    const pinned = new Set([...(skin.forced_modules || []), ...(skin.excluded_modules || []),
      ...(skin.model_excluded_modules || []), ...(skin.model_hidden_modules || [])]);

    // 1. 默认出厂配置
    const defaultSet = new Set();
    const seenGroups = new Set();
    for (const mod of modules) {
      if (mod.disabled || mod.classification_code === "C" || mod.selection_review_pending) continue;
      if (mod.is_default || mod.native_installed) {
        if (mod.weapon_group) {
          if (!seenGroups.has(mod.weapon_group)) {
            defaultSet.add(mod.tag);
            seenGroups.add(mod.weapon_group);
          }
        } else {
          defaultSet.add(mod.tag);
        }
      }
    }
    // 若存在互斥武器组但无 is_default 项，兜底选该组第一个可选模块
    for (const mod of modules) {
      if (
        mod.weapon_group &&
        mod.is_selectable &&
        !mod.disabled &&
        mod.classification_code !== "C" &&
        !mod.selection_review_pending &&
        (mod.classification_code !== "A" ||
          modules.some((peer) => peer !== mod && peer.weapon_group === mod.weapon_group &&
            peer.classification_code === "A" && !peer.disabled && peer.is_selectable)) &&
        !seenGroups.has(mod.weapon_group)
      ) {
        defaultSet.add(mod.tag);
        seenGroups.add(mod.weapon_group);
      }
    }

    presets.push({
      id: "default",
      label: "默认出厂配置",
      tags: Array.from(defaultSet),
    });

    // 2. 互斥武器组方案（如 Boxer RIWP 5 套武器）
    const weaponGroups = new Map();
    for (const mod of modules) {
      if (
        mod.weapon_group &&
        mod.is_selectable &&
        !mod.disabled &&
        shownOnSkin(mod.tag, skin) &&
        !mod.selection_review_pending
      ) {
        if (!weaponGroups.has(mod.weapon_group)) {
          weaponGroups.set(mod.weapon_group, []);
        }
        weaponGroups.get(mod.weapon_group).push(mod);
      }
    }
    for (const [groupName, groupMods] of weaponGroups.entries()) {
      if (groupMods.length >= 2) {
        const exclusiveOnly = modules.every((m) =>
          !isModelModule(m.tag) || !m.is_selectable || pinned.has(m.tag) || m.weapon_group === groupName
        );
        if (exclusiveOnly) {
          const preferred = groupMods.find((m) => m.native_installed) ||
            groupMods.find((m) => defaultSet.has(m.tag)) || groupMods[0];
          for (const sibling of groupMods) defaultSet.delete(sibling.tag);
          return [preferred, ...groupMods.filter((m) => m !== preferred)].map((m) => ({
            id: m === preferred ? "default" : `weapon:${m.tag}`,
            label: normalizeDisplayText(m.preset_label || m.name || m.tag, true) + (m === preferred ? "（默认）" : ""),
            moduleTag: m.tag,
            group: groupName,
            tags: [...defaultSet, m.tag],
            exclusiveOnly: true,
          }));
        }
        for (const mod of groupMods) {
          if (pinned.has(mod.tag) || defaultSet.has(mod.tag)) continue;
          const nextTags = new Set(defaultSet);
          for (const sibling of groupMods) {
            nextTags.delete(sibling.tag);
          }
          nextTags.add(mod.tag);
          presets.push({
            id: `weapon:${mod.tag}`,
            moduleTag: mod.tag,
            label: `外观方案 · ${normalizeDisplayText(mod.preset_label || mod.name || mod.tag, true)}`,
            tags: Array.from(nextTags),
            group: groupName,
          });
        }
      }
    }

    // 3. A 类已确认几何替换模块升级组合
    const aSelectable = modules.filter(
      (m) =>
        shownOnSkin(m.tag, skin) &&
        m.is_selectable &&
        !m.disabled &&
        !m.selection_review_pending &&
        !pinned.has(m.tag) &&
        !defaultSet.has(m.tag) &&
        !m.weapon_group
    );
    if (aSelectable.length > 0) {
      const allATags = new Set(defaultSet);
      for (const m of aSelectable) {
        allATags.add(m.tag);
      }
      // A larger kit may already include the smaller item's geometry.
      // Do not offer an "all" preset identical to one of the single upgrades.
      if (aSelectable.every((m) => hasModelChoice(m.tag, allATags))) {
        presets.push({
          id: "all_a_upgrades",
          label: aSelectable.length === 1 ? normalizeDisplayText(aSelectable[0].name, true)
            : `全部外观升级 (${aSelectable.length} 项)`,
          tags: Array.from(allATags),
        });
      }

      if (aSelectable.length > 1 && aSelectable.length <= 6) {
        for (const m of aSelectable) {
          const singleTags = new Set(defaultSet);
          singleTags.add(m.tag);
          presets.push({
            id: `module_a:${m.tag}`,
            label: `A 类几何 · ${normalizeDisplayText(m.name || m.tag, true)}`,
            tags: Array.from(singleTags),
          });
        }
      }
    }

    // T4 starts with AZUR installed. Offer the same APS choices on the stock hull.
    const azur = "Leclerc-Termi_Armor_Applique01";
    const trophy = wb.modulesByTag.get("Leclerc-Termi_Armor_APS02");
    if (defaultSet.has(azur) && trophy?.is_selectable && shownOnSkin(trophy.tag, skin)
        && !pinned.has(trophy.tag) && !presets.some((p) => p.tags.includes(trophy.tag))) {
      // Trophy shares a group with a background upgrade. Match the checkbox action.
      const tags = [...defaultSet].filter((tag) =>
        !trophy.weapon_group || wb.modulesByTag.get(tag)?.weapon_group !== trophy.weapon_group);
      presets.push({ id: `weapon:${trophy.tag}`, label: trophy.name, tags: [...tags, trophy.tag] });
    }
    if (defaultSet.has(azur) && !pinned.has(azur) && wb.modulesByTag.get(azur)?.is_selectable) {
      for (const preset of presets.slice()) {
        if (!preset.tags.includes(azur)) continue;
        presets.push({
          id: `without_azur:${preset.id}`,
          label: "原厂车体（无 AZUR）" + (preset.id === "default" ? "" : ` + ${preset.label}`),
          tags: preset.tags.filter((tag) => tag !== azur),
        });
      }
    }
    return presets;
  }

  function visibleSelection(selected) {
    const active = new Set(getEffectiveModuleTags(selected));
    return [...active].filter((tag) => hasModelChoice(tag, active)).sort();
  }

  function matchPresetId(selectedSet) {
    const visible = visibleSelection(selectedSet);
    for (const p of wb.presets) {
      const candidate = visibleSelection(p.tags);
      if (candidate.length === visible.length && candidate.every((t, i) => visible[i] === t)) {
        return p.id;
      }
    }
    return "custom";
  }

  function renderHeader() {
    const v = wb.vehicle;
    if (!v) {
      if (els.vehicleName) uiText(els.vehicleName, "加载载具中...");
      if (els.vehicleMeta) uiText(els.vehicleMeta, "-- · -- · --");
      if (els.vehicleTag) els.vehicleTag.textContent = wb.vehicleTag || "--";
      return;
    }

    if (els.vehicleName) {
      els.vehicleName.textContent = v.name || v.vehicle_tag;
    }
    if (els.vehicleMeta) {
      uiText(els.vehicleMeta, vehicleSummary(v, true));
    }
    if (els.vehicleTag) {
      els.vehicleTag.textContent = v.vehicle_tag;
    }
  }

  function renderModeControls() {
    const supported = Array.isArray(wb.vehicle?.supported_modes)
      ? wb.vehicle.supported_modes
      : ["intact", "armor", "wreck"];

    if (els.modeSelect) {
      for (const opt of els.modeSelect.options) {
        opt.disabled = !supported.includes(opt.value);
      }
      if (!supported.includes(wb.mode)) {
        wb.mode = supported[0] || "intact";
      }
      els.modeSelect.value = wb.mode;
    }

    if (els.modeNote) {
      uiText(els.modeNote, MODE_NOTES[wb.mode] || MODE_NOTES.intact);
    }

    if (els.collisionField) {
      els.collisionField.hidden = wb.mode !== "armor";
    }
    if (els.chkCollisionProxies) {
      els.chkCollisionProxies.checked = wb.includeCollisionProxies;
    }
  }

  function renderModuleConfigSelect() {
    if (!els.moduleConfigSelect) return;
    if (els.moduleConfigField) els.moduleConfigField.hidden = wb.presets.length <= 1;
    els.moduleConfigSelect.innerHTML = "";
    const skin = getActiveSkin();
    const links = modelLinks(skin);
    const forced = new Set(links.forced);
    const excluded = new Set(links.excluded);
    const lockedPreset = wb.presets.find((p) => p.moduleTag && forced.has(p.moduleTag));
    // Keep the original preset in memory so switching skins restores it.
    const locked = lockedPreset && wb.presets.every(
      (p) => p === lockedPreset || p.tags.some((tag) => excluded.has(tag))
    );
    els.moduleConfigSelect.disabled = Boolean(locked);
    for (const p of wb.presets) {
      const opt = document.createElement("option");
      opt.value = p.id;
      uiText(opt, locked && p === lockedPreset ? p.label + "（涂装联动）" : p.label);
      els.moduleConfigSelect.appendChild(opt);
    }
    if (!wb.presets[0]?.exclusiveOnly) {
      const customOpt = document.createElement("option");
      customOpt.value = "custom";
      uiText(customOpt, "自定义模块组合 (下方清单调整)");
      els.moduleConfigSelect.appendChild(customOpt);
    }

    els.moduleConfigSelect.value = locked ? lockedPreset.id : wb.configPreset;
  }

  function renderForcedModulesBanner() {
    if (!els.forcedBanner) return;
    const skin = getActiveSkin();
    const { forced, excluded } = modelLinks(skin);

    if (forced.length === 0 && excluded.length === 0) {
      els.forcedBanner.hidden = true;
      els.forcedBanner.innerHTML = "";
      return;
    }

    els.forcedBanner.hidden = false;
    els.forcedBanner.innerHTML = "";

    const title = createEl("div", "wb-alert-title", "涂装外观联动");
    els.forcedBanner.appendChild(title);

    if (forced.length > 0) {
      const names = forced.map((tag) => {
        const m = wb.modulesByTag.get(tag);
        return m?.name
          ? `${normalizeDisplayText(m.name, true)} (${tag})`
          : tag;
      });
      els.forcedBanner.appendChild(
        createEl("div", "", `强制启用：${names.join("、")}`)
      );
    }

    if (excluded.length > 0) {
      const names = excluded.map((tag) => {
        const m = wb.modulesByTag.get(tag);
        return m?.name
          ? `${normalizeDisplayText(m.name, true)} (${tag})`
          : tag;
      });
      els.forcedBanner.appendChild(
        createEl("div", "", `互斥禁用：${names.join("、")}`)
      );
    }
  }

  function renderModuleList() {
    if (!els.moduleList) return;
    els.moduleList.innerHTML = "";

    const effectiveSet = new Set(getEffectiveModuleTags());
    const isVisible = (tag) => hasModelChoice(tag, effectiveSet);
    const modules = (wb.vehicle?.modules || []).filter((m) => isVisible(m.tag));
    if (!modules.length) {
      els.moduleList.appendChild(createEl("span", "wb-helper", "当前没有可切换的模块。"));
      return;
    }

    const { forced, excluded } = modelLinks(getActiveSkin());
    const sorted = modules.sort((a, b) => (a.index ?? 999) - (b.index ?? 999));
    for (const mod of sorted) {
      const clsCode = mod.classification_code;
      const isForced = forced.includes(mod.tag);
      const isExcluded = excluded.includes(mod.tag);
      const isChecked = effectiveSet.has(mod.tag);
      const canToggle = mod.is_selectable && !isForced && !isExcluded;
      const groupSize = mod.weapon_group
        ? modules.filter((peer) => peer.weapon_group === mod.weapon_group).length : 0;

      const card = createEl("div", "wb-module-item");
      card.dataset.status = clsCode;
      card.dataset.moduleTag = mod.tag;
      if (isChecked) card.classList.add("is-selected");
      if (isForced) card.classList.add("is-forced");
      if (isExcluded) card.classList.add("is-excluded");

      const head = createEl("div", "wb-module-head");
      const label = createEl(
        "label",
        canToggle ? "wb-module-toggle" : "wb-module-toggle is-readonly"
      );

      const input = document.createElement("input");
      input.type = groupSize > 1 ? "radio" : "checkbox";
      if (groupSize > 1) input.name = `wb-wg-${mod.weapon_group}`;
      input.checked = isChecked;
      input.disabled = !canToggle;
      input.dataset.moduleTag = mod.tag;
      input.addEventListener("change", () => handleModuleToggle(mod, input.checked));
      label.appendChild(input);

      label.appendChild(
        createEl("span", "wb-module-title", normalizeDisplayText(mod.name || mod.tag))
      );
      head.appendChild(label);

      const badges = createEl("div", "wb-module-badges");
      if (isForced) {
        badges.appendChild(
          createEl("span", "wb-cls-badge wb-cls-badge--B", "强制联动")
        );
      } else if (isExcluded) {
        badges.appendChild(
          createEl("span", "wb-cls-badge wb-cls-badge--info", "涂装互斥")
        );
      }
      badges.appendChild(
        createEl("span", `wb-cls-badge wb-cls-badge--${clsCode}`, "A 类")
      );
      head.appendChild(badges);
      card.appendChild(head);

      const meta = createEl("div", "wb-module-meta");
      const kind = ["功能/性能升级", "其他/未释义"].includes(mod.kind_label) ? "" : mod.kind_label;
      const category = (mod.subcategory || "").replace(/^可切换外观附件$/, "外观附件");
      const description = [kind, category].filter(Boolean).join(" · ");
      if (description) meta.appendChild(createEl("span", "", description));
      if (canToggle && groupSize > 1) {
        meta.appendChild(
          createEl("span", "wb-cls-badge wb-cls-badge--info", groupSize === 2 ? "二选一" : "互斥选项")
        );
      }
      if (mod.confirmation_status && !/^可切换(?:，二选一)?$/.test(mod.confirmation_status)) {
        meta.appendChild(createEl("span", "", mod.confirmation_status));
      }
      card.appendChild(meta);

      card.appendChild(createEl("div", "wb-module-tag", mod.tag));

      const upgrade = getUpgradeEvidenceLines(mod, false, isVisible);
      if (upgrade) {
        card.appendChild(createEl("div", "wb-module-note", upgrade.headline));
        if (upgrade.lines.length) {
          const details = createEl("details", "wb-module-note");
          details.appendChild(createEl("summary", "", "升级与装配关系"));
          for (const line of upgrade.lines) details.appendChild(createEl("div", "", line));
          card.appendChild(details);
        }
      }

      if (mod.model_effect || mod.selection_note) {
        card.appendChild(
          createEl(
            "div",
            "wb-module-note",
            normalizeDisplayText(mod.model_effect || mod.selection_note)
          )
        );
      }

      els.moduleList.appendChild(card);
    }
  }

  function renderSkins() {
    if (els.skinCount) {
      const extraCount = Math.max(0, wb.skins.length - 1);
      els.skinCount.textContent = extraCount > 0 ? `1 + ${extraCount}` : "1";
    }

    if (els.skinList) {
      els.skinList.innerHTML = "";
      for (const skin of wb.skins) {
        const isActive = skin.skin_tag === wb.skinTag;
        const isRawBase = skin.skin_tag === "__default__";
        const isVehicleDefault =
          !isRawBase && skin.skin_tag === wb.defaultSkinTag;

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = isActive ? "skin-item is-active" : "skin-item";
        btn.dataset.skinTag = skin.skin_tag;
        btn.setAttribute("role", "radio");
        btn.setAttribute("aria-checked", isActive ? "true" : "false");

        const displayName = isRawBase
          ? wb.defaultSkinTag !== "__default__"
            ? "原始无涂装"
            : normalizeDisplayText(skin.name || "默认涂装")
          : normalizeDisplayText(skin.name || skin.skin_tag);

        const top = createEl("div", "skin-item-top");
        top.appendChild(createEl("span", "skin-title", displayName));

        const badges = createEl("div", "skin-badges");
        if (isVehicleDefault) {
          badges.appendChild(
            createEl("span", "skin-badge skin-badge--default", "默认")
          );
        }
        const badgeSpec = getSkinBadgeSpec(skin, wb.defaultSkinTag);
        if (badgeSpec) {
          badges.appendChild(
            createEl("span", `skin-badge ${badgeSpec.cls}`, badgeSpec.label)
          );
        }
        if (skin.region_availability?.region_code === "cn_only" &&
            badgeSpec?.label !== skin.region_availability.label) {
          badges.appendChild(
            createEl("span", "skin-badge", skin.region_availability.label)
          );
        }
        const { forced } = modelLinks(skin);
        if (forced.length) {
          badges.appendChild(
            createEl(
              "span",
              "skin-badge skin-badge--warn",
              `联动 ${forced.length}`
            )
          );
        }
        top.appendChild(badges);
        btn.appendChild(top);

        if (!isRawBase) {
          btn.appendChild(createEl("span", "skin-tag-code", skin.skin_tag));
        }

        const subCount = Array.isArray(skin.geometry_substitutions)
          ? skin.geometry_substitutions.length
          : 0;
        let metaText =
          wb.defaultSkinTag !== "__default__"
            ? "无专属迷彩与几何替换的基础出厂外观"
            : "标准出厂涂装与基础几何";
        if (!isRawBase) {
          const parts = [];
          if (subCount > 0) parts.push(`几何替换 ${subCount} 项`);
          if (forced.length) {
            parts.push(`联动模块 ${forced.map((tag) => wb.modulesByTag.get(tag).name || tag).join("、")}`);
          }
          if (skin.region_availability?.region_code === "cn_only" &&
              (skin.classification_code === "C" || skin.skin_effect_type === "unconfirmed")) {
            parts.unshift("完整外观配置待核对");
          } else if (skin.classification_code === "C" && skin.confirmation_status) {
            parts.unshift(skin.confirmation_status);
          }
          if (parts.length === 0 && !skin.user_confirmation) {
            parts.push(skin.confirmation_status || "材质/外观涂装");
          }
          metaText = parts.join(" · ");
        }
        if (metaText) btn.appendChild(createEl("span", "skin-meta", metaText));

        btn.addEventListener("click", () => {
          if (wb.skinTag === skin.skin_tag) return;
          wb.skinTag = skin.skin_tag;
          wb.presets = buildModulePresets(wb.vehicle);
          wb.configPreset = matchPresetId(wb.selectedModuleTags);
          renderSkins();
          renderModuleConfigSelect();
          renderForcedModulesBanner();
          renderModuleList();
          triggerPreview(false);
        });

        els.skinList.appendChild(btn);
      }
    }

    renderSkinDetailBox();
  }

  function renderSkinDetailBox() {
    if (!els.skinDetailBox) return;
    els.skinDetailBox.innerHTML = "";
    const skin = getActiveSkin();

    if (skin.skin_tag === "__default__") {
      els.skinDetailBox.appendChild(
        createEl(
          "span",
          "",
          wb.defaultSkinTag !== "__default__"
            ? `当前已切换为原始无涂装，未使用该车出厂默认涂装 (${wb.defaultSkinTag})。`
            : "当前使用默认涂装。"
        )
      );
      return;
    }

    els.skinDetailBox.appendChild(
      createEl(
        "div",
        "skin-detail-title",
        [skin.name || skin.skin_tag, skin.region_availability?.region_code === "cn_only"
          ? "国服专属" : skin.user_confirmation ? "" : (skin.confirmation_status || skin.classification_code || "")]
          .filter(Boolean).join(" · ")
      )
    );

    const { forced, excluded } = modelLinks(skin);
    if (forced.length) {
      els.skinDetailBox.appendChild(
        createEl(
          "div",
          "",
          `联动模块：${forced.join("、")}`
        )
      );
    }

    if (excluded.length) {
      els.skinDetailBox.appendChild(
        createEl("div", "", `互斥模块：${excluded.join("、")}`)
      );
    }

    const subs = Array.isArray(skin.geometry_substitutions)
      ? skin.geometry_substitutions
      : [];
    if (subs.length > 0) {
      els.skinDetailBox.appendChild(
        createEl("div", "skin-detail-title", `GeometrySubstitutions (${subs.length})`)
      );
      const ul = createEl("ul", "skin-detail-list");
      for (const sub of subs) {
        const li = document.createElement("li");
        const comp = sub.component || "component";
        const target = sub.target || sub.material || "--";
        li.appendChild(createEl("code", "", comp));
        li.appendChild(document.createTextNode(" → "));
        li.appendChild(createEl("code", "", target));
        ul.appendChild(li);
      }
      els.skinDetailBox.appendChild(ul);
    }
    if (skin.classification_code === "C") {
      els.skinDetailBox.appendChild(
        createEl("div", "wb-module-note--c", skin.confirmation_note
          ? normalizeDisplayText(skin.confirmation_note)
          : "C 类未取得完整 XML 正文，按已知安全外观处理。")
      );
    } else if (subs.length === 0 && !skin.user_confirmation) {
      els.skinDetailBox.appendChild(
        createEl("div", "", "纯材质 / 涂装替换，无额外 GeometrySubstitutions。")
      );
    }

    const upgrade = getUpgradeEvidenceLines(skin, true, (tag) => shownOnSkin(tag, skin));
    if (upgrade) {
      els.skinDetailBox.appendChild(createEl("div", "", upgrade.headline));
      for (const line of upgrade.lines) els.skinDetailBox.appendChild(createEl("div", "", line));
    }

    // Generated link summaries also include background-only upgrades.
    if (skin.notes && !skin.notes.startsWith("强制联动模块")) {
      els.skinDetailBox.appendChild(createEl("div", "", normalizeDisplayText(skin.notes)));
    }
  }

  function updatePreviewBadge() {
    if (!els.previewBadge) return;
    const modeLabel = wb.mode === "armor"
      ? (wb.includeCollisionProxies ? "装甲 · 含碰撞代理" : "装甲 · 不含碰撞代理")
      : MODE_LABELS[wb.mode] || wb.mode;
    const skin = getActiveSkin();
    const skinLabel =
      skin.skin_tag === "__default__"
        ? wb.defaultSkinTag !== "__default__"
          ? "原始无涂装"
          : "默认涂装"
        : skin.skin_tag === wb.defaultSkinTag
          ? `${normalizeDisplayText(skin.name || skin.skin_tag, true)} (默认)`
          : normalizeDisplayText(skin.name || skin.skin_tag, true);
    const count = visibleSelection(wb.selectedModuleTags).length;
    uiText(els.previewBadge, `${modeLabel} · ${skinLabel}` + (count ? ` · 已选 ${count} 个模块` : ""));
  }

  function setOverlayState(state) {
    if (els.viewportOverlay) {
      els.viewportOverlay.dataset.state = state;
    }
  }

  async function loadGlbSafely(url, meta, reqId) {
    if (reqId !== wb.previewSeq) return;
    setOverlayState("loading");
    previewViewport?.setLoading?.("正在加载 3D 模型...");
    await Promise.resolve(
      previewViewport?.loadGlb?.(url, {
        vehicle_tag: wb.vehicleTag,
        vehicle_name: wb.vehicle?.name || wb.vehicleTag,
        mode: wb.mode,
        skin_tag: wb.skinTag,
        module_tags: getEffectiveModuleTags(),
        stats: meta?.stats || null,
        warnings: meta?.warnings || [],
      })
    );
    if (reqId === wb.previewSeq) {
      setOverlayState("ready");
    }
  }

  async function triggerPreview(forceRebuild = false) {
    if (!wb.vehicleTag) return;
    updatePreviewBadge();
    if (store.getState().config?.checks?.paths_configured === false) {
      setOverlayState("error");
      previewViewport?.setError?.("请先在右上角的“环境与导出设置”中填写并保存五项路径。");
      return;
    }

    const payload = {
      vehicle_tag: wb.vehicleTag,
      mode: wb.mode,
      skin_tag: wb.skinTag,
      module_tags: getEffectiveModuleTags(),
      force_rebuild: Boolean(forceRebuild),
      include_collision_proxies: wb.includeCollisionProxies,
    };

    // Keep the current view (including its camera) or the pending request.
    // Armor takes only equipment; dedicated wreck replacements still matter.
    const identity = wb.mode === "intact" ? null : JSON.stringify([
      wb.vehicleTag, wb.mode, [...payload.module_tags].sort(),
      wb.mode === "armor" && wb.includeCollisionProxies,
      wb.mode === "wreck" && getActiveSkin().geometry_substitutions?.some((sub) =>
        sub.damaged || sub.destroyed || sub.geometry_to_replace || sub.replace ||
        /[\\/]/.test(sub.target || "") || /emptygeo\.cgf$/i.test(sub.normal || "")
      ) ? wb.skinTag : "",
    ]);
    if (identity && identity === wb.previewIdentity && !forceRebuild) return;
    wb.previewIdentity = identity;
    const reqId = ++wb.previewSeq;
    previewViewport?.setModeStyle?.(wb.mode);
    setOverlayState("loading");
    previewViewport?.setLoading?.("正在构建 3D 预览 GLB...");

    try {
      const res = await api.requestPreview(payload);
      if (reqId !== wb.previewSeq) return;

      if (res?.status === "ready" && res.preview_url) {
        await loadGlbSafely(res.preview_url, res, reqId);
        return;
      }

      if (res?.status === "running" && res.job_id) {
        let fallbackUrl = res.preview_url || "";
        while (reqId === wb.previewSeq) {
          await delay(POLL_PREVIEW_MS);
          if (reqId !== wb.previewSeq) return;
          const job = await api.fetchJob(res.job_id, 0);
          if (reqId !== wb.previewSeq) return;

          if (job.status === "done") {
            const url = job.result?.preview_url || fallbackUrl;
            if (!url) {
              throw new Error("预览任务完成，但未返回预览地址");
            }
            await loadGlbSafely(url, job.result || res, reqId);
            return;
          }
          if (job.status === "error") {
            throw new Error(job.error || "预览任务执行失败");
          }
          const stage = STAGE_LABELS[job.stage] || "处理中";
          const pct = Number.isFinite(job.progress) ? ` ${job.progress}%` : "";
          setOverlayState("loading");
          previewViewport?.setLoading?.(`正在构建 3D 预览 (${stage}${pct})...`);
        }
        return;
      }

      if (res?.preview_url) {
        await loadGlbSafely(res.preview_url, res, reqId);
        return;
      }

      throw new Error("预览接口未返回有效状态或模型地址");
    } catch (err) {
      if (reqId !== wb.previewSeq) return;
      wb.previewIdentity = null;
      setOverlayState("error");
      const msg = err?.message || "3D 预览加载失败";
      previewViewport?.setError?.(msg, () => triggerPreview(true));
    }
  }

  function handleModuleToggle(mod, checked) {
    if (mod.weapon_group) {
      // 互斥武器组切换：移除同组其余模块，选中当前
      for (const m of wb.vehicle?.modules || []) {
        if (m.weapon_group === mod.weapon_group) {
          wb.selectedModuleTags.delete(m.tag);
        }
      }
      if (checked) {
        wb.selectedModuleTags.add(mod.tag);
      } else {
        const fallback = wb.presets[0].tags.find((t) => t !== mod.tag && wb.modulesByTag.get(t)?.weapon_group === mod.weapon_group);
        if (fallback) wb.selectedModuleTags.add(fallback);
      }
    } else {
      if (checked) {
        wb.selectedModuleTags.add(mod.tag);
      } else {
        wb.selectedModuleTags.delete(mod.tag);
      }
    }

    wb.configPreset = matchPresetId(wb.selectedModuleTags);
    renderModuleConfigSelect();
    renderModuleList();
    triggerPreview(false);
  }

  function stopExtractTimer() {
    if (wb.extractTimerId !== null) {
      clearInterval(wb.extractTimerId);
      wb.extractTimerId = null;
    }
  }

  function appendLogs(lines, replaceAll = false) {
    if (replaceAll) {
      wb.extractLogs = [...lines];
    } else {
      wb.extractLogs.push(...lines);
    }
    if (els.logDrawer) {
      uiText(els.logDrawer, wb.extractLogs.join("\n"));
      els.logDrawer.scrollTop = els.logDrawer.scrollHeight;
    }
  }

  function setLogsExpanded(expanded) {
    wb.logsExpanded = Boolean(expanded);
    if (els.logDrawer) {
      els.logDrawer.hidden = !wb.logsExpanded;
    }
    if (els.btnToggleLogs) {
      uiText(els.btnToggleLogs, wb.logsExpanded
        ? "收起执行日志"
        : "展开执行日志");
    }
  }

  function resetExtractUi() {
    wb.extractPolling = false;
    wb.extractJobId = null;
    stopExtractTimer();
    wb.extractLogs = [];
    wb.lastOutputDir = null;

    if (els.progressBox) {
      els.progressBox.hidden = true;
      els.progressBox.classList.remove("is-done", "is-error");
    }
    if (els.progressBar) els.progressBar.style.width = "0%";
    if (els.progressStage) uiText(els.progressStage, "准备中...");
    if (els.elapsedTime) els.elapsedTime.textContent = "00:00";
    if (els.btnOpenExportDir) els.btnOpenExportDir.hidden = true;
    if (els.btnCancelExtract) els.btnCancelExtract.hidden = false;
    if (els.logDrawer) els.logDrawer.textContent = "";
    setLogsExpanded(false);

    if (els.btnExtract) {
      els.btnExtract.disabled = false;
      uiText(els.btnExtract, "提取整车");
    }
  }

  async function startExtraction() {
    if (!wb.vehicleTag || wb.extractPolling) return;
    if (store.getState().config?.checks?.paths_configured === false) {
      onOpenSettings?.();
      return;
    }

    wb.extractPolling = true;
    wb.extractStartTs = Date.now();
    wb.extractLogs = [];
    wb.lastOutputDir = null;

    if (els.btnExtract) {
      els.btnExtract.disabled = true;
      uiText(els.btnExtract, "正在提取整车...");
    }
    if (els.progressBox) {
      els.progressBox.hidden = false;
      els.progressBox.classList.remove("is-done", "is-error");
    }
    if (els.btnOpenExportDir) els.btnOpenExportDir.hidden = true;
    if (els.btnCancelExtract) els.btnCancelExtract.hidden = false;
    if (els.progressBar) els.progressBar.style.width = "4%";
    if (els.progressStage) uiText(els.progressStage, "正在提交提取任务...");
    if (els.elapsedTime) els.elapsedTime.textContent = "00:00";
    if (els.logDrawer) els.logDrawer.textContent = "";

    stopExtractTimer();
    wb.extractTimerId = setInterval(() => {
      if (els.elapsedTime) {
        const elapsed = (Date.now() - wb.extractStartTs) / 1000;
        els.elapsedTime.textContent = formatElapsed(elapsed);
      }
    }, 1000);

    try {
      const payload = {
        vehicle_tag: wb.vehicleTag,
        mode: wb.mode,
        skin_tag: wb.skinTag,
        module_tags: getEffectiveModuleTags(),
        export_dir: null,
        include_collision_proxies: wb.includeCollisionProxies,
        pack_textures_in_blend: false,
      };
      const created = await api.requestExtract(payload);
      const jobId = created?.job_id;
      if (!jobId) {
        throw new Error("后端未返回有效的任务 ID");
      }
      wb.extractJobId = jobId;
      appendLogs([`[任务已创建] ${jobId} (${wb.vehicleTag} · ${wb.mode})`]);

      let logOffset = 0;
      while (wb.extractPolling && wb.extractJobId === jobId) {
        const job = await api.fetchJob(jobId, logOffset);
        if (!wb.extractPolling || wb.extractJobId !== jobId) return;

        if (Array.isArray(job.logs) && job.logs.length > 0) {
          if (
            typeof job.next_log_offset === "number" &&
            job.logs.length === job.next_log_offset &&
            logOffset > 0
          ) {
            appendLogs(job.logs, true);
          } else {
            appendLogs(job.logs, false);
          }
        }
        if (typeof job.next_log_offset === "number") {
          logOffset = job.next_log_offset;
        } else {
          logOffset = wb.extractLogs.length;
        }

        if (els.progressBar && Number.isFinite(job.progress)) {
          els.progressBar.style.width = `${Math.max(0, Math.min(100, job.progress))}%`;
        }
        if (els.progressStage && job.stage) {
          uiText(els.progressStage, STAGE_LABELS[job.stage] || "处理中");
        }

        if (job.status === "done") {
          wb.extractPolling = false;
          stopExtractTimer();
          const res = job.result || {};
          wb.lastOutputDir = res.output_dir || null;

          if (els.progressBox) els.progressBox.classList.add("is-done");
          if (els.progressBar) els.progressBar.style.width = "100%";

          const statsParts = [];
          if (typeof res.duration_sec === "number") {
            statsParts.push(`${res.duration_sec.toFixed(1)}s`);
          }
          if (typeof res.source_files_count === "number") {
            statsParts.push(`${res.source_files_count} 原文件`);
          }
          if (typeof res.textures_count === "number") {
            statsParts.push(`${res.textures_count} 贴图`);
          }
          if (els.progressStage) {
            uiText(els.progressStage, statsParts.length > 0
                ? `提取完成（${statsParts.join(" · ")}）`
                : "提取完成");
          }
          if (els.btnCancelExtract) els.btnCancelExtract.hidden = true;
          if (els.btnOpenExportDir) els.btnOpenExportDir.hidden = false;
          if (els.btnExtract) {
            els.btnExtract.disabled = false;
            uiText(els.btnExtract, "提取整车");
          }

          const doneLines = [];
          if (res.output_dir) doneLines.push(`[输出目录] ${res.output_dir}`);
          if (res.blend_path) doneLines.push(`[Blender 工程] ${res.blend_path}`);
          if (res.manifest_path) doneLines.push(`[导出清单] ${res.manifest_path}`);
          if (Array.isArray(res.warnings) && res.warnings.length > 0) {
            for (const w of res.warnings) {
              doneLines.push(`[警告] ${w}`);
            }
          }
          if (doneLines.length > 0) appendLogs(doneLines);
          return;
        }

        if (job.status === "error") {
          throw new Error(job.error || "整车提取失败");
        }

        await delay(POLL_EXTRACT_MS);
      }
    } catch (err) {
      wb.extractPolling = false;
      stopExtractTimer();
      const msg = err?.message || "提取任务发生错误";
      if (els.progressBox) els.progressBox.classList.add("is-error");
      if (els.progressStage) uiText(els.progressStage, `失败：${msg}`);
      if (els.btnCancelExtract) els.btnCancelExtract.hidden = true;
      if (els.btnExtract) {
        els.btnExtract.disabled = false;
        uiText(els.btnExtract, "提取整车");
      }
      appendLogs([`[错误] ${msg}`]);
      setLogsExpanded(true);
    }
  }

  function bindEvents() {
    if (els.page?.dataset.wbBound === "1") return;
    if (els.page) els.page.dataset.wbBound = "1";

    els.btnBack?.addEventListener("click", () => {
      wb.previewSeq += 1;
      onBack?.();
    });

    els.btnChangeDir?.addEventListener("click", () => {
      onOpenSettings?.({ focus: "export_dir" });
    });

    els.modeSelect?.addEventListener("change", () => {
      wb.mode = els.modeSelect.value || "intact";
      renderModeControls();
      triggerPreview(false);
    });

    els.chkCollisionProxies?.addEventListener("change", () => {
      wb.includeCollisionProxies = Boolean(els.chkCollisionProxies.checked);
      if (wb.mode === "armor") triggerPreview(false);
    });

    els.moduleConfigSelect?.addEventListener("change", () => {
      if (els.moduleConfigSelect.disabled) return;
      const presetId = els.moduleConfigSelect.value;
      wb.configPreset = presetId;
      const preset = wb.presets.find((p) => p.id === presetId);
      if (preset) {
        const next = new Set(preset.tags);
        const skin = getActiveSkin();
        // Selecting another preset must not destroy the user's off-skin choices.
        for (const t of [...(skin.forced_modules || []), ...(skin.excluded_modules || []),
            ...(skin.model_excluded_modules || []), ...(skin.model_hidden_modules || [])]) {
          if (wb.selectedModuleTags.has(t)) next.add(t);
          else next.delete(t);
        }
        wb.selectedModuleTags = next;
        renderModuleList();
        triggerPreview(false);
      }
    });

    els.btnExtract?.addEventListener("click", () => {
      startExtraction();
    });

    els.btnCancelExtract?.addEventListener("click", () => {
      if (!wb.extractPolling) return;
      wb.extractPolling = false;
      wb.extractJobId = null;
      stopExtractTimer();
      if (els.progressStage) {
        uiText(els.progressStage, "已停止前端轮询（后台如已启动将继续执行）");
      }
      if (els.btnCancelExtract) els.btnCancelExtract.hidden = true;
      if (els.btnExtract) {
        els.btnExtract.disabled = false;
        uiText(els.btnExtract, "提取整车");
      }
      appendLogs(["[提示] 用户已停止前端进度监控。"]);
    });

    els.btnToggleLogs?.addEventListener("click", () => {
      setLogsExpanded(!wb.logsExpanded);
    });

    els.btnOpenExportDir?.addEventListener("click", async () => {
      const target = wb.lastOutputDir || getConfiguredExportDir();
      try {
        await api.openFolder(target || "");
      } catch (err) {
        appendLogs([`[打开目录失败] ${err?.message || err}`]);
        setLogsExpanded(true);
      }
    });

    // 3D 视口工具条按钮
    els.btnVpReset?.addEventListener("click", () => {
      previewViewport?.resetCamera?.();
    });

    els.btnVpWireframe?.addEventListener("click", () => {
      wb.vpWireframe = !wb.vpWireframe;
      els.btnVpWireframe.setAttribute("aria-pressed", wb.vpWireframe ? "true" : "false");
      previewViewport?.setWireframe?.(wb.vpWireframe);
    });

    els.btnVpAutorotate?.addEventListener("click", () => {
      wb.vpAutorotate = !wb.vpAutorotate;
      els.btnVpAutorotate.setAttribute("aria-pressed", wb.vpAutorotate ? "true" : "false");
      previewViewport?.setAutoRotate?.(wb.vpAutorotate);
    });

    els.btnVpGrid?.addEventListener("click", () => {
      wb.vpGrid = !wb.vpGrid;
      els.btnVpGrid.setAttribute("aria-pressed", wb.vpGrid ? "true" : "false");
      previewViewport?.setGridVisible?.(wb.vpGrid);
    });

    store?.subscribe?.((state, prev) => {
      updateExportDirDisplay();
      if (state.view === "workbench" && wb.vehicle &&
          prev?.config?.checks?.paths_configured === false &&
          state.config?.checks?.paths_configured === true) {
        triggerPreview(false);
      }
    });
  }

  function render() {
    updateExportDirDisplay();
    renderHeader();
    renderModeControls();
    renderModuleConfigSelect();
    renderForcedModulesBanner();
    renderModuleList();
    renderSkins();
    updatePreviewBadge();
  }

  async function openVehicle(vehicleTag) {
    if (!vehicleTag) return;
    const seq = ++wb.loadSeq;
    wb.previewSeq += 1;
    wb.previewIdentity = null;

    wb.vehicleTag = vehicleTag;
    wb.vehicle = null;
    wb.skins = [];
    wb.modulesByTag = new Map();
    wb.mode = "intact";
    wb.skinTag = "__default__";
    wb.defaultSkinTag = "__default__";
    wb.configPreset = "default";
    wb.selectedModuleTags = new Set();
    wb.presets = [{ id: "default", label: "默认出厂配置", tags: [] }];

    resetExtractUi();
    render();
    setOverlayState("loading");
    previewViewport?.setLoading?.(`正在加载 ${vehicleTag} 配置与资源...`);

    try {
      const detail = await api.fetchVehicleDetail(vehicleTag);
      if (seq !== wb.loadSeq) return;

      wb.vehicle = detail;
      store?.setState?.({ vehicleDetail: detail });
      const normalizedSkins = normalizeSkins(detail);
      wb.skins = normalizedSkins.skins;
      wb.defaultSkinTag = normalizedSkins.defaultSkinTag;
      wb.skinTag = normalizedSkins.defaultSkinTag;
      wb.modulesByTag = new Map(
        (Array.isArray(detail?.modules) ? detail.modules : []).map((m) => [
          m.tag,
          m,
        ])
      );
      wb.presets = buildModulePresets(detail);
      wb.configPreset = "default";
      wb.selectedModuleTags = new Set(wb.presets[0]?.tags || []);

      const supported = Array.isArray(detail?.supported_modes)
        ? detail.supported_modes
        : ["intact", "armor", "wreck"];
      wb.mode = supported.includes("intact") ? "intact" : supported[0] || "intact";

      render();
      previewViewport?.resize?.();
      await triggerPreview(false);
    } catch (err) {
      if (seq !== wb.loadSeq) return;
      setOverlayState("error");
      previewViewport?.setError?.(
        err?.message || `加载载具 ${vehicleTag} 详情失败`,
        () => openVehicle(vehicleTag)
      );
    }
  }

  bindEvents();
  updateExportDirDisplay();

  return {
    openVehicle,
    render,
  };
}
