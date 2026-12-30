/**
 * Armored Warfare 载具资源提取器 · 页面 1（载具目录列表）
 * Owner: @hydrogen-14 (exclusive)
 */

import { uiAttr, uiText } from "./i18n.js?v=20261230-root-index";

const SVG_NS = "http://www.w3.org/2000/svg";

const DEFAULT_CLASSES = [
  { id: "AFV", name: "装甲战车", short: "战车", path: "M12 4a8 8 0 1 0 0 16a8 8 0 1 0 0-16M12 7a5 5 0 1 0 0 10a5 5 0 1 0 0-10" },
  { id: "MBT", name: "主战坦克", short: "主战", path: "M12 1 20 12 12 23 4 12Z" },
  { id: "SPG", name: "自行火炮", short: "火炮", path: "M5.5 21.5V8L12 2.5 18.5 8V21.5Z" },
  { id: "LT", name: "轻型坦克", short: "轻坦", path: "M12 1 20 12 12 23 4 12ZM12 4.5 6.5 12 12 19.5 17.5 12Z" },
  { id: "TD", name: "坦克歼击车", short: "歼击", path: "M5 12 19 4 19 20Z" },
];

const CLASS_LABELS = new Map(DEFAULT_CLASSES.map((c) => [c.id, c]));
// 只固定游戏徽标顺序。显示名来自目录中与英文客户端一致的经销商字段。
const DEALER_ORDER = [
  "Dealer_Firepower", "Dealer_Protection", "Dealer_Qiang",
  "Dealer_S01", "Dealer_S02", "Dealer_S03", "Dealer_Legendary",
];

export function vehicleSummary(vehicle, withDealer = false) {
  const cls = vehicle.vehicle_class;
  const labels = [`${vehicle.tier ?? "--"} 级`, CLASS_LABELS.get(cls)?.name || cls || "--"];
  if (withDealer) {
    labels.push(vehicle.dealer_name || vehicle.dealer || "--");
  }
  return labels.join(" · ");
}

function createSvgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

// 筛选按钮和车辆卡片共用图形，颜色由各自的容器提供。
function createClassIconSvg(vehicleClass, className = "") {
  const svg = createSvgEl("svg", {
    viewBox: "0 0 24 24", class: className, "aria-hidden": "true",
  });
  const info = CLASS_LABELS.get(vehicleClass);
  if (info) {
    svg.appendChild(createSvgEl("path", {
      d: info.path, fill: "currentColor", "fill-rule": "evenodd",
    }));
  }
  return svg;
}

/**
 * 生成单车缩略图加载失败时的战术剪影回退占位。
 */
function createThumbFallback(vehicleTag, vehicleClass) {
  const wrap = document.createElement("div");
  wrap.className = "veh-thumb-fallback";

  const svg = createSvgEl("svg", {
    viewBox: "0 0 64 32",
    fill: "none",
    "aria-hidden": "true",
  });
  // 简化坦克战术剪影
  svg.appendChild(
    createSvgEl("path", {
      d: "M8 21h40l6 4v3H6v-3l2-4zm8-8h18l4 8H12l4-8zm18 2h22v2.5H34V15z",
      stroke: "currentColor",
      "stroke-width": "1.6",
      "stroke-linejoin": "round",
    })
  );
  svg.appendChild(
    createSvgEl("circle", { cx: "14", cy: "27", r: "2", fill: "currentColor" })
  );
  svg.appendChild(
    createSvgEl("circle", { cx: "24", cy: "27", r: "2", fill: "currentColor" })
  );
  svg.appendChild(
    createSvgEl("circle", { cx: "34", cy: "27", r: "2", fill: "currentColor" })
  );
  svg.appendChild(
    createSvgEl("circle", { cx: "44", cy: "27", r: "2", fill: "currentColor" })
  );

  const label = document.createElement("span");
  label.className = "veh-thumb-fallback-label";
  uiText(label, vehicleClass ? `${CLASS_LABELS.get(vehicleClass)?.name || vehicleClass} · ${vehicleTag}` : vehicleTag);

  wrap.appendChild(svg);
  wrap.appendChild(label);
  return wrap;
}

function deriveDealerShort(dealer) {
  const rawName = String(dealer?.name || dealer?.id || "").trim();
  const cleanName = rawName.replace(/^Dealer[_-]?/i, "");
  const words = cleanName.split(/[\s_-]+/).filter(Boolean);
  if (words.length >= 2) {
    return (words[0][0] + words[1][0]).toUpperCase();
  }
  return cleanName.slice(0, 3).toUpperCase() || "DLR";
}

function isElementVisible(el) {
  return Boolean(el && !el.hidden);
}

/**
 * 初始化页面 1（载具列表页）。
 * @param {object} deps
 * @param {object} deps.api - API 客户端，需包含 fetchVehicles(params)
 * @param {object} [deps.store] - 全局状态仓库
 * @param {(vehicleTag: string) => void} [deps.onSelectVehicle] - 点击载具回调
 * @returns {{ render: () => void, refresh: () => Promise<void> }}
 */
export function initListView({ api, store, onSelectVehicle } = {}) {
  const els = {
    pageList: document.getElementById("page-list"),
    activeFilterChip: document.getElementById("active-filter-chip"),
    sortControls: document.getElementById("sort-controls"),
    sortButtons: Array.from(document.querySelectorAll("#sort-controls .sort-btn[data-sort]")),
    btnSortDir: document.getElementById("btn-sort-dir"),
    gridRegion: document.getElementById("vehicle-grid-region"),
    vehicleGrid: document.getElementById("vehicle-grid"),
    emptyState: document.getElementById("list-empty-state"),
    btnEmptyReset: document.getElementById("btn-empty-reset"),
    btnPageFirst: document.getElementById("btn-page-first"),
    btnPagePrev: document.getElementById("btn-page-prev"),
    pageIndicator: document.getElementById("page-indicator"),
    btnPageNext: document.getElementById("btn-page-next"),
    btnPageLast: document.getElementById("btn-page-last"),
    dealerSection: document.getElementById("dealer-section"),
    dealerGrid: document.getElementById("filter-dealer-grid"),
    nationGrid: document.getElementById("filter-nationality-grid"),
    nationSelection: document.getElementById("nationality-selection"),
    btnNationAll: document.getElementById("btn-nationality-all"),
    tierGrid: document.getElementById("filter-tier-grid"),
    tierButtons: Array.from(document.querySelectorAll("#filter-tier-grid .tier-btn[data-tier]")),
    btnTierAll: document.getElementById("btn-tier-all"),
    classGrid: document.getElementById("filter-class-grid"),
    classButtons: Array.from(document.querySelectorAll("#filter-class-grid .class-btn[data-class]")),
    chkHasSkins: document.getElementById("chk-has-skins"),
    chkHasGeom: document.getElementById("chk-has-geom"),
    cntHasSkins: document.getElementById("cnt-has-skins"),
    cntHasGeom: document.getElementById("cnt-has-geom"),
    searchInput: document.getElementById("filter-search-input"),
    btnClearSearch: document.getElementById("btn-clear-search"),
    vehiclesShownCount: document.getElementById("vehicles-shown-count"),
    btnResetFilters: document.getElementById("btn-reset-filters"),
    settingsDialog: document.getElementById("settings-dialog"),
  };

  const state = {
    q: "",
    dealers: new Set(),
    nationalities: new Set(),
    tiers: new Set(),
    classes: new Set(),
    hasSkins: false,
    hasGeomModules: false,
    sort: "tier",
    order: "desc",
    page: 1,
    pageSize: 40,
    totalFiltered: 0,
    totalPages: 0,
    facets: {
      dealers: [],
      classes: DEFAULT_CLASSES,
      tiers: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
      other_counts: {},
    },
    items: [],
    loading: false,
    error: null,
    hasLoadedOnce: false,
  };

  let requestSeq = 0;
  let inflightKey = null;
  let inflightPromise = null;
  let searchTimer = null;
  let renderedDealerSig = "";
  let renderedNationSig = "";
  let nationsById = new Map();
  let renderedClassSig = "";
  let errorBarEl = null;

  function buildQueryParams() {
    const params = {
      sort: state.sort,
      order: state.order,
      page: state.page,
      page_size: state.pageSize,
    };
    const qTrim = state.q.trim();
    if (qTrim) {
      params.q = qTrim;
    }
    if (state.dealers.size > 0) {
      params.dealer = Array.from(state.dealers).join(",");
    }
    if (state.nationalities.size > 0) {
      params.nationality = Array.from(state.nationalities).join(",");
    }
    if (state.tiers.size > 0) {
      params.tier = Array.from(state.tiers)
        .sort((a, b) => a - b)
        .join(",");
    }
    if (state.classes.size > 0) {
      params.vehicle_class = Array.from(state.classes).join(",");
    }
    if (state.hasSkins) {
      params.has_skins = "true";
    }
    if (state.hasGeomModules) {
      params.has_geometry_modules = "true";
    }
    return params;
  }

  function countActiveFilterDimensions() {
    let count = 0;
    if (state.dealers.size > 0) count += 1;
    if (state.nationalities.size > 0) count += 1;
    if (state.tiers.size > 0) count += 1;
    if (state.classes.size > 0) count += 1;
    if (state.hasSkins) count += 1;
    if (state.hasGeomModules) count += 1;
    if (state.q.trim()) count += 1;
    return count;
  }

  function renderSortControls() {
    for (const btn of els.sortButtons) {
      const isActive = btn.dataset.sort === state.sort;
      btn.classList.toggle("is-active", isActive);
      btn.setAttribute("aria-pressed", isActive ? "true" : "false");
    }
    if (els.btnSortDir) {
      els.btnSortDir.dataset.dir = state.order;
      uiText(els.btnSortDir, state.order === "asc" ? "升序 ↑" : "降序 ↓");
      uiAttr(els.btnSortDir, "aria-label",
        state.order === "asc" ? "当前升序，点击切换为降序" : "当前降序，点击切换为升序"
      );
    }
  }

  function renderDealerButtons() {
    if (!els.dealerGrid) return;
    const byId = new Map((state.facets?.dealers || []).map((d) => [d.id, d]));
    const order = new Set([...DEALER_ORDER, ...byId.keys()]);
    const dealers = [...order].map((id) => byId.get(id)).filter(Boolean);
    const sig = dealers.map((d) => `${d.id}:${d.count ?? ""}`).join("|");

    if (sig !== renderedDealerSig) {
      renderedDealerSig = sig;
      const frag = document.createDocumentFragment();

      for (const dealer of dealers) {
        const id = String(dealer.id || "");
        if (!id) continue;
        const name = String(dealer.name || id);
        const count = typeof dealer.count === "number" ? ` (${dealer.count})` : "";
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "dealer-btn";
        btn.dataset.dealer = id;
        btn.title = `${name}${count}`;
        btn.setAttribute("aria-label", name);

        const iconUrl = `/icons/dealer_emblems/${encodeURIComponent(id)}.svg`;
        const img = document.createElement("img");
        img.className = "dealer-icon";
        img.src = iconUrl;
        img.alt = "";
        img.addEventListener("error", () => {
          img.remove();
          if (!btn.querySelector(".dealer-fallback")) {
            const fb = document.createElement("span");
            fb.className = "dealer-fallback";
            fb.textContent = deriveDealerShort(dealer);
            btn.appendChild(fb);
          }
        });

        btn.appendChild(img);
        frag.appendChild(btn);
      }

      els.dealerGrid.replaceChildren(frag);
    }

    for (const btn of els.dealerGrid.querySelectorAll(".dealer-btn")) {
      const active = state.dealers.has(btn.dataset.dealer);
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }
  }

  function createNationFlag(nation) {
    const img = document.createElement("img");
    img.className = "nation-flag";
    img.src = nation.icon_url;
    uiAttr(img, "alt", nation.name);
    uiAttr(img, "title", nation.name);
    return img;
  }

  function renderNationButtons() {
    const grid = els.nationGrid;
    if (!grid) return;
    const nations = state.facets?.nationalities || [];
    const sig = JSON.stringify(nations);
    if (sig !== renderedNationSig) {
      renderedNationSig = sig;
      nationsById = new Map(nations.map((n) => [n.id, n]));
      const frag = document.createDocumentFragment();
      for (const nation of nations) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "filter-chip-btn nationality-btn";
        btn.dataset.nationality = nation.id;
        const title = `${nation.name}（${nation.count} 辆）`;
        uiAttr(btn, "title", title);
        uiAttr(btn, "aria-label", title);
        const flag = createNationFlag(nation);
        flag.removeAttribute("title");
        btn.appendChild(flag);
        frag.appendChild(btn);
      }
      grid.replaceChildren(frag);
    }
    for (const btn of grid.children) {
      const active = state.nationalities.has(btn.dataset.nationality);
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
    const count = state.nationalities.size;
    uiText(els.nationSelection, count ? `已选 ${count} 项` : "");
    if (state.hasLoadedOnce && !nations.length && !state.error) {
      uiText(els.nationSelection, "请重启提取器以加载国籍");
    }
  }

  function renderClassButtons() {
    if (!els.classGrid) return;
    const classes =
      Array.isArray(state.facets?.classes) && state.facets.classes.length > 0
        ? state.facets.classes
        : DEFAULT_CLASSES;
    const classMap = new Map(classes.map((c) => [String(c.id || ""), c]));
    const sig = classes.map((c) => `${c.id}:${c.count ?? ""}`).join("|");

    if (sig !== renderedClassSig) {
      renderedClassSig = sig;
      for (const btn of els.classButtons) {
        const cls = String(btn.dataset.class || "");
        const info = classMap.get(cls);
        const countSuffix = typeof info?.count === "number" ? ` (${info.count})` : "";
        const local = CLASS_LABELS.get(cls);
        const fullName = local?.name || info?.name || cls;
        uiAttr(btn, "title", fullName + countSuffix);
        uiAttr(btn, "aria-label", fullName);

        btn.replaceChildren();
        const icon = createClassIconSvg(cls, "class-btn-icon");

        const label = document.createElement("span");
        label.className = "class-btn-label";
        uiText(label, local?.short || cls);

        btn.appendChild(icon);
        btn.appendChild(label);
      }
    }

    for (const btn of els.classButtons) {
      const cls = String(btn.dataset.class || "");
      const active = state.classes.has(cls);
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }
  }

  function renderTierButtons() {
    for (const btn of els.tierButtons) {
      const tierNum = Number(btn.dataset.tier);
      const active = state.tiers.has(tierNum);
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }
    if (els.btnTierAll) {
      const action = state.tiers.size > 0 ? "清空" : "全选";
      uiText(els.btnTierAll, action);
      uiAttr(els.btnTierAll, "aria-label", `${action}载具等级`);
    }
  }

  function renderOtherCheckboxes() {
    const counts = state.facets?.other_counts || {};
    const bindCheck = (chk, cntEl, checked, countVal) => {
      if (chk) {
        chk.checked = Boolean(checked);
        const row = chk.closest(".check-item");
        if (row) row.classList.toggle("is-checked", Boolean(checked));
      }
      if (cntEl) {
        cntEl.textContent = typeof countVal === "number" ? String(countVal) : "--";
      }
    };

    bindCheck(els.chkHasSkins, els.cntHasSkins, state.hasSkins, counts.has_skins);
    bindCheck(els.chkHasGeom, els.cntHasGeom, state.hasGeomModules, counts.has_geometry_modules);
  }

  function renderSearchAndSummary() {
    if (els.searchInput && els.searchInput.value !== state.q) {
      els.searchInput.value = state.q;
    }
    if (els.btnClearSearch) {
      els.btnClearSearch.hidden = state.q.length === 0;
    }

    const activeCount = countActiveFilterDimensions();
    if (els.activeFilterChip) {
      if (activeCount > 0) {
        uiText(els.activeFilterChip, `已启用 ${activeCount} 项筛选`);
        els.activeFilterChip.hidden = false;
      } else {
        els.activeFilterChip.hidden = true;
      }
    }

    if (els.vehiclesShownCount) {
      const shown = state.hasLoadedOnce ? state.totalFiltered : "--";
      uiText(els.vehiclesShownCount, `共 ${shown} 辆载具`);
    }
  }

  function renderPagination() {
    const totalPages = state.totalPages || 0;
    const currentPage = totalPages > 0 ? Math.min(state.page, totalPages) : 0;

    if (els.pageIndicator) {
      els.pageIndicator.textContent = `${currentPage} / ${totalPages}`;
    }

    const atStart = totalPages <= 1 || currentPage <= 1;
    const atEnd = totalPages <= 1 || currentPage >= totalPages;

    if (els.btnPageFirst) els.btnPageFirst.disabled = atStart;
    if (els.btnPagePrev) els.btnPagePrev.disabled = atStart;
    if (els.btnPageNext) els.btnPageNext.disabled = atEnd;
    if (els.btnPageLast) els.btnPageLast.disabled = atEnd;
  }

  function renderErrorBanner() {
    if (!els.gridRegion) return;
    if (!state.error) {
      if (errorBarEl) {
        errorBarEl.remove();
        errorBarEl = null;
      }
      return;
    }

    if (!errorBarEl) {
      errorBarEl = document.createElement("div");
      errorBarEl.id = "list-error-bar";
      errorBarEl.className = "list-error-bar";

      const msg = document.createElement("span");
      msg.className = "list-error-msg";

      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "btn btn-secondary";
      uiText(retryBtn, "重试加载");
      retryBtn.addEventListener("click", () => {
        refresh();
      });

      errorBarEl.appendChild(msg);
      errorBarEl.appendChild(retryBtn);
      els.gridRegion.prepend(errorBarEl);
    }

    const msgEl = errorBarEl.querySelector(".list-error-msg");
    if (msgEl) {
      uiText(msgEl, `载具目录请求失败：${state.error}`);
    }
  }

  function createVehicleTile(item) {
    const tag = String(item.vehicle_tag || "");
    const name = String(item.name || tag);
    const tier = item.tier != null ? String(item.tier) : "-";
    const vClass = String(item.vehicle_class || "");
    const skinCount = Number(item.skin_count || 0);
    const hasGeom = Boolean(item.has_selectable_geometry_modules);

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "veh-tile";
    btn.setAttribute("role", "listitem");
    btn.dataset.vehicleTag = tag;
    const nation = nationsById.get(item.nationality);
    uiAttr(btn, "aria-label", [nation?.name, vehicleSummary(item), name].filter(Boolean).join(" · "));

    // 顶部徽章区
    const top = document.createElement("div");
    top.className = "veh-tile-top";
    if (nation) top.appendChild(createNationFlag(nation));

    const rightBadges = document.createElement("span");
    rightBadges.className = "veh-tile-badges-right";
    if (skinCount > 0) {
      const sb = document.createElement("span");
      sb.className = "veh-badge veh-badge--skin tabular-nums";
      uiText(sb, `${skinCount} 涂装`);
      rightBadges.appendChild(sb);
    }
    if (hasGeom) {
      const dot = document.createElement("span");
      dot.className = "veh-geom-dot";
      uiAttr(dot, "title", "含已确认几何替换模块");
      rightBadges.appendChild(dot);
    }

    top.appendChild(rightBadges);

    // 中间 16:9 载具图标区
    const thumbWrap = document.createElement("div");
    thumbWrap.className = "veh-thumb-wrap";

    const img = document.createElement("img");
    img.className = "veh-thumb";
    img.loading = "lazy";
    img.alt = name;
    img.src = item.icon_url || `/icons/${encodeURIComponent(tag)}.png`;
    img.addEventListener("error", () => {
      img.remove();
      if (!thumbWrap.querySelector(".veh-thumb-fallback")) {
        thumbWrap.appendChild(createThumbFallback(tag, vClass));
      }
    });
    thumbWrap.appendChild(img);

    // 底部车种符号 + Tier + 车名
    const meta = document.createElement("div");
    meta.className = "veh-tile-meta";

    const classWrap = document.createElement("span");
    classWrap.className = "veh-class-icon";
    classWrap.dataset.class = vClass;
    uiAttr(classWrap, "title", CLASS_LABELS.get(vClass)?.name || vClass);
    classWrap.setAttribute("aria-hidden", "true");
    classWrap.appendChild(createClassIconSvg(vClass));

    const tierEl = document.createElement("span");
    tierEl.className = "veh-tier tabular-nums";
    tierEl.textContent = tier;

    const nameEl = document.createElement("span");
    nameEl.className = "veh-name";
    nameEl.title = `${name} (${tag})`;
    nameEl.textContent = name;

    meta.appendChild(classWrap);
    meta.appendChild(tierEl);
    meta.appendChild(nameEl);

    btn.appendChild(top);
    btn.appendChild(thumbWrap);
    btn.appendChild(meta);
    return btn;
  }

  function renderGrid() {
    if (!els.vehicleGrid) return;

    if (!state.hasLoadedOnce && state.loading) {
      // 保留首屏骨架占位直至首次响应返回
      if (els.emptyState) els.emptyState.hidden = true;
      return;
    }

    const items = Array.isArray(state.items) ? state.items : [];
    if (items.length === 0) {
      els.vehicleGrid.replaceChildren();
      if (els.emptyState) {
        els.emptyState.hidden = Boolean(state.error);
      }
      return;
    }

    if (els.emptyState) {
      els.emptyState.hidden = true;
    }

    const frag = document.createDocumentFragment();
    for (const item of items) {
      frag.appendChild(createVehicleTile(item));
    }
    els.vehicleGrid.replaceChildren(frag);
  }

  function render() {
    renderSortControls();
    renderDealerButtons();
    renderNationButtons();
    renderClassButtons();
    renderTierButtons();
    renderOtherCheckboxes();
    renderSearchAndSummary();
    renderPagination();
    renderErrorBanner();
    renderGrid();
  }

  async function refresh() {
    if (!api || typeof api.fetchVehicles !== "function") {
      state.error = "缺少 api.fetchVehicles 接口实现";
      render();
      return;
    }

    const params = buildQueryParams();
    const paramsKey = JSON.stringify(params);
    if (inflightPromise && inflightKey === paramsKey) {
      return inflightPromise;
    }

    const mySeq = ++requestSeq;
    state.loading = true;
    state.error = null;
    inflightKey = paramsKey;

    const run = (async () => {
      try {
        const data = await api.fetchVehicles(params);
        if (mySeq !== requestSeq) return;

        const totalPages = Number(data?.total_pages ?? 0);
        if (totalPages > 0 && state.page > totalPages) {
          state.page = totalPages;
          inflightKey = null;
          inflightPromise = null;
          await refresh();
          return;
        }

        state.totalFiltered = Number(data?.total_filtered ?? 0);
        state.totalPages = totalPages;
        state.page = Number(data?.page ?? state.page);
        state.facets = data?.facets || state.facets;
        state.items = Array.isArray(data?.items) ? data.items : [];
        state.hasLoadedOnce = true;
        state.loading = false;
        state.error = null;
        render();
      } catch (err) {
        if (mySeq !== requestSeq) return;
        state.loading = false;
        state.hasLoadedOnce = true;
        state.error = err instanceof Error ? err.message : String(err || "未知网络错误");
        render();
      } finally {
        if (mySeq === requestSeq) {
          inflightKey = null;
          inflightPromise = null;
        }
      }
    })();

    inflightPromise = run;
    return run;
  }

  function resetAllFilters() {
    if (searchTimer) {
      clearTimeout(searchTimer);
      searchTimer = null;
    }
    state.q = "";
    state.dealers.clear();
    state.nationalities.clear();
    state.tiers.clear();
    state.classes.clear();
    state.hasSkins = false;
    state.hasGeomModules = false;
    state.page = 1;
    render();
    refresh();
  }

  function goToPage(targetPage) {
    const maxPage = Math.max(1, state.totalPages || 1);
    const next = Math.min(Math.max(1, targetPage), maxPage);
    if (next === state.page) return;
    state.page = next;
    renderPagination();
    refresh();
    if (els.gridRegion) {
      els.gridRegion.scrollTop = 0;
    }
  }

  // 事件绑定：排序
  if (els.sortControls) {
    els.sortControls.addEventListener("click", (ev) => {
      const sortBtn = ev.target.closest(".sort-btn[data-sort]");
      if (sortBtn) {
        const nextSort = sortBtn.dataset.sort;
        if (!nextSort) return;
        if (state.sort === nextSort) {
          state.order = state.order === "asc" ? "desc" : "asc";
        } else {
          state.sort = nextSort;
          state.order = nextSort === "tier" ? "desc" : "asc";
        }
        state.page = 1;
        renderSortControls();
        refresh();
        return;
      }

      if (ev.target.closest("#btn-sort-dir")) {
        state.order = state.order === "asc" ? "desc" : "asc";
        state.page = 1;
        renderSortControls();
        refresh();
      }
    });
  }

  // 事件绑定：载具网格点击委托
  if (els.vehicleGrid) {
    els.vehicleGrid.addEventListener("click", (ev) => {
      const tile = ev.target.closest(".veh-tile[data-vehicle-tag]");
      if (!tile || tile.dataset.placeholder === "true") return;
      const tag = tile.dataset.vehicleTag;
      if (tag && typeof onSelectVehicle === "function") {
        onSelectVehicle(tag);
      }
    });
  }

  // 事件绑定：分页按钮
  els.btnPageFirst?.addEventListener("click", () => goToPage(1));
  els.btnPagePrev?.addEventListener("click", () => goToPage(state.page - 1));
  els.btnPageNext?.addEventListener("click", () => goToPage(state.page + 1));
  els.btnPageLast?.addEventListener("click", () => goToPage(state.totalPages || 1));

  // 事件绑定：键盘翻页（仅当列表页可见且焦点不在输入控件/弹窗时）
  document.addEventListener("keydown", (ev) => {
    if (!isElementVisible(els.pageList)) return;
    if (isElementVisible(els.settingsDialog)) return;
    if (ev.altKey || ev.ctrlKey || ev.metaKey) return;

    const target = ev.target;
    if (target instanceof HTMLElement) {
      const tagName = target.tagName;
      if (
        tagName === "INPUT" ||
        tagName === "TEXTAREA" ||
        tagName === "SELECT" ||
        target.isContentEditable
      ) {
        return;
      }
    }

    if (ev.key === "ArrowLeft" || ev.key === "PageUp") {
      if (state.page > 1) {
        ev.preventDefault();
        goToPage(state.page - 1);
      }
    } else if (ev.key === "ArrowRight" || ev.key === "PageDown") {
      if (state.totalPages > 0 && state.page < state.totalPages) {
        ev.preventDefault();
        goToPage(state.page + 1);
      }
    }
  });

  function changeNationality(id) {
    if (!id) state.nationalities.clear();
    else if (state.nationalities.has(id)) state.nationalities.delete(id);
    else state.nationalities.add(id);
    state.page = 1;
    renderNationButtons();
    renderSearchAndSummary();
    refresh();
  }

  els.nationGrid?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-nationality]");
    if (btn) changeNationality(btn.dataset.nationality);
  });
  els.btnNationAll?.addEventListener("click", () => changeNationality(null));

  // 事件绑定：Dealer 筛选（委托）
  els.dealerSection?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-dealer]");
    if (!btn) return;
    const dealerId = btn.dataset.dealer;
    if (!dealerId) return;

    if (dealerId === "all") {
      if (state.dealers.size === 0) return;
      state.dealers.clear();
    } else if (state.dealers.has(dealerId)) {
      state.dealers.delete(dealerId);
    } else {
      state.dealers.add(dealerId);
    }
    state.page = 1;
    renderDealerButtons();
    renderSearchAndSummary();
    refresh();
  });

  // 事件绑定：Tier 筛选
  els.tierGrid?.addEventListener("click", (ev) => {
    const btn = ev.target.closest(".tier-btn[data-tier]");
    if (!btn) return;
    const tierNum = Number(btn.dataset.tier);
    if (!Number.isInteger(tierNum)) return;

    if (state.tiers.has(tierNum)) {
      state.tiers.delete(tierNum);
    } else {
      state.tiers.add(tierNum);
    }
    state.page = 1;
    renderTierButtons();
    renderSearchAndSummary();
    refresh();
  });

  els.btnTierAll?.addEventListener("click", () => {
    if (state.tiers.size > 0) {
      state.tiers.clear();
    } else {
      for (let t = 1; t <= 10; t += 1) {
        state.tiers.add(t);
      }
    }
    state.page = 1;
    renderTierButtons();
    renderSearchAndSummary();
    refresh();
  });

  // 事件绑定：Class 筛选
  els.classGrid?.addEventListener("click", (ev) => {
    const btn = ev.target.closest(".class-btn[data-class]");
    if (!btn) return;
    const cls = btn.dataset.class;
    if (!cls) return;

    if (state.classes.has(cls)) {
      state.classes.delete(cls);
    } else {
      state.classes.add(cls);
    }
    state.page = 1;
    renderClassButtons();
    renderSearchAndSummary();
    refresh();
  });

  // 事件绑定：Other 复选框
  const otherList = document.getElementById("filter-other-list");
  otherList?.addEventListener("change", (ev) => {
    const input = ev.target;
    if (!(input instanceof HTMLInputElement) || input.type !== "checkbox") return;
    const key = input.dataset.filter;
    if (!key) return;

    if (key === "has_skins") {
      state.hasSkins = input.checked;
    } else if (key === "has_geom_modules") {
      state.hasGeomModules = input.checked;
    }
    state.page = 1;
    renderOtherCheckboxes();
    renderSearchAndSummary();
    refresh();
  });

  // 事件绑定：名称/Tag 搜索（防抖）
  els.searchInput?.addEventListener("input", () => {
    state.q = els.searchInput.value;
    if (els.btnClearSearch) {
      els.btnClearSearch.hidden = state.q.length === 0;
    }
    if (searchTimer) clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      searchTimer = null;
      state.page = 1;
      renderSearchAndSummary();
      refresh();
    }, 220);
  });

  els.searchInput?.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && state.q.length > 0) {
      ev.preventDefault();
      if (searchTimer) {
        clearTimeout(searchTimer);
        searchTimer = null;
      }
      state.q = "";
      state.page = 1;
      renderSearchAndSummary();
      refresh();
    }
  });

  els.btnClearSearch?.addEventListener("click", () => {
    if (searchTimer) {
      clearTimeout(searchTimer);
      searchTimer = null;
    }
    state.q = "";
    state.page = 1;
    renderSearchAndSummary();
    els.searchInput?.focus();
    refresh();
  });

  // 事件绑定：重置筛选
  els.btnResetFilters?.addEventListener("click", resetAllFilters);
  els.btnEmptyReset?.addEventListener("click", resetAllFilters);

  // 初始化渲染与首次拉取
  render();
  if (store && typeof store.getState === "function") {
    // 保留对 store 的安全读取兼容，不假设未锁定的内部键名
    store.getState();
  }
  refresh();

  return {
    render,
    refresh,
  };
}
