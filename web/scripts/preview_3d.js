/**
 * Armored Warfare 载具资源提取工作台 - 中间栏 Three.js 3D 模型预览视口
 *
 * 严格使用 index.html 中声明的离线 importmap：
 *   - "three"
 *   - "three/addons/OrbitControls.js"
 *   - "three/addons/GLTFLoader.js"
 *   - "three/addons/RoomEnvironment.js"
 * 严禁任何外网 CDN 请求。
 */

import { uiText } from "./i18n.js?v=20261230-root-index";

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { GLTFLoader } from 'three/addons/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/RoomEnvironment.js';

const CANVAS_BG_HEX = 0x111110;
const ARMOR_WHITE_HEX = 0xdcd8d0;
const ARMOR_EDGE_HEX = 0x1e293b;
const ARMOR_PROXY_HEX = 0xf59e0b;
const DEFAULT_FOV = 40;
const DEFAULT_AZIMUTH_RAD = THREE.MathUtils.degToRad(38);
const DEFAULT_ELEVATION_RAD = THREE.MathUtils.degToRad(18);

/**
 * 对单个或数组材质执行回调。
 * @param {THREE.Material | THREE.Material[] | null | undefined} material
 * @param {(mat: THREE.Material) => void} fn
 */
function forEachMaterial(material, fn) {
  if (!material) return;
  if (Array.isArray(material)) {
    for (const mat of material) {
      if (mat) fn(mat);
    }
  } else {
    fn(material);
  }
}

/**
 * 释放材质及其关联的全部纹理。
 * @param {THREE.Material | THREE.Material[] | null | undefined} material
 * @param {Set<THREE.Material>} [skipSet]
 */
function disposeMaterial(material, skipSet) {
  forEachMaterial(material, (mat) => {
    if (skipSet && skipSet.has(mat)) return;
    for (const key of Object.keys(mat)) {
      const value = mat[key];
      if (value && typeof value === 'object' && value.isTexture) {
        value.dispose();
      }
    }
    if (typeof mat.dispose === 'function') {
      mat.dispose();
    }
    if (skipSet) skipSet.add(mat);
  });
}

/**
 * 递归彻底释放 Object3D 树的几何体、材质与贴图显存。
 * @param {THREE.Object3D | null | undefined} root
 */
function disposeObject3D(root) {
  if (!root) return;
  const disposedMaterials = new Set();
  root.traverse((obj) => {
    if (obj.geometry && typeof obj.geometry.dispose === 'function') {
      obj.geometry.dispose();
    }
    if (obj.material) {
      disposeMaterial(obj.material, disposedMaterials);
    }
    if (obj.userData && obj.userData.__origMaterial) {
      disposeMaterial(obj.userData.__origMaterial, disposedMaterials);
      obj.userData.__origMaterial = null;
    }
    if (obj.userData && obj.userData.__armorMaterial) {
      disposeMaterial(obj.userData.__armorMaterial, disposedMaterials);
      obj.userData.__armorMaterial = null;
    }
  });
}

/**
 * 判断网格是否为装甲碰撞代理（Box/Cylinder/Collision Proxy）。
 * 优先判定 glTF 节点 extras 传入的 userData.is_collision_proxy；
 * 名称兜底严禁使用泛化 "proxy"，避免误命中 "Proxy Armor 01" / "Proxy Wheels" 装甲物理网格。
 * @param {THREE.Object3D} obj
 * @returns {boolean}
 */
function isCollisionProxyObject(obj) {
  if (obj.userData && obj.userData.is_collision_proxy === true) return true;
  if (obj.parent && obj.parent.userData && obj.parent.userData.is_collision_proxy === true) {
    return true;
  }
  if (obj.userData && obj.userData.is_collision_proxy === false) return false;
  if (obj.parent && obj.parent.userData && obj.parent.userData.is_collision_proxy === false) {
    return false;
  }
  const name = (obj.name || '').toLowerCase();
  return /(collision_proxy|collision|collider|hitbox|phys_box|phys_cyl|bbox)/.test(name);
}

/**
 * 基于离线 RoomEnvironment 构建明亮均匀的棚拍/机库 PMREM 环境反射贴图，
 * 避免金属与暗面材质在深色背景中发黑死黑。
 * @param {THREE.WebGLRenderer} renderer
 * @returns {THREE.WebGLRenderTarget | null}
 */
function createHangarEnvironment(renderer) {
  try {
    const pmrem = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envRT = pmrem.fromScene(roomEnv, 0.04);
    if (typeof roomEnv.dispose === 'function') {
      roomEnv.dispose();
    }
    pmrem.dispose();
    return envRT;
  } catch {
    return null;
  }
}

/**
 * 同步按钮的 aria-pressed 与 .is-active 状态。
 * @param {HTMLElement | null | undefined} btn
 * @param {boolean} pressed
 */
function syncToggleButtonState(btn, pressed) {
  if (!btn) return;
  btn.setAttribute('aria-pressed', pressed ? 'true' : 'false');
  btn.classList.toggle('is-active', Boolean(pressed));
}

/**
 * 统计模型网格数量与三角面数量。
 * @param {THREE.Object3D} root
 * @returns {{ meshes: number, triangles: number }}
 */
function computeModelStats(root) {
  let meshes = 0;
  let triangles = 0;
  root.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry) return;
    if (obj.userData && obj.userData.__isArmorEdge) return;
    meshes += 1;
    const geom = obj.geometry;
    if (geom.index) {
      triangles += Math.floor(geom.index.count / 3);
    } else if (geom.attributes && geom.attributes.position) {
      triangles += Math.floor(geom.attributes.position.count / 3);
    }
  });
  return { meshes, triangles };
}

/**
 * 创建并管理 3D 模型预览视口。
 *
 * @param {HTMLCanvasElement | string | null} canvasEl
 * @param {object} [uiRefs]
 * @returns {object}
 */
export function createPreviewViewport(canvasEl, uiRefs = {}) {
  const canvas =
    typeof canvasEl === 'string'
      ? document.querySelector(canvasEl)
      : canvasEl || document.getElementById('three-canvas');

  if (!canvas) {
    throw new Error('createPreviewViewport: 找不到目标 <canvas> 元素');
  }

  const refs = {
    container:
      uiRefs.containerEl ||
      uiRefs.container ||
      uiRefs.viewportEl ||
      canvas.parentElement ||
      document.getElementById('wb-center-viewport'),
    overlay: uiRefs.overlay || uiRefs.overlayEl || document.getElementById('wb-viewport-overlay'),
    status: uiRefs.status || uiRefs.statusEl || document.getElementById('wb-viewport-status'),
    retryBtn: uiRefs.retryBtn || uiRefs.retryButton || document.getElementById('btn-vp-retry'),
    badge: uiRefs.badge || uiRefs.badgeEl || document.getElementById('wb-preview-badge'),
    resetBtn: uiRefs.resetBtn || uiRefs.resetButton || document.getElementById('btn-vp-reset'),
    wireframeBtn:
      uiRefs.wireframeBtn || uiRefs.wireframeButton || document.getElementById('btn-vp-wireframe'),
    autoRotateBtn:
      uiRefs.autoRotateBtn || uiRefs.autoRotateButton || document.getElementById('btn-vp-autorotate'),
    gridBtn: uiRefs.gridBtn || uiRefs.gridButton || document.getElementById('btn-vp-grid'),
  };

  let disposed = false;
  let currentMode = 'intact';
  let wireframeEnabled = false;
  let autoRotateEnabled = false;
  let gridVisible = true;
  let currentLoadToken = 0;
  let currentModel = null;
  let modelCenter = new THREE.Vector3(0, 1, 0);
  let modelRadius = 4;
  let activeRetryHandler = null;
  let rafId = 0;

  // --- 遮罩与状态控制 ---
  function setLoading(text) {
    if (disposed) return;
    activeRetryHandler = null;
    if (refs.retryBtn) refs.retryBtn.hidden = true;
    if (refs.status) uiText(refs.status, text || '正在加载 3D 预览模型...');
    if (refs.overlay) {
      refs.overlay.hidden = false;
      refs.overlay.dataset.state = 'loading';
    }
  }

  function setError(text, onRetry) {
    if (disposed) return;
    activeRetryHandler = typeof onRetry === 'function' ? onRetry : null;
    if (refs.status) uiText(refs.status, text || '3D 预览加载失败');
    if (refs.retryBtn) {
      refs.retryBtn.hidden = !activeRetryHandler;
    }
    if (refs.overlay) {
      refs.overlay.hidden = false;
      refs.overlay.dataset.state = 'error';
    }
  }

  function hideOverlay() {
    activeRetryHandler = null;
    if (refs.retryBtn) refs.retryBtn.hidden = true;
    if (refs.overlay) {
      refs.overlay.hidden = true;
      delete refs.overlay.dataset.state;
    }
  }

  const handleRetryClick = () => {
    if (typeof activeRetryHandler === 'function') {
      activeRetryHandler();
    }
  };
  if (refs.retryBtn) {
    refs.retryBtn.addEventListener('click', handleRetryClick);
  }

  // --- WebGL 渲染器与场景初始化 ---
  let renderer = null;
  try {
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
  } catch (err) {
    setError(`当前浏览器环境无法初始化 WebGL 3D 视口：${err?.message || err}`);
    return createFallbackController();
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  if ('outputColorSpace' in renderer && THREE.SRGBColorSpace) {
    renderer.outputColorSpace = THREE.SRGBColorSpace;
  }
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(CANVAS_BG_HEX);
  scene.fog = new THREE.Fog(CANVAS_BG_HEX, 24, 72);

  const envRT = createHangarEnvironment(renderer);
  if (envRT) {
    scene.environment = envRT.texture;
    if ('environmentIntensity' in scene) {
      scene.environmentIntensity = 0.65;
    }
  }

  const camera = new THREE.PerspectiveCamera(DEFAULT_FOV, 1, 0.05, 500);
  camera.position.set(6, 3.2, 7.5);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.enablePan = true;
  controls.screenSpacePanning = true;
  controls.minDistance = 1.5;
  controls.maxDistance = 45;
  controls.maxPolarAngle = Math.PI * 0.92;
  controls.autoRotate = false;
  controls.autoRotateSpeed = 1.4;
  controls.target.set(0, 1, 0);
  controls.update();

  // --- 机库三点布光 + 半球光 ---
  const hemiLight = new THREE.HemisphereLight(0xf1f5f9, 0x44403c, 0.72);
  hemiLight.position.set(0, 20, 0);
  scene.add(hemiLight);

  const ambientLight = new THREE.AmbientLight(0xffffff, 0.1);
  scene.add(ambientLight);

  const keyLight = new THREE.DirectionalLight(0xfff7ed, 1.85);
  keyLight.position.set(12, 18, 14);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.bias = -0.0005;
  keyLight.shadow.normalBias = 0.02;
  keyLight.shadow.camera.near = 1;
  keyLight.shadow.camera.far = 60;
  keyLight.shadow.camera.left = -10;
  keyLight.shadow.camera.right = 10;
  keyLight.shadow.camera.top = 10;
  keyLight.shadow.camera.bottom = -10;
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.85);
  fillLight.position.set(-14, 9, 12);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(0xfef3c7, 0.8);
  rimLight.position.set(-10, 12, -16);
  scene.add(rimLight);

  // --- 机库地面网格与接触阴影接收面 ---
  const gridGroup = new THREE.Group();
  gridGroup.name = '__hangar_grid_group';

  const gridHelper = new THREE.GridHelper(32, 32, 0x57534e, 0x262421);
  if (gridHelper.material) {
    forEachMaterial(gridHelper.material, (mat) => {
      mat.transparent = true;
      mat.opacity = 0.65;
      mat.depthWrite = false;
    });
  }
  gridHelper.position.y = 0;
  gridGroup.add(gridHelper);

  const shadowFloorGeom = new THREE.CircleGeometry(18, 48);
  const shadowFloorMat = new THREE.ShadowMaterial({ opacity: 0.36 });
  const shadowFloor = new THREE.Mesh(shadowFloorGeom, shadowFloorMat);
  shadowFloor.rotation.x = -Math.PI / 2;
  shadowFloor.position.y = -0.002;
  shadowFloor.receiveShadow = true;
  gridGroup.add(shadowFloor);

  scene.add(gridGroup);

  const loader = new GLTFLoader();

  // --- 尺寸自适应 ---
  function resize() {
    if (disposed) return;
    const target = refs.container || canvas.parentElement || canvas;
    const width = Math.max(0, Math.floor(target.clientWidth || canvas.clientWidth || 0));
    const height = Math.max(0, Math.floor(target.clientHeight || canvas.clientHeight || 0));
    if (width === 0 || height === 0) return;

    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }

  let resizeObserver = null;
  if (typeof ResizeObserver === 'function' && refs.container) {
    resizeObserver = new ResizeObserver(() => resize());
    resizeObserver.observe(refs.container);
  }
  const handleWindowResize = () => resize();
  window.addEventListener('resize', handleWindowResize);

  const handleContextLost = (ev) => {
    ev.preventDefault();
    setError('WebGL 渲染上下文已丢失，请点击重试恢复视图', () => {
      if (!disposed) resize();
    });
  };
  const handleContextRestored = () => {
    hideOverlay();
    resize();
  };
  canvas.addEventListener('webglcontextlost', handleContextLost);
  canvas.addEventListener('webglcontextrestored', handleContextRestored);

  // --- 相机对焦与复位 ---
  function fitSceneHelpersToRadius(radius) {
    const r = Math.max(radius, 0.5);
    camera.near = Math.max(0.02, r * 0.015);
    camera.far = Math.max(120, r * 40);
    camera.updateProjectionMatrix();

    controls.minDistance = Math.max(0.4, r * 0.55);
    controls.maxDistance = Math.max(15, r * 9);

    const shadowExtent = Math.max(6, r * 1.6);
    keyLight.position.set(r * 2.6, r * 3.8, r * 2.8);
    keyLight.shadow.camera.left = -shadowExtent;
    keyLight.shadow.camera.right = shadowExtent;
    keyLight.shadow.camera.top = shadowExtent;
    keyLight.shadow.camera.bottom = -shadowExtent;
    keyLight.shadow.camera.near = Math.max(0.5, r * 0.2);
    keyLight.shadow.camera.far = Math.max(30, r * 12);
    keyLight.shadow.camera.updateProjectionMatrix();

    fillLight.position.set(-r * 2.8, r * 1.6, r * 2.8);
    rimLight.position.set(-r * 2.2, r * 2.6, -r * 3.4);

    if (scene.fog) {
      scene.fog.near = Math.max(12, r * 4.5);
      scene.fog.far = Math.max(48, r * 14);
    }

    const gridScale = Math.max(0.5, r / 4.2);
    gridGroup.scale.set(gridScale, 1, gridScale);
  }

  function resetCamera() {
    if (disposed) return;
    const fovRad = THREE.MathUtils.degToRad(camera.fov);
    const aspect = camera.aspect > 0 ? camera.aspect : 1.5;
    const hFov = 2 * Math.atan(Math.tan(fovRad / 2) * Math.min(aspect, 1.35));
    const effectiveHalfFov = Math.min(fovRad, hFov) / 2;
    const distance = (modelRadius / Math.max(0.15, Math.sin(effectiveHalfFov))) * 1.12;

    const cosEl = Math.cos(DEFAULT_ELEVATION_RAD);
    const offset = new THREE.Vector3(
      distance * cosEl * Math.sin(DEFAULT_AZIMUTH_RAD),
      distance * Math.sin(DEFAULT_ELEVATION_RAD),
      distance * cosEl * Math.cos(DEFAULT_AZIMUTH_RAD)
    );

    controls.target.copy(modelCenter);
    camera.position.copy(modelCenter).add(offset);
    camera.lookAt(modelCenter);
    controls.update();
  }

  // --- 材质样式与线框控制 ---
  function applyWireframeToModel(root, enabled) {
    if (!root) return;
    root.traverse((obj) => {
      if (!obj.isMesh || (obj.userData && obj.userData.__isArmorEdge)) return;
      forEachMaterial(obj.material, (mat) => {
        if (!mat.userData) mat.userData = {};
        if (mat.userData.__origWireframe === undefined) {
          mat.userData.__origWireframe = Boolean(mat.wireframe);
        }
        mat.wireframe = enabled ? true : mat.userData.__origWireframe;
        mat.needsUpdate = true;
      });
    });
  }

  function removeArmorEdges(mesh) {
    const toRemove = [];
    for (const child of mesh.children) {
      if (child.userData && child.userData.__isArmorEdge) {
        toRemove.push(child);
      }
    }
    for (const edgeObj of toRemove) {
      mesh.remove(edgeObj);
      if (edgeObj.geometry) edgeObj.geometry.dispose();
      if (edgeObj.material) disposeMaterial(edgeObj.material);
    }
  }

  function setModeStyle(mode) {
    if (disposed) return;
    const normalized = mode === 'armor' || mode === 'wreck' ? mode : 'intact';
    currentMode = normalized;

    // 按模式独立调节曝光、环境反射强度与三点布光，保持自然车库 PBR 饱和度（不冲淡深色，装甲白膜不过曝）
    if (normalized === 'armor') {
      renderer.toneMappingExposure = 1.0;
      if ('environmentIntensity' in scene) scene.environmentIntensity = 0.55;
      hemiLight.intensity = 0.85;
      ambientLight.intensity = 0.22;
      keyLight.intensity = 1.6;
      fillLight.intensity = 0.95;
      rimLight.color.setHex(0xe2e8f0);
      rimLight.intensity = 0.85;
    } else if (normalized === 'wreck') {
      renderer.toneMappingExposure = 1.15;
      if ('environmentIntensity' in scene) scene.environmentIntensity = 0.75;
      hemiLight.intensity = 0.82;
      ambientLight.intensity = 0.14;
      keyLight.intensity = 2.05;
      fillLight.intensity = 1.0;
      rimLight.color.setHex(0xfbbf24);
      rimLight.intensity = 0.95;
    } else {
      renderer.toneMappingExposure = 1.0;
      if ('environmentIntensity' in scene) scene.environmentIntensity = 0.65;
      hemiLight.intensity = 0.72;
      ambientLight.intensity = 0.1;
      keyLight.intensity = 1.85;
      fillLight.intensity = 0.85;
      rimLight.color.setHex(0xfef3c7);
      rimLight.intensity = 0.8;
    }

    if (!currentModel) return;

    currentModel.traverse((obj) => {
      if (!obj.isMesh || (obj.userData && obj.userData.__isArmorEdge)) return;
      if (!obj.userData) obj.userData = {};

      if (obj.userData.__origMaterial === undefined) {
        obj.userData.__origMaterial = obj.material;
      }

      if (normalized === 'armor') {
        if (!obj.userData.__armorMaterial) {
          if (isCollisionProxyObject(obj)) {
            obj.userData.__armorMaterial = new THREE.MeshStandardMaterial({
              color: ARMOR_PROXY_HEX,
              roughness: 0.45,
              metalness: 0.1,
              transparent: true,
              opacity: 0.28,
              depthWrite: false,
            });
          } else {
            obj.userData.__armorMaterial = new THREE.MeshStandardMaterial({
              color: ARMOR_WHITE_HEX,
              roughness: 0.62,
              metalness: 0.08,
              polygonOffset: true,
              polygonOffsetFactor: 1,
              polygonOffsetUnits: 1,
            });
          }
        }
        obj.material = obj.userData.__armorMaterial;

        const hasEdge = obj.children.some((c) => c.userData && c.userData.__isArmorEdge);
        if (!hasEdge && obj.geometry && !isCollisionProxyObject(obj)) {
          try {
            const edgesGeom = new THREE.EdgesGeometry(obj.geometry, 24);
            const edgesMat = new THREE.LineBasicMaterial({
              color: ARMOR_EDGE_HEX,
              transparent: true,
              opacity: 0.68,
            });
            const edgeLines = new THREE.LineSegments(edgesGeom, edgesMat);
            edgeLines.userData.__isArmorEdge = true;
            edgeLines.raycast = () => {};
            obj.add(edgeLines);
          } catch {
            // 跳过无效几何体的轮廓提取
          }
        }
      } else {
        removeArmorEdges(obj);
        if (obj.userData.__origMaterial) {
          obj.material = obj.userData.__origMaterial;
        }
      }
    });

    applyWireframeToModel(currentModel, wireframeEnabled);
  }

  function setWireframe(on) {
    if (disposed) return wireframeEnabled;
    wireframeEnabled = on === undefined ? !wireframeEnabled : Boolean(on);
    applyWireframeToModel(currentModel, wireframeEnabled);
    syncToggleButtonState(refs.wireframeBtn, wireframeEnabled);
    return wireframeEnabled;
  }

  function setAutoRotate(on) {
    if (disposed) return autoRotateEnabled;
    autoRotateEnabled = on === undefined ? !autoRotateEnabled : Boolean(on);
    controls.autoRotate = autoRotateEnabled;
    syncToggleButtonState(refs.autoRotateBtn, autoRotateEnabled);
    return autoRotateEnabled;
  }

  function setGridVisible(on) {
    if (disposed) return gridVisible;
    gridVisible = on === undefined ? !gridVisible : Boolean(on);
    gridGroup.visible = gridVisible;
    syncToggleButtonState(refs.gridBtn, gridVisible);
    return gridVisible;
  }

  // --- GLB 模型加载与居中 ---
  function loadGlb(url, meta = {}) {
    if (disposed) return Promise.resolve(null);
    if (!url) {
      setError('未提供有效的 3D 预览地址');
      return Promise.resolve(null);
    }

    const token = ++currentLoadToken;
    const mode = meta.mode || currentMode;
    setLoading(meta.loadingText || '正在加载 3D 预览模型...');

    return new Promise((resolve) => {
      loader.load(
        url,
        (gltf) => {
          if (disposed || token !== currentLoadToken) {
            if (gltf && gltf.scene) disposeObject3D(gltf.scene);
            resolve(null);
            return;
          }

          const loadedRoot = gltf.scene || (gltf.scenes && gltf.scenes[0]);
          if (!loadedRoot) {
            setError('GLB 文件不包含可渲染的场景节点', () => loadGlb(url, meta));
            resolve(null);
            return;
          }

          // 销毁旧模型并释放 GPU 资源
          if (currentModel) {
            scene.remove(currentModel);
            disposeObject3D(currentModel);
            currentModel = null;
          }

          // 准备网格默认材质与投影属性
          loadedRoot.traverse((obj) => {
            if (!obj.isMesh) return;
            if (!obj.material) {
              obj.material = new THREE.MeshStandardMaterial({
                color: 0x8b867d,
                roughness: 0.65,
                metalness: 0.25,
              });
            }
            const proxy = isCollisionProxyObject(obj);
            let isOpaque = !proxy;
            forEachMaterial(obj.material, (mat) => {
              if (mat.userData?.s7thAdditive) {
                mat.blending = THREE.AdditiveBlending;
                mat.depthWrite = false;
                isOpaque = false;
              }
              if (mat.transparent && mat.opacity < 0.98) {
                isOpaque = false;
              }
            });
            obj.castShadow = isOpaque;
            obj.receiveShadow = isOpaque;
          });

          // 归一化居中并落到机库地面 y = 0
          loadedRoot.updateMatrixWorld(true);
          const rawBox = new THREE.Box3().setFromObject(loadedRoot);
          if (rawBox.isEmpty()) {
            disposeObject3D(loadedRoot);
            setError('预览模型几何包围盒为空，可能无可导出网格', () => loadGlb(url, meta));
            resolve(null);
            return;
          }

          const rawCenter = rawBox.getCenter(new THREE.Vector3());
          loadedRoot.position.x -= rawCenter.x;
          loadedRoot.position.z -= rawCenter.z;
          loadedRoot.position.y -= rawBox.min.y;
          loadedRoot.updateMatrixWorld(true);

          const alignedBox = new THREE.Box3().setFromObject(loadedRoot);
          const sphere = alignedBox.getBoundingSphere(new THREE.Sphere());

          modelCenter.copy(sphere.center);
          modelRadius = Math.max(sphere.radius, 0.5);

          currentModel = loadedRoot;
          scene.add(currentModel);

          if (refs.badge && meta.badgeText) {
            uiText(refs.badge, meta.badgeText);
          }

          setModeStyle(mode);
          resize();
          fitSceneHelpersToRadius(modelRadius);
          resetCamera();
          hideOverlay();

          const stats = computeModelStats(currentModel);
          resolve({ stats, boundingBox: alignedBox });
        },
        (progressEvent) => {
          if (disposed || token !== currentLoadToken) return;
          if (progressEvent && progressEvent.lengthComputable && progressEvent.total > 0) {
            const pct = Math.min(100, Math.round((progressEvent.loaded / progressEvent.total) * 100));
            if (refs.status) {
              uiText(refs.status, `正在加载 3D 预览模型 (${pct}%)...`);
            }
          }
        },
        (err) => {
          if (disposed || token !== currentLoadToken) {
            resolve(null);
            return;
          }
          const detail = err && err.message ? `：${err.message}` : '';
          setError(`3D 预览模型加载失败${detail}`, () => loadGlb(url, meta));
          resolve(null);
        }
      );
    });
  }

  // --- 可选工具栏按钮直连（若调用方显式开启 bindToolbar） ---
  const onResetBtnClick = () => resetCamera();
  const onWireframeBtnClick = () => setWireframe();
  const onAutoRotateBtnClick = () => setAutoRotate();
  const onGridBtnClick = () => setGridVisible();

  if (uiRefs && uiRefs.bindToolbar) {
    if (refs.resetBtn) refs.resetBtn.addEventListener('click', onResetBtnClick);
    if (refs.wireframeBtn) refs.wireframeBtn.addEventListener('click', onWireframeBtnClick);
    if (refs.autoRotateBtn) refs.autoRotateBtn.addEventListener('click', onAutoRotateBtnClick);
    if (refs.gridBtn) refs.gridBtn.addEventListener('click', onGridBtnClick);
  }

  syncToggleButtonState(refs.wireframeBtn, wireframeEnabled);
  syncToggleButtonState(refs.autoRotateBtn, autoRotateEnabled);
  syncToggleButtonState(refs.gridBtn, gridVisible);

  // --- 渲染循环 ---
  function animate() {
    if (disposed) return;
    rafId = window.requestAnimationFrame(animate);
    if (canvas.width === 0 || canvas.height === 0) return;
    controls.update();
    renderer.render(scene, camera);
  }

  resize();
  rafId = window.requestAnimationFrame(animate);

  // --- 完整销毁 ---
  function dispose() {
    if (disposed) return;
    disposed = true;
    currentLoadToken += 1;

    if (rafId) {
      window.cancelAnimationFrame(rafId);
      rafId = 0;
    }
    if (resizeObserver) {
      resizeObserver.disconnect();
      resizeObserver = null;
    }
    window.removeEventListener('resize', handleWindowResize);
    canvas.removeEventListener('webglcontextlost', handleContextLost);
    canvas.removeEventListener('webglcontextrestored', handleContextRestored);

    if (refs.retryBtn) refs.retryBtn.removeEventListener('click', handleRetryClick);
    if (uiRefs && uiRefs.bindToolbar) {
      if (refs.resetBtn) refs.resetBtn.removeEventListener('click', onResetBtnClick);
      if (refs.wireframeBtn) refs.wireframeBtn.removeEventListener('click', onWireframeBtnClick);
      if (refs.autoRotateBtn) refs.autoRotateBtn.removeEventListener('click', onAutoRotateBtnClick);
      if (refs.gridBtn) refs.gridBtn.removeEventListener('click', onGridBtnClick);
    }

    if (currentModel) {
      scene.remove(currentModel);
      disposeObject3D(currentModel);
      currentModel = null;
    }
    scene.remove(gridGroup);
    disposeObject3D(gridGroup);

    if (envRT) {
      scene.environment = null;
      envRT.dispose();
    }
    controls.dispose();
    renderer.dispose();
  }

  function createFallbackController() {
    return {
      loadGlb: () => Promise.resolve(null),
      setLoading,
      setError,
      setModeStyle: () => {},
      resetCamera: () => {},
      setWireframe: () => false,
      setAutoRotate: () => false,
      setGridVisible: () => false,
      resize: () => {},
      dispose: () => {
        disposed = true;
        if (refs.retryBtn) refs.retryBtn.removeEventListener('click', handleRetryClick);
      },
    };
  }

  return {
    loadGlb,
    setLoading,
    setError,
    setModeStyle,
    resetCamera,
    setWireframe,
    setAutoRotate,
    setGridVisible,
    resize,
    dispose,
  };
}
