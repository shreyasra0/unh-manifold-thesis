import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// ============================================================
// DATA LOADING
// ============================================================
let DATA;
async function loadData() {
  const res = await fetch('data.json');
  DATA = await res.json();
  init();
}

// ============================================================
// THREE.JS SCENE
// ============================================================
let scene, camera, renderer, controls;
let pointCloud, matchSpheres = [], currentSphere;
let raycaster, pointer;
let hoveredIndex = -1;
let colorMode = 'fwd63';

function init() {
  const wrap = document.getElementById('canvas-wrap');
  const canvas = document.getElementById('scene');
  const w = wrap.clientWidth;
  const h = wrap.clientHeight;

  // Scene
  scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x0a0b0f, 0.025);

  // Camera
  camera = new THREE.PerspectiveCamera(50, w / h, 0.1, 500);
  camera.position.set(20, 15, 25);

  // Renderer
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setSize(w, h);
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setClearColor(0x0a0b0f);

  // Controls
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.05;
  controls.rotateSpeed = 0.5;
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.3;

  // Lighting
  const ambient = new THREE.AmbientLight(0xffffff, 0.6);
  scene.add(ambient);
  const directional = new THREE.DirectionalLight(0xffffff, 0.4);
  directional.position.set(10, 20, 10);
  scene.add(directional);

  // Subtle grid
  const gridHelper = new THREE.GridHelper(60, 60, 0x252830, 0x181b22);
  gridHelper.position.y = -15;
  scene.add(gridHelper);

  // Raycaster
  raycaster = new THREE.Raycaster();
  raycaster.params.Points.threshold = 0.4;
  pointer = new THREE.Vector2();

  // Build point cloud
  createPointCloud();
  createMatchMarkers();
  createConnectionLines();

  // Populate panels
  populateRegimeGrid();
  populateTDA();
  populateMatchList();
  populateOutcomes();
  populateComparison();

  // Events
  canvas.addEventListener('pointermove', onPointerMove);
  canvas.addEventListener('click', onPointerClick);
  window.addEventListener('resize', onResize);

  // Color mode buttons
  document.querySelectorAll('.ctrl-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.ctrl-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      colorMode = btn.dataset.color;
      updateColors();
      updateLegend();
    });
  });

  // Step interactivity
  document.querySelectorAll('.step').forEach(step => {
    step.addEventListener('click', () => {
      document.querySelectorAll('.step').forEach(s => s.classList.remove('active'));
      step.classList.add('active');
    });
  });

  animate();
}

// ============================================================
// POINT CLOUD
// ============================================================
function getColor(point) {
  let val, min, max;
  if (colorMode === 'fwd63') {
    val = point.fwd63 ?? 0; min = -40; max = 40;
  } else if (colorMode === 'fwd21') {
    val = point.fwd21 ?? 0; min = -30; max = 30;
  } else if (colorMode === 'dist') {
    val = point.dist; min = 0; max = 0.5;
    // Invert: close = green, far = red
    const t = Math.max(0, Math.min(1, (val - min) / (max - min)));
    return new THREE.Color().setHSL(0.35 * (1 - t), 0.7, 0.5);
  } else if (colorMode === 'vix') {
    val = point.vix; min = 10; max = 45;
    const t = Math.max(0, Math.min(1, (val - min) / (max - min)));
    return new THREE.Color().setHSL(0.35 * (1 - t), 0.7, 0.5);
  }
  const t = Math.max(0, Math.min(1, (val - min) / (max - min)));
  // Red (0) -> Gray (0.5) -> Green (1)
  if (t < 0.5) {
    const s = t * 2;
    return new THREE.Color(1 - s * 0.5, 0.27 + s * 0.2, 0.27 + s * 0.15);
  } else {
    const s = (t - 0.5) * 2;
    return new THREE.Color(0.5 - s * 0.37, 0.47 + s * 0.3, 0.42 - s * 0.15);
  }
}

function createPointCloud() {
  const points = DATA.points;
  const geometry = new THREE.BufferGeometry();
  const positions = new Float32Array(points.length * 3);
  const colors = new Float32Array(points.length * 3);
  const sizes = new Float32Array(points.length);

  // Compute bounds and scale to fill view
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (const p of points) {
    minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
    minZ = Math.min(minZ, p.z); maxZ = Math.max(maxZ, p.z);
  }
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2, cz = (minZ + maxZ) / 2;
  const range = Math.max(maxX - minX, maxY - minY, maxZ - minZ);
  const SCALE = 30 / range; // Normalize to ~30 unit spread

  for (let i = 0; i < points.length; i++) {
    positions[i * 3] = (points[i].x - cx) * SCALE;
    positions[i * 3 + 1] = (points[i].y - cy) * SCALE;
    positions[i * 3 + 2] = (points[i].z - cz) * SCALE;

    const color = getColor(points[i]);
    colors[i * 3] = color.r;
    colors[i * 3 + 1] = color.g;
    colors[i * 3 + 2] = color.b;

    sizes[i] = points[i].isCurrent ? 8 : (points[i].isMatch ? 5 : 2);
  }

  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.setAttribute('size', new THREE.BufferAttribute(sizes, 1));

  const material = new THREE.ShaderMaterial({
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    vertexShader: `
      attribute float size;
      varying vec3 vColor;
      varying float vSize;
      void main() {
        vColor = color;
        vSize = size;
        vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = size * (200.0 / -mvPosition.z);
        gl_Position = projectionMatrix * mvPosition;
      }
    `,
    fragmentShader: `
      varying vec3 vColor;
      varying float vSize;
      void main() {
        float d = length(gl_PointCoord - vec2(0.5));
        if (d > 0.5) discard;
        float alpha = vSize > 3.0 ? 0.95 : 0.45;
        float edge = smoothstep(0.5, 0.35, d);
        gl_FragColor = vec4(vColor, alpha * edge);
      }
    `
  });

  pointCloud = new THREE.Points(geometry, material);
  scene.add(pointCloud);
}

function updateColors() {
  const points = DATA.points;
  const colors = pointCloud.geometry.attributes.color.array;
  for (let i = 0; i < points.length; i++) {
    const color = getColor(points[i]);
    colors[i * 3] = color.r;
    colors[i * 3 + 1] = color.g;
    colors[i * 3 + 2] = color.b;
  }
  pointCloud.geometry.attributes.color.needsUpdate = true;
}

// ============================================================
// MATCH MARKERS + CURRENT
// ============================================================
function scalePos(p) {
  // Must match the scaling in createPointCloud
  const points = DATA.points;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (const pt of points) {
    minX = Math.min(minX, pt.x); maxX = Math.max(maxX, pt.x);
    minY = Math.min(minY, pt.y); maxY = Math.max(maxY, pt.y);
    minZ = Math.min(minZ, pt.z); maxZ = Math.max(maxZ, pt.z);
  }
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2, cz = (minZ + maxZ) / 2;
  const range = Math.max(maxX - minX, maxY - minY, maxZ - minZ);
  const SCALE = 30 / range;
  return new THREE.Vector3((p.x - cx) * SCALE, (p.y - cy) * SCALE, (p.z - cz) * SCALE);
}

function createMatchMarkers() {
  const points = DATA.points;
  const ringGeo = new THREE.RingGeometry(0.5, 0.7, 32);
  const matchMat = new THREE.MeshBasicMaterial({
    color: 0x6ee7b7, side: THREE.DoubleSide, transparent: true, opacity: 0.7
  });

  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const pos = scalePos(p);
    if (p.isMatch) {
      const ring = new THREE.Mesh(ringGeo, matchMat);
      ring.position.copy(pos);
      ring.lookAt(camera.position);
      ring.userData = { index: i };
      scene.add(ring);
      matchSpheres.push(ring);
    }
    if (p.isCurrent) {
      const diaGeo = new THREE.OctahedronGeometry(0.6, 0);
      const diaMat = new THREE.MeshBasicMaterial({
        color: 0xfbbf24, transparent: true, opacity: 0.9, wireframe: false
      });
      currentSphere = new THREE.Mesh(diaGeo, diaMat);
      currentSphere.position.copy(pos);
      scene.add(currentSphere);

      const glowGeo = new THREE.RingGeometry(0.8, 1.2, 32);
      const glowMat = new THREE.MeshBasicMaterial({
        color: 0xfbbf24, side: THREE.DoubleSide, transparent: true, opacity: 0.3
      });
      const glow = new THREE.Mesh(glowGeo, glowMat);
      glow.position.copy(pos);
      scene.add(glow);
    }
  }
}

function createConnectionLines() {
  const points = DATA.points;
  const currentPt = points.find(p => p.isCurrent);
  if (!currentPt) return;

  const lineMat = new THREE.LineBasicMaterial({
    color: 0x6ee7b7, transparent: true, opacity: 0.15
  });

  const cPos = scalePos(currentPt);
  for (const p of points) {
    if (p.isMatch) {
      const mPos = scalePos(p);
      const geometry = new THREE.BufferGeometry().setFromPoints([cPos, mPos]);
      const line = new THREE.Line(geometry, lineMat);
      scene.add(line);
    }
  }
}

// ============================================================
// INTERACTION
// ============================================================
function onPointerMove(e) {
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(pointer, camera);
  const intersects = raycaster.intersectObject(pointCloud);

  const tooltip = document.getElementById('tooltip');

  if (intersects.length > 0) {
    const idx = intersects[0].index;
    if (idx !== hoveredIndex) {
      hoveredIndex = idx;
      const p = DATA.points[idx];
      
      document.getElementById('tt-date').textContent = p.date;
      document.getElementById('tt-price').textContent = `UNH $${p.price}`;
      document.getElementById('tt-fwd21').textContent = p.fwd21 != null ? `${p.fwd21 > 0 ? '+' : ''}${p.fwd21}%` : 'N/A';
      document.getElementById('tt-fwd63').textContent = p.fwd63 != null ? `${p.fwd63 > 0 ? '+' : ''}${p.fwd63}%` : 'N/A';
      document.getElementById('tt-vix').textContent = p.vix;
      document.getElementById('tt-rsi').textContent = p.rsi;
      document.getElementById('tt-trend').textContent = `${p.trend > 0 ? '+' : ''}${p.trend}%`;
      document.getElementById('tt-pe').textContent = p.pe_h1 != null ? p.pe_h1.toFixed(3) : 'N/A';
      document.getElementById('tt-l2').textContent = p.l2_h1 != null ? p.l2_h1.toFixed(5) : 'N/A';
      document.getElementById('tt-total').textContent = p.total_h1 != null ? p.total_h1.toFixed(4) : 'N/A';
      document.getElementById('tt-betti').textContent = `${p.b0 ?? '?'} / ${p.b1 ?? '?'}`;

      // Color the returns
      const fwd21El = document.getElementById('tt-fwd21');
      const fwd63El = document.getElementById('tt-fwd63');
      fwd21El.style.color = p.fwd21 > 0 ? '#6ee7b7' : p.fwd21 < 0 ? '#f87171' : '#8b8f98';
      fwd63El.style.color = p.fwd63 > 0 ? '#6ee7b7' : p.fwd63 < 0 ? '#f87171' : '#8b8f98';

      const tag = document.getElementById('tt-tag');
      if (p.isCurrent) {
        tag.textContent = 'CURRENT REGIME';
        tag.style.color = '#fbbf24';
        tag.style.background = 'rgba(251, 191, 36, 0.12)';
        tag.style.display = 'block';
      } else if (p.isMatch) {
        tag.textContent = `MATCH #${p.matchRank}`;
        tag.style.color = '#6ee7b7';
        tag.style.background = 'rgba(110, 231, 183, 0.12)';
        tag.style.display = 'block';
      } else {
        tag.style.display = 'none';
      }
    }

    tooltip.style.display = 'block';
    tooltip.style.left = (e.clientX - renderer.domElement.getBoundingClientRect().left + 16) + 'px';
    tooltip.style.top = (e.clientY - renderer.domElement.getBoundingClientRect().top - 20) + 'px';
    
    // Keep tooltip in bounds
    const ttRect = tooltip.getBoundingClientRect();
    const wrapRect = document.getElementById('canvas-wrap').getBoundingClientRect();
    if (ttRect.right > wrapRect.right - 10) {
      tooltip.style.left = (e.clientX - renderer.domElement.getBoundingClientRect().left - ttRect.width - 16) + 'px';
    }
    if (ttRect.bottom > wrapRect.bottom - 10) {
      tooltip.style.top = (e.clientY - renderer.domElement.getBoundingClientRect().top - ttRect.height - 10) + 'px';
    }

    renderer.domElement.style.cursor = 'crosshair';
  } else {
    tooltip.style.display = 'none';
    hoveredIndex = -1;
    renderer.domElement.style.cursor = 'grab';
  }
}

function onPointerClick(e) {
  if (hoveredIndex >= 0) {
    const p = DATA.points[hoveredIndex];
    if (p.isMatch) {
      // Highlight in match list
      document.querySelectorAll('.match-item').forEach(el => el.classList.remove('highlight'));
      const item = document.querySelector(`.match-item[data-rank="${p.matchRank}"]`);
      if (item) {
        item.classList.add('highlight');
        item.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }
    // Fly camera toward point
    const flyPos = scalePos(p);
    controls.target.lerp(flyPos, 0.3);
  }
}

// ============================================================
// PANEL POPULATION
// ============================================================
function ordinal(n) {
  const v = Math.round(n);
  const s = ['th', 'st', 'nd', 'rd'];
  const m = v % 100;
  return v + (s[(m - 20) % 10] || s[m] || s[0]);
}

function populateRegimeGrid() {
  const grid = document.getElementById('regime-grid');
  const pctiles = DATA.currentPercentiles;
  const items = [
    { label: 'UNH Trend', key: 'unh_trend', danger: true },
    { label: '60d Volatility', key: 'unh_vol_60d', danger: true },
    { label: 'RSI (14d)', key: 'unh_rsi', danger: true },
    { label: 'SMA200 Distance', key: 'unh_sma200_dist', danger: true },
    { label: 'VIX Level', key: 'vix_level', danger: true },
    { label: 'VIX Change', key: 'vix_change_20d', danger: true },
    { label: 'NASDAQ Trend', key: 'nasdaq_trend', danger: true },
    { label: 'Peer Rel. Strength', key: 'unh_vs_horiz_peers', danger: false },
    { label: 'Peer Dispersion', key: 'horiz_dispersion', danger: false },
    { label: 'Vert. Rel. Strength', key: 'unh_vs_vert_chain', danger: true },
  ];

  grid.innerHTML = items.map(item => {
    const val = pctiles[item.key];
    const isExtreme = val <= 10 || val >= 90;
    const barColor = isExtreme ? (item.danger ? '#f87171' : '#fbbf24') : '#6ee7b7';
    return `
      <div class="regime-item">
        <div class="regime-item-label">${item.label}</div>
        <div class="regime-item-value" style="color: ${isExtreme ? barColor : '#e8eaed'}">${ordinal(val)} pctl</div>
        <div class="regime-item-bar">
          <div class="regime-item-bar-fill" style="width: ${val}%; background: ${barColor}"></div>
        </div>
      </div>
    `;
  }).join('');
}

function populateMatchList() {
  const list = document.getElementById('match-list');
  const matches = DATA.points.filter(p => p.isMatch).sort((a, b) => a.matchRank - b.matchRank);

  list.innerHTML = matches.map(m => {
    const ret = m.fwd63;
    const retStr = ret != null ? `${ret > 0 ? '+' : ''}${ret}%` : 'N/A';
    const retClass = ret > 0 ? 'positive' : 'negative';
    return `
      <div class="match-item" data-rank="${m.matchRank}" data-x="${m.x}" data-y="${m.y}" data-z="${m.z}">
        <span class="match-rank">#${m.matchRank}</span>
        <div class="match-info">
          <span class="match-date">${m.date}</span>
          <span class="match-price">$${m.price}</span>
        </div>
        <span class="match-return ${retClass}">${retStr}</span>
      </div>
    `;
  }).join('');

  // Click to fly
  list.querySelectorAll('.match-item').forEach(item => {
    item.addEventListener('click', () => {
      const p = { x: parseFloat(item.dataset.x), y: parseFloat(item.dataset.y), z: parseFloat(item.dataset.z) };
      const pos = scalePos(p);
      controls.target.copy(pos);
      document.querySelectorAll('.match-item').forEach(el => el.classList.remove('highlight'));
      item.classList.add('highlight');
    });
  });
}

function populateTDA() {
  const grid = document.getElementById('tda-grid');
  const pctiles = DATA.currentPercentiles;
  
  const items = [
    {
      label: 'Takens PE H1 (Entropy)',
      key: 'takens_pe_h1',
      desc: 'Persistent entropy of UNH delay-coordinate attractor loops. High = chaotic multi-scale dynamics.',
      color: '#60a5fa'
    },
    {
      label: 'Takens L2 H1 (Landscape)',
      key: 'takens_l2_h1',
      desc: 'L2 norm of the persistence landscape from Takens embedding. Spikes indicate structurally stressed attractor geometry.',
      color: '#f87171'
    },
    {
      label: 'Takens Total H1 (Persistence)',
      key: 'takens_total_h1',
      desc: 'Sum of all H1 barcode lifetimes. The UNH attractor has abnormally persistent feedback loops right now.',
      color: '#fbbf24'
    },
    {
      label: 'Correlation L2 H1',
      key: 'corr_l2_h1',
      desc: 'L2 norm from 10-stock cross-correlation Rips complex. Captures inter-stock topological stress.',
      color: '#a78bfa'
    }
  ];

  grid.innerHTML = items.map(item => {
    const val = pctiles[item.key] || 50;
    const isExtreme = val >= 90 || val <= 10;
    return `
      <div class="tda-item">
        <div class="tda-item-header">
          <span class="tda-item-label">${item.label}</span>
          <span class="tda-item-value" style="color: ${isExtreme ? item.color : '#e8eaed'}">${ordinal(val)} pctl</span>
        </div>
        <div class="tda-item-desc">${item.desc}</div>
        <div class="tda-item-bar">
          <div class="tda-item-bar-fill" style="width: ${val}%; background: ${item.color}"></div>
        </div>
      </div>
    `;
  }).join('');
}

function populateComparison() {
  const grid = document.getElementById('comparison-grid');
  const s = DATA.stats;
  
  const rows = [
    { label: '1M Mean', v1: s.v1_mean1m, v2: s.v2_mean1m, v3: s.v3_mean1m },
    { label: '1M WR', v1: s.v1_wr1m, v2: s.v2_wr1m, v3: s.v3_wr1m, pct: true },
    { label: '2M Mean', v1: s.v1_mean2m, v2: s.v2_mean2m, v3: s.v3_mean2m },
    { label: '2M WR', v1: s.v1_wr2m, v2: s.v2_wr2m, v3: s.v3_wr2m, pct: true },
    { label: '3M Mean', v1: s.v1_mean3m, v2: s.v2_mean3m, v3: s.v3_mean3m },
    { label: '3M WR', v1: s.v1_wr3m, v2: s.v2_wr3m, v3: s.v3_wr3m, pct: true },
  ];
  
  let html = `
    <span class="cmp-header"></span>
    <span class="cmp-header" style="text-align:right">V1</span>
    <span class="cmp-header" style="text-align:right">V2</span>
    <span class="cmp-header" style="text-align:right">V3</span>
  `;
  
  rows.forEach(r => {
    const fmt = (v) => r.pct ? `${v}%` : `${v > 0 ? '+' : ''}${v}%`;
    html += `
      <span class="cmp-label">${r.label}</span>
      <span class="cmp-val">${fmt(r.v1)}</span>
      <span class="cmp-val">${fmt(r.v2)}</span>
      <span class="cmp-val" style="color: #6ee7b7; font-weight: 600">${fmt(r.v3)}</span>
    `;
  });
  
  grid.innerHTML = html;
}

function populateOutcomes() {
  const grid = document.getElementById('outcome-grid');
  const s = DATA.stats;

  const outcomes = [
    { period: '1-Month', mean: s.v3_mean1m, winRate: s.v3_wr1m },
    { period: '2-Month', mean: s.v3_mean2m, winRate: s.v3_wr2m },
    { period: '3-Month', mean: s.v3_mean3m, winRate: s.v3_wr3m },
  ];

  grid.innerHTML = outcomes.map(o => {
    const isPos = o.mean > 0;
    const color = isPos ? '#6ee7b7' : '#f87171';
    return `
      <div class="outcome-card">
        <div class="outcome-period">${o.period}</div>
        <div class="outcome-return" style="color: ${color}">${o.mean > 0 ? '+' : ''}${o.mean}%</div>
        <div class="outcome-winrate">Win Rate: ${o.winRate}%</div>
        <div class="outcome-bar">
          <div class="outcome-bar-fill" style="width: ${o.winRate}%; background: ${color}"></div>
        </div>
      </div>
    `;
  }).join('');
}

function updateLegend() {
  const low = document.querySelector('.legend-low');
  const high = document.querySelector('.legend-high');
  const bar = document.querySelector('.legend-bar');
  
  if (colorMode === 'fwd63') {
    low.textContent = '-40%'; high.textContent = '+40%';
    bar.style.background = 'linear-gradient(90deg, #ef4444, #78716c, #22c55e)';
  } else if (colorMode === 'fwd21') {
    low.textContent = '-30%'; high.textContent = '+30%';
    bar.style.background = 'linear-gradient(90deg, #ef4444, #78716c, #22c55e)';
  } else if (colorMode === 'dist') {
    low.textContent = 'Close'; high.textContent = 'Far';
    bar.style.background = 'linear-gradient(90deg, #22c55e, #78716c, #ef4444)';
  } else if (colorMode === 'vix') {
    low.textContent = 'Low VIX'; high.textContent = 'High VIX';
    bar.style.background = 'linear-gradient(90deg, #22c55e, #78716c, #ef4444)';
  }
}

// ============================================================
// ANIMATION
// ============================================================
function onResize() {
  const wrap = document.getElementById('canvas-wrap');
  const w = wrap.clientWidth;
  const h = wrap.clientHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}

function animate() {
  requestAnimationFrame(animate);
  controls.update();

  // Pulse current marker
  if (currentSphere) {
    const t = performance.now() * 0.002;
    currentSphere.scale.setScalar(1 + Math.sin(t) * 0.15);
    currentSphere.rotation.y += 0.01;
  }

  // Make match rings face camera
  matchSpheres.forEach(ring => ring.lookAt(camera.position));

  renderer.render(scene, camera);
}

// ============================================================
// BOOT
// ============================================================
loadData();
