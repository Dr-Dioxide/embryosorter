import { detectOrganisms, imageToImageData } from "./infer.js";

const KEEP_COLOR = "#22C55E";
const SKIP_COLOR = "#EF4444";
const NEW_COLOR = "#3B82F6";

const els = {
  loadBtn: document.getElementById("loadBtn"),
  fileInput: document.getElementById("fileInput"),
  fileInfo: document.getElementById("fileInfo"),
  diam: document.getElementById("diam"),
  diamVal: document.getElementById("diamVal"),
  prob: document.getElementById("prob"),
  probVal: document.getElementById("probVal"),
  pad: document.getElementById("pad"),
  padVal: document.getElementById("padVal"),
  detectBtn: document.getElementById("detectBtn"),
  dropHint: document.getElementById("dropHint"),
  canvas: document.getElementById("mainCanvas"),
  list: document.getElementById("list"),
  selectAllBtn: document.getElementById("selectAllBtn"),
  deselectAllBtn: document.getElementById("deselectAllBtn"),
  drawBtn: document.getElementById("drawBtn"),
  saveBtn: document.getElementById("saveBtn"),
  statusText: document.getElementById("statusText"),
  countText: document.getElementById("countText"),
};

const state = {
  img: null,
  imageData: null,
  boxes: [], // {id, x1,y1,x2,y2, area, keep, isNew}
  nextId: 1,
  scale: 1,
  offsetX: 0,
  offsetY: 0,
  drawMode: false,
  dragStart: null,
};

function setStatus(s) { els.statusText.textContent = s; }

els.diam.oninput = () => (els.diamVal.textContent = els.diam.value);
els.prob.oninput = () => (els.probVal.textContent = parseFloat(els.prob.value).toFixed(2));
els.pad.oninput = () => (els.padVal.textContent = els.pad.value);

els.loadBtn.onclick = () => els.fileInput.click();
els.fileInput.onchange = async () => {
  const file = els.fileInput.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    state.img = img;
    state.imageData = imageToImageData(img);
    els.fileInfo.textContent = `${file.name}\n(${img.naturalWidth}x${img.naturalHeight}px)`;
    els.dropHint.classList.add("hidden");
    els.canvas.classList.remove("hidden");
    state.boxes = [];
    state.nextId = 1;
    renderList();
    render();
    els.detectBtn.disabled = false;
    setStatus(`Loaded: ${file.name}`);
    URL.revokeObjectURL(url);
  };
  img.src = url;
};

els.detectBtn.onclick = async () => {
  if (!state.imageData) return;
  els.detectBtn.disabled = true;
  const origText = els.detectBtn.textContent;
  els.detectBtn.textContent = "Running…";
  try {
    const result = await detectOrganisms(state.imageData, {
      diameter: parseFloat(els.diam.value),
      cellprobThreshold: parseFloat(els.prob.value),
      flowThreshold: 0.4,
      onStatus: setStatus,
    });
    state.boxes = result.boxes.map((b) => ({ ...b, keep: true, isNew: false }));
    state.nextId = Math.max(1, ...state.boxes.map((b) => b.id + 1));
    renderList();
    render();
    setStatus(`Detection complete: ${state.boxes.length} organism(s) found.`);
  } catch (e) {
    console.error(e);
    setStatus("Error: " + e.message);
    alert("Detection failed: " + e.message);
  } finally {
    els.detectBtn.disabled = false;
    els.detectBtn.textContent = origText;
  }
};

// ---- canvas rendering ----
function render() {
  if (!state.img) return;
  const canvas = els.canvas;
  const wrap = canvas.parentElement;
  const maxW = wrap.clientWidth - 8, maxH = wrap.clientHeight - 8;
  const W = state.img.naturalWidth, H = state.img.naturalHeight;
  const scale = Math.min(maxW / W, maxH / H, 1) || 1;
  canvas.width = Math.round(W * scale);
  canvas.height = Math.round(H * scale);
  state.scale = scale;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(state.img, 0, 0, canvas.width, canvas.height);
  for (const b of state.boxes) {
    const color = b.isNew ? NEW_COLOR : b.keep ? KEEP_COLOR : SKIP_COLOR;
    const x1 = b.x1 * scale, y1 = b.y1 * scale, x2 = b.x2 * scale, y2 = b.y2 * scale;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.fillStyle = color;
    ctx.fillRect(x1, y1, 22, 15);
    ctx.fillStyle = "white";
    ctx.font = "11px sans-serif";
    ctx.fillText(String(b.id), x1 + 3, y1 + 11);
  }
}
window.addEventListener("resize", render);

// ---- draw-missed-organism tool ----
els.drawBtn.onclick = () => {
  state.drawMode = !state.drawMode;
  els.drawBtn.textContent = state.drawMode ? "✓ Done Adding Missed" : "✏ Draw Missed Organism";
  els.drawBtn.style.background = state.drawMode ? "var(--green)" : "var(--blue)";
  els.canvas.style.cursor = state.drawMode ? "crosshair" : "default";
};

els.canvas.addEventListener("mousedown", (e) => {
  if (!state.drawMode) return;
  const rect = els.canvas.getBoundingClientRect();
  state.dragStart = [e.clientX - rect.left, e.clientY - rect.top];
});
els.canvas.addEventListener("mousemove", (e) => {
  if (!state.drawMode || !state.dragStart) return;
  const rect = els.canvas.getBoundingClientRect();
  const cur = [e.clientX - rect.left, e.clientY - rect.top];
  render();
  const ctx = els.canvas.getContext("2d");
  ctx.strokeStyle = NEW_COLOR;
  ctx.setLineDash([5, 3]);
  ctx.lineWidth = 2;
  ctx.strokeRect(state.dragStart[0], state.dragStart[1], cur[0] - state.dragStart[0], cur[1] - state.dragStart[1]);
  ctx.setLineDash([]);
});
els.canvas.addEventListener("mouseup", (e) => {
  if (!state.drawMode || !state.dragStart) return;
  const rect = els.canvas.getBoundingClientRect();
  const cur = [e.clientX - rect.left, e.clientY - rect.top];
  const [sx, sy] = state.dragStart;
  state.dragStart = null;
  const s = state.scale;
  const x1 = Math.max(0, Math.round(Math.min(sx, cur[0]) / s));
  const y1 = Math.max(0, Math.round(Math.min(sy, cur[1]) / s));
  const x2 = Math.min(state.img.naturalWidth - 1, Math.round(Math.max(sx, cur[0]) / s));
  const y2 = Math.min(state.img.naturalHeight - 1, Math.round(Math.max(sy, cur[1]) / s));
  if (x2 - x1 < 8 || y2 - y1 < 8) { render(); return; }
  const id = state.nextId++;
  state.boxes.push({ id, x1, y1, x2, y2, area: (x2 - x1) * (y2 - y1), keep: true, isNew: true });
  renderList();
  render();
});

// ---- organism list ----
function cropThumbnail(b, size = 54) {
  const pad = 4;
  const x1 = Math.max(0, b.x1 - pad), y1 = Math.max(0, b.y1 - pad);
  const x2 = Math.min(state.img.naturalWidth, b.x2 + pad), y2 = Math.min(state.img.naturalHeight, b.y2 + pad);
  const c = document.createElement("canvas");
  c.width = size; c.height = size;
  const ctx = c.getContext("2d");
  ctx.drawImage(state.img, x1, y1, x2 - x1, y2 - y1, 0, 0, size, size);
  return c.toDataURL();
}

function renderList() {
  els.list.innerHTML = "";
  const sorted = [...state.boxes].sort((a, b) => a.id - b.id);
  for (const b of sorted) {
    const row = document.createElement("div");
    row.className = "org-row";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = b.keep;
    cb.onchange = () => { b.keep = cb.checked; render(); };
    row.appendChild(cb);

    const img = document.createElement("img");
    img.src = cropThumbnail(b);
    row.appendChild(img);

    const lbl = document.createElement("div");
    lbl.className = "lbl";
    lbl.textContent = `#${b.id}${b.isNew ? " [added]" : ""}`;
    row.appendChild(lbl);

    const del = document.createElement("button");
    del.className = "del";
    del.textContent = "✕";
    del.onclick = () => {
      state.boxes = state.boxes.filter((x) => x.id !== b.id);
      renderList();
      render();
    };
    row.appendChild(del);

    els.list.appendChild(row);
  }
  els.countText.textContent = `${state.boxes.length} detected`;
}

els.selectAllBtn.onclick = () => { state.boxes.forEach((b) => (b.keep = true)); renderList(); render(); };
els.deselectAllBtn.onclick = () => { state.boxes.forEach((b) => (b.keep = false)); renderList(); render(); };

// ---- save selected as zip ----
els.saveBtn.onclick = async () => {
  const keep = state.boxes.filter((b) => b.keep);
  if (keep.length === 0) {
    alert("No organisms checked. Nothing to save.");
    return;
  }
  setStatus("Building zip file…");
  const zip = new JSZip();
  const padding = parseInt(els.pad.value, 10);
  const W = state.img.naturalWidth, H = state.img.naturalHeight;
  for (const b of keep) {
    const x1 = Math.max(0, b.x1 - padding), y1 = Math.max(0, b.y1 - padding);
    const x2 = Math.min(W, b.x2 + padding), y2 = Math.min(H, b.y2 + padding);
    const c = document.createElement("canvas");
    c.width = x2 - x1; c.height = y2 - y1;
    c.getContext("2d").drawImage(state.img, x1, y1, x2 - x1, y2 - y1, 0, 0, c.width, c.height);
    const blob = await new Promise((resolve) => c.toBlob(resolve, "image/jpeg", 0.95));
    zip.file(`organism_${String(b.id).padStart(4, "0")}.jpg`, blob);
  }
  const zipBlob = await zip.generateAsync({ type: "blob" });
  const url = URL.createObjectURL(zipBlob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "embryosorter_crops.zip";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  setStatus(`Saved ${keep.length} crop(s) to embryosorter_crops.zip`);
};
