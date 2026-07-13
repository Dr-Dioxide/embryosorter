// Port of cellpose's dynamics.py flow-following + mask-building (the CPU/
// numpy code path): follow_flows(), get_masks_torch(), and
// remove_bad_flow_masks() (the flow-consistency filter that discards masks
// whose shape doesn't match what the network's flow field predicts).

function bilinearSample2Ch(dy, dx, w, h, y, x) {
  const y0 = Math.floor(y), x0 = Math.floor(x);
  const y1 = Math.min(y0 + 1, h - 1), x1 = Math.min(x0 + 1, w - 1);
  const y0c = Math.min(Math.max(y0, 0), h - 1), x0c = Math.min(Math.max(x0, 0), w - 1);
  const fy = y - y0, fx = x - x0;
  const i00 = y0c * w + x0c, i01 = y0c * w + x1, i10 = y1 * w + x0c, i11 = y1 * w + x1;
  const dy00 = dy[i00], dy01 = dy[i01], dy10 = dy[i10], dy11 = dy[i11];
  const dx00 = dx[i00], dx01 = dx[i01], dx10 = dx[i10], dx11 = dx[i11];
  const dyv = (dy00 * (1 - fx) + dy01 * fx) * (1 - fy) + (dy10 * (1 - fx) + dy11 * fx) * fy;
  const dxv = (dx00 * (1 - fx) + dx01 * fx) * (1 - fy) + (dx10 * (1 - fx) + dx11 * fx) * fy;
  return [dyv, dxv];
}

export function followFlows(dyPlane, dxPlane, cellprob, w, h, threshold, niter = 200) {
  const n = w * h;
  const dyM = new Float32Array(n);
  const dxM = new Float32Array(n);
  const ys = [];
  const xs = [];
  for (let i = 0; i < n; i++) {
    if (cellprob[i] > threshold) {
      dyM[i] = dyPlane[i] / 5;
      dxM[i] = dxPlane[i] / 5;
      ys.push(Math.floor(i / w));
      xs.push(i % w);
    }
  }
  const npts = ys.length;
  const py = Float32Array.from(ys);
  const px = Float32Array.from(xs);
  for (let t = 0; t < niter; t++) {
    for (let i = 0; i < npts; i++) {
      const [dyv, dxv] = bilinearSample2Ch(dyM, dxM, w, h, py[i], px[i]);
      py[i] = Math.min(Math.max(py[i] + dyv, 0), h - 1);
      px[i] = Math.min(Math.max(px[i] + dxv, 0), w - 1);
    }
  }
  return { origY: ys, origX: xs, finalY: py, finalX: px, npts };
}

function maxPool2D(plane, w, h, kernelSize) {
  const k0 = Math.floor(kernelSize / 2);
  const out = plane.slice();
  // horizontal pass
  const tmp = new (plane.constructor)(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = -Infinity;
      for (let d = -k0; d <= k0; d++) {
        const xx = x + d;
        if (xx >= 0 && xx < w) { const v = plane[y * w + xx]; if (v > m) m = v; }
      }
      tmp[y * w + x] = m;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = -Infinity;
      for (let d = -k0; d <= k0; d++) {
        const yy = y + d;
        if (yy >= 0 && yy < h) { const v = tmp[yy * w + x]; if (v > m) m = v; }
      }
      out[y * w + x] = m;
    }
  }
  return out;
}

export function getMasks(follow, w, h, maxSizeFraction = 0.4) {
  const rpad = 20;
  const shape0 = [h, w];
  const W2 = w + 2 * rpad;
  const H2 = h + 2 * rpad;

  const clampI = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
  const ptY = new Int32Array(follow.npts);
  const ptX = new Int32Array(follow.npts);
  for (let i = 0; i < follow.npts; i++) {
    ptY[i] = clampI(Math.round(follow.finalY[i]) + rpad, 0, H2 - 1);
    ptX[i] = clampI(Math.round(follow.finalX[i]) + rpad, 0, W2 - 1);
  }

  // histogram of final positions
  const h1 = new Float32Array(W2 * H2);
  for (let i = 0; i < follow.npts; i++) h1[ptY[i] * W2 + ptX[i]]++;

  const hmax1 = maxPool2D(h1, W2, H2, 5);
  const seeds = [];
  for (let i = 0; i < h1.length; i++) {
    if (h1[i] - hmax1[i] > -1e-6 && h1[i] > 10) seeds.push(i);
  }
  if (seeds.length === 0) {
    return { labels: new Int32Array(w * h), nLabels: 0 };
  }
  seeds.sort((a, b) => h1[a] - h1[b]); // ascending, so larger peaks win overlaps later

  const nSeeds = seeds.length;
  const M1 = new Int32Array(W2 * H2); // label per histogram bin

  for (let k = 0; k < nSeeds; k++) {
    const idx = seeds[k];
    const sy = Math.floor(idx / W2), sx = idx % W2;
    // 11x11 patch centered at (sy,sx)
    const PATCH = 11, half = 5;
    const hSlc = new Float32Array(PATCH * PATCH);
    for (let dy = -half; dy <= half; dy++) {
      const yy = sy + dy;
      for (let dx = -half; dx <= half; dx++) {
        const xx = sx + dx;
        if (yy >= 0 && yy < H2 && xx >= 0 && xx < W2) {
          hSlc[(dy + half) * PATCH + (dx + half)] = h1[yy * W2 + xx];
        }
      }
    }
    let seedMask = new Float32Array(PATCH * PATCH);
    seedMask[half * PATCH + half] = 1;
    for (let iter = 0; iter < 5; iter++) {
      seedMask = maxPool2D(seedMask, PATCH, PATCH, 3);
      for (let i = 0; i < seedMask.length; i++) if (!(hSlc[i] > 2)) seedMask[i] = 0;
    }
    for (let dy = -half; dy <= half; dy++) {
      const yy = sy + dy;
      if (yy < 0 || yy >= H2) continue;
      for (let dx = -half; dx <= half; dx++) {
        const xx = sx + dx;
        if (xx < 0 || xx >= W2) continue;
        if (seedMask[(dy + half) * PATCH + (dx + half)] > 0) {
          M1[yy * W2 + xx] = 1 + k;
        }
      }
    }
  }

  // map each original foreground pixel to the label at its final histogram bin
  const labels = new Int32Array(w * h);
  for (let i = 0; i < follow.npts; i++) {
    const lbl = M1[ptY[i] * W2 + ptX[i]];
    if (lbl > 0) labels[follow.origY[i] * w + follow.origX[i]] = lbl;
  }

  // remove masks larger than max_size_fraction of image area
  const counts = new Map();
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] > 0) counts.set(labels[i], (counts.get(labels[i]) || 0) + 1);
  }
  const bigThresh = w * h * maxSizeFraction;
  const remap = new Map();
  let next = 1;
  for (const [lbl, count] of counts.entries()) {
    if (count > bigThresh) { remap.set(lbl, 0); continue; }
    remap.set(lbl, next++);
  }
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] > 0) labels[i] = remap.get(labels[i]) || 0;
  }

  return { labels, nLabels: next - 1 };
}

// Port of masks_to_flows_cpu's per-object diffusion (_extend_centers): pumps
// the mask's center pixel every iteration and Jacobi-averages each mask pixel
// with its 8 neighbors, then takes the gradient of the resulting density
// field as a synthetic "this is what the flow should look like if this mask
// were correct" vector field.
function extendCenters(T, localY, localX, ymed, xmed, lx, niter) {
  const n = localY.length;
  const newVals = new Float64Array(n);
  for (let t = 0; t < niter; t++) {
    T[ymed * lx + xmed] += 1;
    for (let k = 0; k < n; k++) {
      const idx = localY[k] * lx + localX[k];
      newVals[k] = (1 / 9) * (
        T[idx] + T[idx - lx] + T[idx + lx] + T[idx - 1] + T[idx + 1] +
        T[idx - lx - 1] + T[idx - lx + 1] + T[idx + lx - 1] + T[idx + lx + 1]
      );
    }
    for (let k = 0; k < n; k++) T[localY[k] * lx + localX[k]] = newVals[k];
  }
  return T;
}

// Builds the full-image synthetic unit-vector flow field implied purely by
// the candidate mask shapes (masks_to_flows_cpu), one object at a time in
// its own small bounding box for speed.
function masksToFlows(labels, boxes, w, h) {
  const muY = new Float64Array(w * h);
  const muX = new Float64Array(w * h);
  for (const b of boxes) {
    const bw = b.x2 - b.x1 + 1, bh = b.y2 - b.y1 + 1;
    const lx = bw + 2, ly = bh + 2;
    const localY = [], localX = [];
    for (let gy = b.y1; gy <= b.y2; gy++) {
      for (let gx = b.x1; gx <= b.x2; gx++) {
        if (labels[gy * w + gx] === b.id) { localY.push(gy - b.y1 + 1); localX.push(gx - b.x1 + 1); }
      }
    }
    const n = localY.length;
    if (n === 0) continue;
    let sy = 0, sx = 0;
    for (let k = 0; k < n; k++) { sy += localY[k]; sx += localX[k]; }
    const meanY = sy / n, meanX = sx / n;
    let best = 0, bestD = Infinity;
    for (let k = 0; k < n; k++) {
      const d = (localX[k] - meanX) ** 2 + (localY[k] - meanY) ** 2;
      if (d < bestD) { bestD = d; best = k; }
    }
    const ymed = localY[best], xmed = localX[best];
    const niter = Math.round(2 * (ly + lx));
    const T = new Float64Array(lx * ly);
    extendCenters(T, localY, localX, ymed, xmed, lx, niter);
    for (let k = 0; k < n; k++) {
      const yy = localY[k], xx = localX[k];
      const dy = T[(yy + 1) * lx + xx] - T[(yy - 1) * lx + xx];
      const dx = T[yy * lx + (xx + 1)] - T[yy * lx + (xx - 1)];
      const gy = yy - 1 + b.y1, gx = xx - 1 + b.x1;
      muY[gy * w + gx] = dy;
      muX[gy * w + gx] = dx;
    }
  }
  for (let i = 0; i < muY.length; i++) {
    const norm = Math.sqrt(muY[i] * muY[i] + muX[i] * muX[i]) + 1e-60;
    muY[i] /= norm;
    muX[i] /= norm;
  }
  return { muY, muX };
}

// Port of remove_bad_flow_masks(): discards candidate masks whose shape
// implies a flow field inconsistent with what the network actually
// predicted -- this is what filters out the small spurious fragments that
// pass the histogram-peak seeding step but aren't real organisms.
export function removeBadFlowMasks(labels, boxes, dyFull, dxFull, w, h, threshold = 0.4) {
  const { muY, muX } = masksToFlows(labels, boxes, w, h);
  const sumSqErr = new Map(), count = new Map();
  for (const b of boxes) { sumSqErr.set(b.id, 0); count.set(b.id, 0); }
  for (let i = 0; i < labels.length; i++) {
    const lbl = labels[i];
    if (lbl === 0) continue;
    const dyErr = muY[i] - dyFull[i] / 5;
    const dxErr = muX[i] - dxFull[i] / 5;
    sumSqErr.set(lbl, sumSqErr.get(lbl) + dyErr * dyErr + dxErr * dxErr);
    count.set(lbl, count.get(lbl) + 1);
  }
  const badIds = new Set();
  for (const b of boxes) {
    const c = count.get(b.id) || 0;
    const err = c > 0 ? sumSqErr.get(b.id) / c : 0;
    if (err > threshold) badIds.add(b.id);
  }
  if (badIds.size === 0) return { labels, boxes };
  const newLabels = new Int32Array(labels.length);
  for (let i = 0; i < labels.length; i++) {
    newLabels[i] = badIds.has(labels[i]) ? 0 : labels[i];
  }
  const newBoxes = boxes.filter((b) => !badIds.has(b.id));
  return { labels: newLabels, boxes: newBoxes };
}

export function boundingBoxes(labels, w, h, minArea = 10) {
  const boxes = new Map();
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const lbl = labels[y * w + x];
      if (lbl === 0) continue;
      let b = boxes.get(lbl);
      if (!b) { b = { id: lbl, x1: x, y1: y, x2: x, y2: y, area: 0 }; boxes.set(lbl, b); }
      if (x < b.x1) b.x1 = x;
      if (x > b.x2) b.x2 = x;
      if (y < b.y1) b.y1 = y;
      if (y > b.y2) b.y2 = y;
      b.area++;
    }
  }
  return Array.from(boxes.values()).filter((b) => b.area >= minArea);
}
