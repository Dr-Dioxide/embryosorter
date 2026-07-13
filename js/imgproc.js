// General-purpose image processing primitives used by preprocess.js:
// exact Euclidean distance transform (for disk dilation), separable Gaussian
// blur, and a tiled CLAHE implementation.

const INF = 1e20;

function dt1d(f, n) {
  // Felzenszwalt & Huttenlocher exact 1D squared-distance transform.
  const d = new Float32Array(n);
  const v = new Int32Array(n);
  const z = new Float32Array(n + 1);
  let k = 0;
  v[0] = 0;
  z[0] = -INF;
  z[1] = INF;
  for (let q = 1; q < n; q++) {
    let s;
    do {
      const vk = v[k];
      s = (f[q] + q * q - (f[vk] + vk * vk)) / (2 * q - 2 * vk);
      if (s <= z[k]) k--;
      else break;
    } while (k >= 0);
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = INF;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const vk = v[k];
    d[q] = (q - vk) * (q - vk) + f[vk];
  }
  return d;
}

export function distanceTransform2D(mask, w, h) {
  // mask: Uint8Array, 1 = source pixel (distance 0). Returns Float32Array of
  // squared Euclidean distance to nearest source pixel.
  const g = new Float32Array(w * h);
  const colBuf = new Float32Array(h);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) colBuf[y] = mask[y * w + x] ? 0 : INF;
    const d = dt1d(colBuf, h);
    for (let y = 0; y < h; y++) g[y * w + x] = d[y];
  }
  const out = new Float32Array(w * h);
  const rowBuf = new Float32Array(w);
  for (let y = 0; y < h; y++) {
    rowBuf.set(g.subarray(y * w, y * w + w));
    const d = dt1d(rowBuf, w);
    out.set(d, y * w);
  }
  return out;
}

export function dilateDisk(mask, w, h, radius) {
  const distSq = distanceTransform2D(mask, w, h);
  const r2 = radius * radius;
  const out = new Uint8Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = distSq[i] <= r2 ? 1 : 0;
  return out;
}

function gaussianKernel1D(sigma, truncate = 4.0) {
  // matches scipy.ndimage.gaussian_filter's default truncate=4.0
  const radius = Math.max(1, Math.round(truncate * sigma));
  const size = radius * 2 + 1;
  const k = new Float32Array(size);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-(i * i) / (2 * sigma * sigma));
    k[i + radius] = v;
    sum += v;
  }
  for (let i = 0; i < size; i++) k[i] /= sum;
  return { k, radius };
}

function reflectClamp(i, n) {
  // scipy/skimage 'reflect' boundary mode (a.k.a. half-sample symmetric)
  if (n === 1) return 0;
  const period = 2 * n;
  let m = ((i % period) + period) % period;
  if (m >= n) m = period - 1 - m;
  return m;
}

export function gaussianBlur(plane, w, h, sigma, { mode = "nearest" } = {}) {
  const { k, radius } = gaussianKernel1D(sigma);
  const edge = mode === "reflect"
    ? (i, n) => reflectClamp(i, n)
    : (i, n) => Math.min(Math.max(i, 0), n - 1);
  const tmp = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const off = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -radius; i <= radius; i++) acc += plane[off + edge(x + i, w)] * k[i + radius];
      tmp[off + x] = acc;
    }
  }
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -radius; i <= radius; i++) acc += tmp[edge(y + i, h) * w + x] * k[i + radius];
      out[y * w + x] = acc;
    }
  }
  return out;
}

export function medianOfMasked(plane, mask, wantValue) {
  // median of plane values where mask === wantValue (0 or 1)
  const vals = [];
  for (let i = 0; i < plane.length; i++) if (mask[i] === wantValue) vals.push(plane[i]);
  if (vals.length === 0) return 0;
  vals.sort((a, b) => a - b);
  const mid = vals.length >> 1;
  return vals.length % 2 ? vals[mid] : (vals[mid - 1] + vals[mid]) / 2;
}

// Faithful port of skimage.exposure.equalize_adapthist's core _clahe()
// (Zuiderveld's CLAHE, Graphics Gems IV), operating on a single-channel
// float plane already in roughly [0,1]. Reproduces: quantization to
// NR_OF_GRAY levels, half-kernel-offset reflect-padded tile grid, per-tile
// clipped-histogram equalization with excess redistribution, and bilinear
// interpolation of tile mappings.
const NR_OF_GRAY = 16384;

function reflectIndex(i, n) {
  // matches numpy 'reflect' padding (does not repeat the edge pixel itself)
  if (n === 1) return 0;
  const period = 2 * n - 2;
  let m = ((i % period) + period) % period;
  if (m >= n) m = period - m;
  return m;
}

function clipHistogram(hist, nbins, clim) {
  let nExcess = 0;
  for (let b = 0; b < nbins; b++) {
    if (hist[b] > clim) { nExcess += hist[b] - clim; hist[b] = clim; }
  }
  const binIncr = Math.floor(nExcess / nbins);
  const upper = clim - binIncr;
  for (let b = 0; b < nbins; b++) {
    if (hist[b] < upper) { nExcess -= binIncr; hist[b] += binIncr; }
    else if (hist[b] < clim) { nExcess -= (clim - hist[b]); hist[b] = clim; }
  }
  // redistribute any remaining excess round-robin over bins still under clim
  let guard = 0;
  while (nExcess > 0 && guard < 10000) {
    guard++;
    const prevExcess = nExcess;
    let stepSize = 1;
    for (let index = 0; index < nbins && nExcess > 0; index++) {
      let underCount = 0;
      for (let b = 0; b < nbins; b++) if (hist[b] < clim) underCount++;
      stepSize = Math.max(1, Math.floor(underCount / nExcess));
      for (let b = index; b < nbins; b += stepSize) {
        if (hist[b] < clim) { hist[b]++; nExcess--; if (nExcess <= 0) break; }
      }
    }
    if (nExcess === prevExcess) break;
  }
  return hist;
}

function mapHistogram(hist, nbins, maxVal, nPixels) {
  const out = new Int32Array(nbins);
  let cum = 0;
  const scale = maxVal / nPixels;
  for (let b = 0; b < nbins; b++) {
    cum += hist[b];
    let v = Math.trunc(cum * scale);
    if (v > maxVal) v = maxVal;
    out[b] = v;
  }
  return out;
}

export function clahe(plane, w, h, { clipLimit = 0.035, nbins = 256 } = {}) {
  // 1. quantize to NR_OF_GRAY integer levels based on actual min/max
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < plane.length; i++) { if (plane[i] < mn) mn = plane[i]; if (plane[i] > mx) mx = plane[i]; }
  const range = mx - mn;
  const quant = new Int32Array(w * h);
  for (let i = 0; i < quant.length; i++) {
    quant[i] = range > 1e-12 ? Math.round(((plane[i] - mn) / range) * (NR_OF_GRAY - 1)) : 0;
  }

  // 2. kernel size = shape // 8 (rows, cols), min 1
  const kh = Math.max(Math.floor(h / 8), 1);
  const kw = Math.max(Math.floor(w / 8), 1);

  const padTop = Math.floor(kh / 2);
  const padLeft = Math.floor(kw / 2);
  const padBottom = ((kh - (h % kh)) % kh) + Math.ceil(kh / 2);
  const padRight = ((kw - (w % kw)) % kw) + Math.ceil(kw / 2);

  const ph = h + padTop + padBottom;
  const pw = w + padLeft + padRight;

  const binSize = 1 + Math.floor(NR_OF_GRAY / nbins);

  // padded, binned image: value at each padded pixel is its bin index (0..nbins-1)
  const binned = new Int32Array(pw * ph);
  for (let py = 0; py < ph; py++) {
    const sy = reflectIndex(py - padTop, h);
    for (let px = 0; px < pw; px++) {
      const sx = reflectIndex(px - padLeft, w);
      binned[py * pw + px] = Math.min(nbins - 1, Math.floor(quant[sy * w + sx] / binSize));
    }
  }

  // Number of *histogram* tiles is one fewer than the number of processing
  // blocks in each dim: the tile grid used for computing per-tile histograms
  // starts at padTop/padLeft (not 0) and covers ns_hist*k pixels, leaving the
  // trailing ceil(k/2) padded pixels uncovered -- those are handled purely
  // via edge-clamped LUT lookup during interpolation, not their own tile.
  const nTilesY = Math.floor(ph / kh) - 1;
  const nTilesX = Math.floor(pw / kw) - 1;
  const kernelElements = kh * kw;
  const clim = clipLimit > 0 ? Math.max(1, Math.round(clipLimit * kernelElements)) : kernelElements;

  // 3. per-tile histogram -> clip -> cumulative mapping LUT
  const tileLUTs = new Array(nTilesY * nTilesX);
  for (let ty = 0; ty < nTilesY; ty++) {
    for (let tx = 0; tx < nTilesX; tx++) {
      const hist = new Float64Array(nbins);
      const y0 = padTop + ty * kh, x0 = padLeft + tx * kw;
      for (let dy = 0; dy < kh; dy++) {
        const row = (y0 + dy) * pw;
        for (let dx = 0; dx < kw; dx++) hist[binned[row + x0 + dx]]++;
      }
      clipHistogram(hist, nbins, clim);
      tileLUTs[ty * nTilesX + tx] = mapHistogram(hist, nbins, NR_OF_GRAY - 1, kernelElements);
    }
  }

  // 4. bilinear-interpolate between the 4 neighboring tile LUTs for every
  // padded pixel, using the wiki "efficient computation by interpolation"
  // convention: tile index = floor(pos/k) - 1 relative to a 1-tile-padded
  // LUT grid, with clamping (edge) at borders.
  const lutAt = (ty, tx) => tileLUTs[Math.min(Math.max(ty, 0), nTilesY - 1) * nTilesX + Math.min(Math.max(tx, 0), nTilesX - 1)];

  const resultPadded = new Float32Array(pw * ph);
  for (let py = 0; py < ph; py++) {
    const ty = Math.floor(py / kh) - 1;
    const fy = (py % kh) / kh;
    for (let px = 0; px < pw; px++) {
      const tx = Math.floor(px / kw) - 1;
      const fx = (px % kw) / kw;
      const bin = binned[py * pw + px];
      const m00 = lutAt(ty, tx)[bin];
      const m01 = lutAt(ty, tx + 1)[bin];
      const m10 = lutAt(ty + 1, tx)[bin];
      const m11 = lutAt(ty + 1, tx + 1)[bin];
      const top = m00 * (1 - fx) + m01 * fx;
      const bot = m10 * (1 - fx) + m11 * fx;
      resultPadded[py * pw + px] = top * (1 - fy) + bot * fy;
    }
  }

  // 5. undo padding, then rescale actual min/max of the result to [0,1]
  const out = new Float32Array(w * h);
  let rmn = Infinity, rmx = -Infinity;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = resultPadded[(y + padTop) * pw + (x + padLeft)];
      out[y * w + x] = v;
      if (v < rmn) rmn = v;
      if (v > rmx) rmx = v;
    }
  }
  const rrange = rmx - rmn;
  if (rrange > 1e-9) {
    for (let i = 0; i < out.length; i++) out[i] = (out[i] - rmn) / rrange;
  }
  return out;
}
