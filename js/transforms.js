// Resize / normalize / padding helpers matching cellpose's transforms.py,
// operating on flat Float32Array planes (row-major, single channel).

export function bilinearResizePlane(src, srcW, srcH, dstW, dstH) {
  // General-purpose bilinear resize for a single float plane, matching
  // cv2.resize(..., interpolation=cv2.INTER_LINEAR) closely enough for our
  // purposes (align_corners=false convention, half-pixel centers).
  const dst = new Float32Array(dstW * dstH);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;
  for (let y = 0; y < dstH; y++) {
    const sy = (y + 0.5) * scaleY - 0.5;
    const y0 = Math.floor(sy);
    const fy = sy - y0;
    const y0c = Math.min(Math.max(y0, 0), srcH - 1);
    const y1c = Math.min(Math.max(y0 + 1, 0), srcH - 1);
    for (let x = 0; x < dstW; x++) {
      const sx = (x + 0.5) * scaleX - 0.5;
      const x0 = Math.floor(sx);
      const fx = sx - x0;
      const x0c = Math.min(Math.max(x0, 0), srcW - 1);
      const x1c = Math.min(Math.max(x0 + 1, 0), srcW - 1);
      const v00 = src[y0c * srcW + x0c];
      const v01 = src[y0c * srcW + x1c];
      const v10 = src[y1c * srcW + x0c];
      const v11 = src[y1c * srcW + x1c];
      const top = v00 + (v01 - v00) * fx;
      const bot = v10 + (v11 - v10) * fx;
      dst[y * dstW + x] = top + (bot - top) * fy;
    }
  }
  return dst;
}

export function normalize99InPlace(plane, lower = 1, upper = 99) {
  // 1st/99th percentile stretch to [0,1], matching cellpose's normalize99().
  const sorted = Float32Array.from(plane).sort();
  const n = sorted.length;
  const pctl = (p) => {
    const idx = (p / 100) * (n - 1);
    const lo = Math.floor(idx);
    const hi = Math.min(lo + 1, n - 1);
    const frac = idx - lo;
    return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
  };
  const x01 = pctl(lower);
  const x99 = pctl(upper);
  if (x99 - x01 > 1e-3) {
    for (let i = 0; i < plane.length; i++) plane[i] = (plane[i] - x01) / (x99 - x01);
  } else {
    plane.fill(0);
  }
}

export function getPadYX(Ly, Lx, div = 16, extra = 1) {
  const Lpad = Math.ceil(Ly / div) * div - Ly;
  const ypad1 = Math.floor((extra * div) / 2) + Math.floor(Lpad / 2);
  const ypad2 = Math.floor((extra * div) / 2) + (Lpad - Math.floor(Lpad / 2));
  const Lpadx = Math.ceil(Lx / div) * div - Lx;
  const xpad1 = Math.floor((extra * div) / 2) + Math.floor(Lpadx / 2);
  const xpad2 = Math.floor((extra * div) / 2) + (Lpadx - Math.floor(Lpadx / 2));
  return { ypad1, ypad2, xpad1, xpad2 };
}

export function padPlane(plane, w, h, div = 16, extra = 1) {
  const { ypad1, ypad2, xpad1, xpad2 } = getPadYX(h, w, div, extra);
  const w2 = w + xpad1 + xpad2;
  const h2 = h + ypad1 + ypad2;
  const out = new Float32Array(w2 * h2); // zero-padded
  for (let y = 0; y < h; y++) {
    const srcOff = y * w;
    const dstOff = (y + ypad1) * w2 + xpad1;
    out.set(plane.subarray(srcOff, srcOff + w), dstOff);
  }
  return { padded: out, w2, h2, ypad1, xpad1 };
}

export function unpadPlane(plane, w2, ypad1, xpad1, w, h) {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const srcOff = (y + ypad1) * w2 + xpad1;
    out.set(plane.subarray(srcOff, srcOff + w), y * w);
  }
  return out;
}
