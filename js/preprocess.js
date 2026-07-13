// Port of embryo_sorter_list_qc.py's preprocess(rgb) function.
import { dilateDisk, gaussianBlur, medianOfMasked, clahe } from "./imgproc.js";

export function rgb2gray(rgbaData, w, h) {
  // rgbaData: Uint8ClampedArray from canvas ImageData (RGBA), 0-255.
  // Matches skimage.color.rgb2gray's Rec.709 luma weights, operating on the
  // same 0-255 scale as the input (preprocess() never rescales to [0,1]
  // before this step in the Python reference).
  const gray = new Float32Array(w * h);
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    gray[i] = 0.2125 * rgbaData[p] + 0.7154 * rgbaData[p + 1] + 0.0721 * rgbaData[p + 2];
  }
  return gray;
}

export function detectBlueMask(rgbaData, w, h) {
  const mask = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < mask.length; i++, p += 4) {
    const r = rgbaData[p], g = rgbaData[p + 1], b = rgbaData[p + 2];
    mask[i] = (b > 120 && b > r * 1.15 && b > g * 1.1) ? 1 : 0;
  }
  return mask;
}

function minMax(plane) {
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < plane.length; i++) {
    if (plane[i] < mn) mn = plane[i];
    if (plane[i] > mx) mx = plane[i];
  }
  return [mn, mx];
}

export function preprocess(rgbaData, w, h) {
  const blueRaw = detectBlueMask(rgbaData, w, h);
  const isBlue = dilateDisk(blueRaw, w, h, 30);

  const gray0to255 = rgb2gray(rgbaData, w, h); // 0-255 scale
  // Normalize to [0,1] for the rest of the pipeline (matches how skimage
  // treats float images internally for equalize_adapthist / unsharp_mask).
  const gray = new Float32Array(gray0to255.length);
  for (let i = 0; i < gray.length; i++) gray[i] = gray0to255[i] / 255;

  const bgMed = medianOfMasked(gray, isBlue, 0); // median where NOT blue
  const filled = new Float32Array(gray.length);
  for (let i = 0; i < gray.length; i++) filled[i] = isBlue[i] ? bgMed : gray[i];

  const enh = clahe(filled, w, h, { clipLimit: 0.035, nbins: 256 });

  const inv = new Float32Array(enh.length);
  for (let i = 0; i < inv.length; i++) inv[i] = 1 - enh[i];

  // unsharp_mask(inv, radius=2.0, amount=1.5): skimage blurs with mode="reflect"
  // and clips the sharpened result to the input's valid range ([0,1] here).
  const blurred = gaussianBlur(inv, w, h, 2.0, { mode: "reflect" });
  const sharp = new Float32Array(inv.length);
  for (let i = 0; i < sharp.length; i++) {
    const v = inv[i] + 1.5 * (inv[i] - blurred[i]);
    sharp[i] = v < 0 ? 0 : v > 1 ? 1 : v;
  }

  const [mn, mx] = minMax(sharp);
  const out = new Uint8ClampedArray(sharp.length);
  const range = mx - mn;
  for (let i = 0; i < out.length; i++) {
    out[i] = range > 1e-9 ? Math.round(((sharp[i] - mn) / range) * 255) : 0;
  }
  for (let i = 0; i < out.length; i++) if (isBlue[i]) out[i] = 0;

  return { gray: out, isBlue, w, h };
}
