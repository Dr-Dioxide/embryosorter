// Orchestrates the full cyto3 pipeline end-to-end in the browser:
// preprocess -> resize-to-diameter -> normalize -> pad -> ONNX inference ->
// unpad -> resize-to-original -> flow-following -> mask building.
import { preprocess } from "./preprocess.js";
import { bilinearResizePlane, normalize99InPlace, padPlane, unpadPlane } from "./transforms.js";
import { followFlows, getMasks, boundingBoxes, removeBadFlowMasks } from "./dynamics.js";

const DIAM_MEAN = 30.0;

let session = null;
export async function loadModel(modelUrl, onProgress) {
  if (session) return session;
  const libBase = new URL("../lib/", import.meta.url).href;
  ort.env.wasm.wasmPaths = {
    mjs: libBase + "ort-wasm-simd-threaded.mjs",
    wasm: libBase + "ort-wasm-simd-threaded.wasm",
  };
  ort.env.wasm.numThreads = 1; // avoid requiring SharedArrayBuffer / COOP-COEP headers
  session = await ort.InferenceSession.create(modelUrl, { executionProviders: ["wasm"] });
  if (onProgress) onProgress("Model loaded");
  return session;
}

export function imageToImageData(img) {
  const canvas = document.createElement("canvas");
  canvas.width = img.naturalWidth || img.width;
  canvas.height = img.naturalHeight || img.height;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0);
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}

export async function detectOrganisms(imageData, { diameter = 80, cellprobThreshold = -1.0, flowThreshold = 0.4, onStatus } = {}) {
  const W0 = imageData.width, H0 = imageData.height;
  const status = (s) => onStatus && onStatus(s);

  status("Preprocessing image...");
  const { gray } = preprocess(imageData.data, W0, H0);

  const rescale = DIAM_MEAN / diameter;
  const newW = Math.max(1, Math.round(W0 * rescale));
  const newH = Math.max(1, Math.round(H0 * rescale));

  const grayF32 = new Float32Array(gray.length);
  for (let i = 0; i < gray.length; i++) grayF32[i] = gray[i];

  status("Resizing for network input...");
  const resized = bilinearResizePlane(grayF32, W0, H0, newW, newH);
  const chan0 = resized.slice();
  normalize99InPlace(chan0);
  const chan1 = new Float32Array(newW * newH); // zeros; normalize99 on zeros is a no-op

  const { padded: pad0, w2, h2, ypad1, xpad1 } = padPlane(chan0, newW, newH, 16, 1);
  const { padded: pad1 } = padPlane(chan1, newW, newH, 16, 1);

  const inputData = new Float32Array(2 * w2 * h2);
  inputData.set(pad0, 0);
  inputData.set(pad1, w2 * h2);
  const inputTensor = new ort.Tensor("float32", inputData, [1, 2, h2, w2]);

  status("Running network inference...");
  const sess = await loadModel("models/cyto3_flows.onnx");
  const results = await sess.run({ image: inputTensor });
  const outName = sess.outputNames[0];
  const outData = results[outName].data; // Float32Array, shape [1,3,h2,w2]

  const planeSize = w2 * h2;
  const dyPad = outData.subarray(0, planeSize);
  const dxPad = outData.subarray(planeSize, 2 * planeSize);
  const cpPad = outData.subarray(2 * planeSize, 3 * planeSize);

  const dySmall = unpadPlane(dyPad, w2, ypad1, xpad1, newW, newH);
  const dxSmall = unpadPlane(dxPad, w2, ypad1, xpad1, newW, newH);
  const cpSmall = unpadPlane(cpPad, w2, ypad1, xpad1, newW, newH);

  status("Resizing flows to original resolution...");
  const dyFull = bilinearResizePlane(dySmall, newW, newH, W0, H0);
  const dxFull = bilinearResizePlane(dxSmall, newW, newH, W0, H0);
  const cpFull = bilinearResizePlane(cpSmall, newW, newH, W0, H0);

  const niter = Math.round(200 / rescale);
  status(`Running flow dynamics (${niter} steps)...`);
  const follow = followFlows(dyFull, dxFull, cpFull, W0, H0, cellprobThreshold, niter);

  status("Building masks...");
  const { labels } = getMasks(follow, W0, H0, 0.4);
  let boxes = boundingBoxes(labels, W0, H0, 10);

  let finalLabels = labels;
  if (flowThreshold > 0) {
    status("Filtering inconsistent detections...");
    const filtered = removeBadFlowMasks(labels, boxes, dyFull, dxFull, W0, H0, flowThreshold);
    finalLabels = filtered.labels;
    boxes = filtered.boxes;
  }

  status(`Done: ${boxes.length} organism(s) detected.`);
  return { boxes, labels: finalLabels, W0, H0 };
}
