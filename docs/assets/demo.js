// In-browser demo: YOLOv11s and EfficientNet-B4 trained on the group-aware (duplicate-free) split,
// run with ONNX Runtime Web. Nothing is uploaded; the image stays in the browser.
/* global ort */
(() => {
  "use strict";

  const CLASSES = ["Aircraft Carrier", "Bulkers", "Car Carrier", "Container Ship", "Cruise",
                   "DDG", "Recreational", "Sailboat", "Submarine", "Tug"];
  // YOLO class index -> name, as stored in the trained detector (same order as CLASSES).
  const YOLO_NAMES = CLASSES;
  const MODELS = {
    yolo:   { url: "models/yolov11s_group_fp16w.onnx",        label: "YOLOv11s" },
    effnet: { url: "models/efficientnet_b4_group_fp16w.onnx", label: "EfficientNet-B4" },
  };
  const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
  const YOLO_SIZE = 640, EFF_SIZE = 380, IOU_T = 0.7, MAX_SIDE = 2048, CROP_MARGIN = 0.08;
  const COLORS = ["#e4572e", "#29335c", "#f3a712", "#669bbc", "#a8c686",
                  "#8c2f39", "#00a6a6", "#7b2cbf", "#3a5a40", "#d00000"];

  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

  const $ = (id) => document.getElementById(id);
  const sessions = {};
  let currentImage = null;

  function setStatus(text, kind = "") {
    const el = $("status");
    el.textContent = text;
    el.dataset.kind = kind;
  }

  async function fetchWithProgress(url, label) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${label}: HTTP ${res.status}`);
    const total = Number(res.headers.get("content-length")) || 0;
    if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
    const reader = res.body.getReader();
    const buf = new Uint8Array(total);
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf.set(value, got);
      got += value.length;
      setStatus(`Downloading ${label} … ${Math.round((100 * got) / total)} % of ${(total / 2 ** 20).toFixed(0)} MB`);
    }
    return buf;
  }

  async function getSession(key) {
    if (!sessions[key]) {
      sessions[key] = (async () => {
        const m = MODELS[key];
        const bytes = await fetchWithProgress(m.url, m.label);
        setStatus(`Preparing ${m.label} …`);
        return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      })().catch((e) => { delete sessions[key]; throw e; });
    }
    return sessions[key];
  }

  // ---------- preprocessing ----------
  function toCHW(imageData, size, normalize) {
    const { data } = imageData;
    const n = size * size;
    const out = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) {
        const v = data[4 * i + c] / 255;
        out[c * n + i] = normalize ? (v - MEAN[c]) / STD[c] : v;
      }
    }
    return out;
  }

  function canvasOf(w, h) {
    const cv = document.createElement("canvas");
    cv.width = w; cv.height = h;
    const ctx = cv.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    return [cv, ctx];
  }

  // The browser's own canvas scaling differs from the libraries the models were trained with, so the
  // two resizes are reimplemented: OpenCV INTER_LINEAR for YOLO (as in Ultralytics) and Pillow's
  // antialiased BILINEAR for EfficientNet-B4 (as in torchvision on PIL images).
  function rgbaOf(src, sx = 0, sy = 0, sw = src.width, sh = src.height) {
    const [, ctx] = canvasOf(sw, sh);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(src, sx, sy, sw, sh, 0, 0, sw, sh);
    return { data: ctx.getImageData(0, 0, sw, sh).data, w: sw, h: sh };
  }

  function resizeCv2Linear(img, dw, dh) {
    const { data, w, h } = img, out = new Uint8ClampedArray(dw * dh * 4);
    const fx = w / dw, fy = h / dh;
    for (let y = 0; y < dh; y++) {
      let sy = (y + 0.5) * fy - 0.5, y0 = Math.floor(sy), wy = sy - y0;
      if (y0 < 0) { y0 = 0; wy = 0; }
      if (y0 >= h - 1) { y0 = h - 1; wy = 0; }
      const y1 = Math.min(y0 + 1, h - 1);
      for (let x = 0; x < dw; x++) {
        let sx = (x + 0.5) * fx - 0.5, x0 = Math.floor(sx), wx = sx - x0;
        if (x0 < 0) { x0 = 0; wx = 0; }
        if (x0 >= w - 1) { x0 = w - 1; wx = 0; }
        const x1 = Math.min(x0 + 1, w - 1);
        for (let c = 0; c < 3; c++) {
          const a = data[(y0 * w + x0) * 4 + c], b = data[(y0 * w + x1) * 4 + c];
          const d = data[(y1 * w + x0) * 4 + c], e = data[(y1 * w + x1) * 4 + c];
          out[(y * dw + x) * 4 + c] = Math.round((a * (1 - wx) + b * wx) * (1 - wy) + (d * (1 - wx) + e * wx) * wy);
        }
      }
    }
    return { data: out, w: dw, h: dh };
  }

  function pilCoeffs(inSize, outSize) {
    const scale = inSize / outSize, fs = Math.max(scale, 1), support = fs, ss = 1 / fs;
    const bounds = [], weights = [];
    for (let i = 0; i < outSize; i++) {
      const center = (i + 0.5) * scale;
      const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
      const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
      const k = [];
      let sum = 0;
      for (let x = 0; x < xmax; x++) {
        const t = Math.abs((x + xmin - center + 0.5) * ss);
        const v = t < 1 ? 1 - t : 0;
        k.push(v); sum += v;
      }
      bounds.push(xmin); weights.push(k.map((v) => (sum ? v / sum : 0)));
    }
    return { bounds, weights };
  }

  function resizePilBilinear(img, dw, dh) {
    const { data, w, h } = img;
    const H = pilCoeffs(w, dw), V = pilCoeffs(h, dh);
    const tmp = new Uint8ClampedArray(dw * h * 4);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < dw; x++) {
        const x0 = H.bounds[x], k = H.weights[x];
        for (let c = 0; c < 3; c++) {
          let s = 0;
          for (let i = 0; i < k.length; i++) s += data[(y * w + x0 + i) * 4 + c] * k[i];
          tmp[(y * dw + x) * 4 + c] = Math.round(s);
        }
      }
    const out = new Uint8ClampedArray(dw * dh * 4);
    for (let y = 0; y < dh; y++) {
      const y0 = V.bounds[y], k = V.weights[y];
      for (let x = 0; x < dw; x++)
        for (let c = 0; c < 3; c++) {
          let s = 0;
          for (let i = 0; i < k.length; i++) s += tmp[((y0 + i) * dw + x) * 4 + c] * k[i];
          out[(y * dw + x) * 4 + c] = Math.round(s);
        }
    }
    return { data: out, w: dw, h: dh };
  }

  function letterbox(src) {
    const w = src.width, h = src.height;
    const r = Math.min(YOLO_SIZE / w, YOLO_SIZE / h);
    const nw = Math.round(w * r), nh = Math.round(h * r);
    const px = Math.round((YOLO_SIZE - nw) / 2 - 0.1), py = Math.round((YOLO_SIZE - nh) / 2 - 0.1);
    const rgba = rgbaOf(src);
    const small = (nw === w && nh === h) ? rgba : resizeCv2Linear(rgba, nw, nh);
    const n = YOLO_SIZE * YOLO_SIZE, t = new Float32Array(3 * n).fill(114 / 255);
    for (let y = 0; y < nh; y++)
      for (let x = 0; x < nw; x++) {
        const i = (y + py) * YOLO_SIZE + (x + px), j = (y * nw + x) * 4;
        for (let c = 0; c < 3; c++) t[c * n + i] = small.data[j + c] / 255;
      }
    return { tensor: t, r, px, py };
  }

  function effInput(src, crop) {
    const rgba = crop
      ? rgbaOf(src, Math.round(crop[0]), Math.round(crop[1]),
               Math.max(1, Math.round(crop[2]) - Math.round(crop[0])), Math.max(1, Math.round(crop[3]) - Math.round(crop[1])))
      : rgbaOf(src);
    const small = resizePilBilinear(rgba, EFF_SIZE, EFF_SIZE);
    return toCHW({ data: small.data }, EFF_SIZE, true);
  }

  // ---------- models ----------
  function iou(a, b) {
    const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
    const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return u > 0 ? inter / u : 0;
  }

  async function runYolo(src, conf) {
    const s = await getSession("yolo");
    const { tensor, r, px, py } = letterbox(src);
    const feeds = { [s.inputNames[0]]: new ort.Tensor("float32", tensor, [1, 3, YOLO_SIZE, YOLO_SIZE]) };
    const out = (await s.run(feeds))[s.outputNames[0]];
    const [, ch, nAnch] = out.dims; // [1, 4 + nc, 8400]
    const d = out.data, nc = ch - 4;
    const cand = [];
    for (let i = 0; i < nAnch; i++) {
      let best = -1, cls = -1;
      for (let c = 0; c < nc; c++) {
        const v = d[(4 + c) * nAnch + i];
        if (v > best) { best = v; cls = c; }
      }
      if (best >= conf) cand.push([i, best, cls]);
    }
    cand.sort((a, b) => b[1] - a[1]);
    const boxes = [];
    for (const [i, score, cls] of cand) {
      const cx = d[i], cy = d[nAnch + i], bw = d[2 * nAnch + i], bh = d[3 * nAnch + i];
      const clamp = (v, hi) => Math.min(Math.max(v, 0), hi);
      const box = [clamp((cx - bw / 2 - px) / r, src.width), clamp((cy - bh / 2 - py) / r, src.height),
                   clamp((cx + bw / 2 - px) / r, src.width), clamp((cy + bh / 2 - py) / r, src.height)];
      if (boxes.every((k) => k.cls !== cls || iou(box, k.box) <= IOU_T)) boxes.push({ box, cls, conf: score });
      if (boxes.length >= 300) break;
    }
    return boxes;
  }

  async function runEffnet(src, crop) {
    const s = await getSession("effnet");
    const feeds = { [s.inputNames[0]]: new ort.Tensor("float32", effInput(src, crop), [1, 3, EFF_SIZE, EFF_SIZE]) };
    const logits = Array.from((await s.run(feeds))[s.outputNames[0]].data);
    const m = Math.max(...logits);
    const e = logits.map((v) => Math.exp(v - m));
    const sum = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / sum);
  }

  function cropWithMargin(box, w, h) {
    const dx = (box[2] - box[0]) * CROP_MARGIN, dy = (box[3] - box[1]) * CROP_MARGIN;
    return [Math.max(0, box[0] - dx), Math.max(0, box[1] - dy), Math.min(w, box[2] + dx), Math.min(h, box[3] + dy)];
  }

  // ---------- drawing ----------
  function drawResult(src, boxes) {
    const cv = $("output");
    cv.width = src.width; cv.height = src.height;
    const ctx = cv.getContext("2d");
    ctx.drawImage(src, 0, 0);
    const lw = Math.max(2, Math.round(Math.max(src.width, src.height) / 300));
    ctx.font = `600 ${Math.max(14, lw * 7)}px system-ui, sans-serif`;
    boxes.forEach((b) => {
      const col = COLORS[b.colorIdx % COLORS.length];
      ctx.lineWidth = lw; ctx.strokeStyle = col;
      ctx.strokeRect(b.box[0], b.box[1], b.box[2] - b.box[0], b.box[3] - b.box[1]);
      const text = b.text, tw = ctx.measureText(text).width + lw * 4, th = lw * 9;
      const ty = b.box[1] - th < 0 ? b.box[1] : b.box[1] - th;
      ctx.fillStyle = col; ctx.fillRect(b.box[0], ty, tw, th);
      ctx.fillStyle = "#fff"; ctx.fillText(text, b.box[0] + lw * 2, ty + th - lw * 2.4);
    });
  }

  function renderBars(el, probs, title) {
    const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 5);
    el.innerHTML = `<h4>${title}</h4>` + order.map(([p, i]) =>
      `<div class="bar"><span class="name">${CLASSES[i]}</span>` +
      `<span class="track"><span class="fill" style="width:${(100 * p).toFixed(1)}%"></span></span>` +
      `<span class="val">${(100 * p).toFixed(1)} %</span></div>`).join("");
  }

  // ---------- main ----------
  async function run() {
    if (!currentImage) { setStatus("Choose an example or upload a photo first.", "warn"); return; }
    const mode = $("mode").value, conf = Number($("conf").value);
    const src = currentImage;
    $("run").disabled = true;
    $("bars").innerHTML = ""; $("details").textContent = "";
    try {
      const t0 = performance.now();
      let boxes = [], details = [];
      if (mode === "yolo" || mode === "both") {
        const det = await runYolo(src, conf);
        boxes = det.map((b) => ({ box: b.box, colorIdx: b.cls, text: `${YOLO_NAMES[b.cls]} ${(100 * b.conf).toFixed(0)}%` }));
        details.push(det.length ? `YOLOv11s: ${det.length} box(es); top: ${YOLO_NAMES[det[0].cls]} (${(100 * det[0].conf).toFixed(1)} %)`
                                : "YOLOv11s: no ship above the confidence threshold");
      }
      if (mode === "effnet" || mode === "both") {
        const p = await runEffnet(src, null);
        renderBars($("bars"), p, "EfficientNet-B4 (whole image)");
      }
      if (mode === "cascade") {
        const det = (await runYolo(src, conf)).slice(0, 5);
        if (!det.length) details.push("Cascade: the detector found no ship above the threshold");
        for (const [k, b] of det.entries()) {
          const p = await runEffnet(src, cropWithMargin(b.box, src.width, src.height));
          const top = p.indexOf(Math.max(...p));
          boxes.push({ box: b.box, colorIdx: top, text: `${CLASSES[top]} ${(100 * p[top]).toFixed(0)}%` });
          details.push(`Box ${k + 1}: YOLOv11s ${YOLO_NAMES[b.cls]} (${(100 * b.conf).toFixed(0)} %) → EfficientNet-B4 ${CLASSES[top]} (${(100 * p[top]).toFixed(0)} %)`);
          if (k === 0) renderBars($("bars"), p, "EfficientNet-B4 on the first crop");
        }
      }
      drawResult(src, boxes);
      $("details").textContent = details.join("\n");
      setStatus(`Done in ${((performance.now() - t0) / 1000).toFixed(1)} s (models are cached after the first run).`, "ok");
    } catch (e) {
      console.error(e);
      setStatus(`Error: ${e.message}`, "error");
    } finally {
      $("run").disabled = false;
    }
  }

  function loadImage(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        let w = img.naturalWidth, h = img.naturalHeight;
        const s = Math.min(1, MAX_SIDE / Math.max(w, h));
        const [cv, ctx] = canvasOf(Math.round(w * s), Math.round(h * s));
        ctx.drawImage(img, 0, 0, cv.width, cv.height);
        resolve(cv);
      };
      img.onerror = () => reject(new Error("could not read the image"));
      img.src = url;
    });
  }

  async function useImage(url, autorun) {
    try {
      currentImage = await loadImage(url);
      drawResult(currentImage, []);
      $("bars").innerHTML = ""; $("details").textContent = "";
      setStatus("Image ready. Press Run.");
      if (autorun) run();
    } catch (e) { setStatus(e.message, "error"); }
  }

  function init() {
    document.querySelectorAll("[data-example]").forEach((el) =>
      el.addEventListener("click", () => useImage(el.dataset.example, true)));
    $("file").addEventListener("change", (ev) => {
      const f = ev.target.files[0];
      if (f) useImage(URL.createObjectURL(f), true);
    });
    const drop = $("drop");
    ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (e) => {
      const f = e.dataTransfer.files[0];
      if (f) useImage(URL.createObjectURL(f), true);
    });
    $("conf").addEventListener("input", () => { $("confval").textContent = Number($("conf").value).toFixed(2); });
    $("run").addEventListener("click", run);
    window.shipDemo = { run, useImage, runYolo, runEffnet, getImage: () => currentImage };
  }

  document.addEventListener("DOMContentLoaded", init);
})();
