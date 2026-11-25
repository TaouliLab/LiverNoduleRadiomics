// Linked axial viewports on Canvas 2D, and the label map the user draws.
//
// Every viewport shows the same patch of patient space: screen x runs towards the patient's left and screen y
// towards the back (radiological convention), whatever the storage order of the volume. Viewports are linked
// through one physical "focus" point, so slices follow each other by position even when the grids differ.
// Masks live in the voxel index space of their volume; flips, zoom and pan are display transforms only.

const UNDO_STEPS = 50;
const TYPING = "input:not([type=range]):not([type=checkbox]), select, textarea";    // where keys are not shortcuts
export const LESION = [255, 210, 63], LIVER = [64, 224, 208];

function clamp(value, low, high) {
  return Math.min(high, Math.max(low, value));
}

function invert3(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  return [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det,
          (f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det,
          (d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det];
}

export class Volume {
  // `header` and `buffer` as served by the backend: voxels in (z, y, x) order, int16 or float32.
  constructor(header, buffer) {
    [this.nx, this.ny, this.nz] = header.size;
    this.data = header.dtype === "int16" ? new Int16Array(buffer) : new Float32Array(buffer);
    this.intercept = header.intercept;            // true value = stored value + intercept
    this.window = {low: header.window[0] - header.intercept, high: header.window[1] - header.intercept};
    const d = header.direction, s = header.spacing;
    this.origin = header.origin;
    this.m = [d[0] * s[0], d[1] * s[1], d[2] * s[2], d[3] * s[0], d[4] * s[1], d[5] * s[2], d[6] * s[0], d[7] * s[1], d[8] * s[2]];
    this.inverse = invert3(this.m);
    const [a, b, c, e, f, g, p, q, r] = this.m;
    this.voxelMl = Math.abs(a * (f * r - g * q) - b * (e * r - g * p) + c * (e * q - f * p)) / 1000;
  }

  toWorld(i, j, k) {
    const m = this.m, o = this.origin;
    return [o[0] + m[0] * i + m[1] * j + m[2] * k, o[1] + m[3] * i + m[4] * j + m[5] * k, o[2] + m[6] * i + m[7] * j + m[8] * k];
  }

  toIndex(point) {
    const n = this.inverse, x = point[0] - this.origin[0], y = point[1] - this.origin[1], z = point[2] - this.origin[2];
    return [n[0] * x + n[1] * y + n[2] * z, n[3] * x + n[4] * y + n[5] * z, n[6] * x + n[7] * y + n[8] * z];
  }
}

export class Labelmap {
  // A binary 3D label map on the grid of `volume`, edited one slice at a time, with undo and redo per stroke.
  constructor(volume) {
    this.volume = volume;
    this.data = new Uint8Array(volume.nx * volume.ny * volume.nz);
    this.counts = new Int32Array(volume.nz);      // marked voxels per slice
    this.undoStack = [];
    this.redoStack = [];
    this.revision = 0;                            // changes with every edit; viewports redraw on it
    this.dirty = false;                           // edited since it was last saved
    this.stroke = null;
  }

  slice(k) {
    const size = this.volume.nx * this.volume.ny;
    return this.data.subarray(k * size, (k + 1) * size);
  }

  load(bytes) {
    this.data.set(bytes);
    for (let k = 0; k < this.volume.nz; k++) this.recount(k);
    this.revision++;
  }

  recount(k) {
    let count = 0;
    for (const value of this.slice(k)) count += value;
    this.counts[k] = count;
  }

  // An edit of one slice: begin, paint or fill, then commit; it becomes one undo step if anything changed.
  begin(k) {
    this.stroke = {k, before: this.slice(k).slice()};
  }

  commit() {
    const {k, before} = this.stroke, after = this.slice(k);
    this.stroke = null;
    if (before.every((value, index) => value === after[index])) return;
    this.record([[k, before, after.slice()]]);
  }

  record(changes) {
    this.undoStack.push(changes);
    if (this.undoStack.length > UNDO_STEPS) this.undoStack.shift();
    this.redoStack.length = 0;
    this.touch(changes);
  }

  touch(changes) {
    for (const [k] of changes) this.recount(k);
    this.revision++;
    this.dirty = true;
  }

  undo() {
    const changes = this.undoStack.pop();
    if (!changes) return;
    for (const [k, before] of changes) this.slice(k).set(before);
    this.redoStack.push(changes);
    this.touch(changes);
  }

  redo() {
    const changes = this.redoStack.pop();
    if (!changes) return;
    for (const [k, , after] of changes) this.slice(k).set(after);
    this.undoStack.push(changes);
    this.touch(changes);
  }

  clear(slices) {
    const changes = [];
    for (const k of slices) {
      if (!this.counts[k]) continue;
      const before = this.slice(k).slice();
      this.slice(k).fill(0);
      changes.push([k, before, this.slice(k).slice()]);
    }
    if (changes.length) this.record(changes);
  }

  // Set the voxels of slice k whose centres lie within `radius` mm of the continuous index position (ci, cj).
  paintDisc(k, ci, cj, radius, value) {
    const {nx, ny, m} = this.volume, slice = this.slice(k);
    const a = m[0], b = m[1], c = m[3], d = m[4], det = Math.abs(a * d - b * c);
    const reachI = radius * Math.hypot(d, b) / det, reachJ = radius * Math.hypot(c, a) / det;
    for (let j = Math.max(0, Math.ceil(cj - reachJ)); j <= Math.min(ny - 1, Math.floor(cj + reachJ)); j++) {
      for (let i = Math.max(0, Math.ceil(ci - reachI)); i <= Math.min(nx - 1, Math.floor(ci + reachI)); i++) {
        const x = a * (i - ci) + b * (j - cj), y = c * (i - ci) + d * (j - cj);
        if (x * x + y * y <= radius * radius) slice[j * nx + i] = value;
      }
    }
    const i = Math.round(ci), j = Math.round(cj);     // a brush smaller than a voxel still marks the one under it
    if (i >= 0 && i < nx && j >= 0 && j < ny) slice[j * nx + i] = value;
    this.revision++;
  }

  // Set the voxels of slice k whose centres lie inside the closed polygon `points` (continuous index pairs).
  fillPolygon(k, points, value) {
    const {nx, ny} = this.volume, slice = this.slice(k);
    const rows = points.map((point) => point[1]);
    for (let j = Math.max(0, Math.ceil(Math.min(...rows))); j <= Math.min(ny - 1, Math.floor(Math.max(...rows))); j++) {
      const crossings = [];
      points.forEach(([x1, y1], n) => {
        const [x2, y2] = points[(n + 1) % points.length];
        if ((y1 <= j) !== (y2 <= j)) crossings.push(x1 + (j - y1) * (x2 - x1) / (y2 - y1));
      });
      crossings.sort((p, q) => p - q);
      for (let n = 0; n + 1 < crossings.length; n += 2) {
        for (let i = Math.max(0, Math.ceil(crossings[n])); i <= Math.min(nx - 1, Math.floor(crossings[n + 1])); i++) slice[j * nx + i] = value;
      }
    }
    this.revision++;
  }

  stats() {
    let voxels = 0, first = -1, last = -1;
    this.counts.forEach((count, k) => {
      if (!count) return;
      voxels += count;
      if (first < 0) first = k;
      last = k;
    });
    return {voxels, ml: voxels * this.volume.voxelMl, first, last};
  }
}

class Viewport {
  constructor(viewer, panel) {
    Object.assign(this, panel);                   // key, label, volume
    this.viewer = viewer;
    this.slice = 0;
    this.outside = false;                         // the focus lies beyond the first or last slice
    this.window = {...this.volume.window};
    this.layers = [];                             // masks drawn over the image: {data, color, labelmap}
    this.pointer = null;                          // last pointer position over the canvas, CSS pixels
    this.image = document.createElement("canvas");
    this.image.width = this.volume.nx;
    this.image.height = this.volume.ny;
    this.canvas = document.createElement("canvas");
    this.context = this.canvas.getContext("2d");
    this.sliceText = document.createElement("span");
    this.windowText = document.createElement("span");
    this.tag = document.createElement("span");
    this.tag.className = "vp-tag";
    this.pick = document.createElement("button");
    this.pick.type = "button";
    this.pick.className = "vp-pick";
    this.pick.textContent = "Draw here";
    this.pick.hidden = true;
    const label = document.createElement("div");
    label.className = "vp-label";
    label.append(this.label, this.tag);
    const info = document.createElement("div");
    info.className = "vp-info";
    info.append(this.sliceText, this.windowText);
    this.element = document.createElement("div");
    this.element.className = "viewport";
    this.element.dataset.key = this.key;
    this.element.append(this.canvas, label, this.pick, info,
      ...[["R", "left"], ["L", "right"], ["A", "top"], ["P", "bottom"]].map(([letter, side]) => {
        const mark = document.createElement("span");
        mark.className = `vp-side ${side}`;
        mark.textContent = letter;
        return mark;
      }));
  }

  // Index (i, j) of the current slice -> CSS pixels, as canvas transform coefficients [a, b, c, d, e, f].
  matrix() {
    const {m, origin} = this.volume, {x, y, scale} = this.viewer.view, k = this.slice;
    return [m[0] * scale, m[3] * scale, m[1] * scale, m[4] * scale,
            (origin[0] + m[2] * k - x) * scale + this.canvas.clientWidth / 2,
            (origin[1] + m[5] * k - y) * scale + this.canvas.clientHeight / 2];
  }

  toScreen(i, j) {
    const [a, b, c, d, e, f] = this.matrix();
    return [a * i + c * j + e, b * i + d * j + f];
  }

  toIndex([px, py]) {
    const [a, b, c, d, e, f] = this.matrix(), det = a * d - b * c;
    return [(d * (px - e) - c * (py - f)) / det, (a * (py - f) - b * (px - e)) / det];
  }

  renderImage() {
    const {nx, ny, data} = this.volume, {low, high} = this.window;
    const stamp = `${this.slice}:${low}:${high}`;
    if (this.imageStamp === stamp) return;
    this.imageStamp = stamp;
    const picture = new ImageData(nx, ny), pixels = new Uint32Array(picture.data.buffer);
    const offset = this.slice * nx * ny, gain = 255 / Math.max(high - low, 1e-6);
    for (let p = 0; p < nx * ny; p++) {
      const gray = clamp((data[offset + p] - low) * gain, 0, 255) | 0;
      pixels[p] = 0xff000000 | (gray << 16) | (gray << 8) | gray;
    }
    this.image.getContext("2d").putImageData(picture, 0, 0);
  }

  // Filled pixels and the outline (voxel edges, in index coordinates) of a mask on the current slice.
  renderLayer(layer) {
    const stamp = `${this.slice}:${layer.labelmap ? layer.labelmap.revision : 0}`;
    if (layer.stamp === stamp) return;
    layer.stamp = stamp;
    const {nx, ny} = this.volume, offset = this.slice * nx * ny, data = layer.data;
    layer.fill = layer.fill || Object.assign(document.createElement("canvas"), {width: nx, height: ny});
    const picture = new ImageData(nx, ny), pixels = new Uint32Array(picture.data.buffer);
    const [red, green, blue] = layer.color, colour = 0xff000000 | (blue << 16) | (green << 8) | red;
    layer.outline = new Path2D();
    layer.empty = true;
    for (let j = 0, p = offset; j < ny; j++) {
      for (let i = 0; i < nx; i++, p++) {
        if (!data[p]) continue;
        layer.empty = false;
        pixels[p - offset] = colour;
        if (i === 0 || !data[p - 1]) { layer.outline.moveTo(i - 0.5, j - 0.5); layer.outline.lineTo(i - 0.5, j + 0.5); }
        if (i === nx - 1 || !data[p + 1]) { layer.outline.moveTo(i + 0.5, j - 0.5); layer.outline.lineTo(i + 0.5, j + 0.5); }
        if (j === 0 || !data[p - nx]) { layer.outline.moveTo(i - 0.5, j - 0.5); layer.outline.lineTo(i + 0.5, j - 0.5); }
        if (j === ny - 1 || !data[p + nx]) { layer.outline.moveTo(i - 0.5, j + 0.5); layer.outline.lineTo(i + 0.5, j + 0.5); }
      }
    }
    layer.fill.getContext("2d").putImageData(picture, 0, 0);
  }

  render() {
    const viewer = this.viewer, canvas = this.canvas, context = this.context, ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    const matrix = this.matrix().map((value) => value * ratio);
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.fillStyle = "#000";
    context.fillRect(0, 0, canvas.width, canvas.height);

    this.renderImage();
    context.setTransform(...matrix);
    context.imageSmoothingEnabled = true;
    context.globalAlpha = this.outside ? 0.3 : 1;
    context.drawImage(this.image, -0.5, -0.5);
    for (const layer of viewer.overlay && !this.outside ? this.layers : []) {
      this.renderLayer(layer);
      if (layer.empty) continue;
      context.setTransform(...matrix);
      context.imageSmoothingEnabled = false;
      context.globalAlpha = layer.outlineOnly ? 0 : viewer.opacity * 0.9;
      context.drawImage(layer.fill, -0.5, -0.5);
      const outline = new Path2D();
      outline.addPath(layer.outline, new DOMMatrix(matrix));
      context.setTransform(1, 0, 0, 1, 0, 0);
      context.globalAlpha = Math.min(1, viewer.opacity * 3);
      context.strokeStyle = `rgb(${layer.color})`;
      context.lineWidth = 1.5 * ratio;
      context.stroke(outline);
    }
    context.globalAlpha = 1;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);       // annotations in CSS pixels
    this.renderAnnotations();

    const level = (this.window.low + this.window.high) / 2 + this.volume.intercept;
    this.sliceText.textContent = `Slice ${this.slice + 1} / ${this.volume.nz}${this.outside ? " (outside)" : ""}`;
    this.windowText.textContent = `W ${Math.round(this.window.high - this.window.low)}  L ${Math.round(level)}`;
  }

  renderAnnotations() {
    const viewer = this.viewer, context = this.context, drag = viewer.drag;
    if (viewer.hover !== this && !this.outside) {         // where the pointer is, seen from this viewport
      const [x, y] = this.toScreen(...this.volume.toIndex(viewer.focus));
      context.strokeStyle = "rgba(90, 200, 255, 0.9)";
      context.lineWidth = 1;
      context.beginPath();
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        context.moveTo(x + 5 * dx, y + 5 * dy);
        context.lineTo(x + 16 * dx, y + 16 * dy);
      }
      context.stroke();
    }
    if (drag?.kind === "freehand" && drag.port === this) {
      context.strokeStyle = `rgb(${LESION})`;
      context.lineWidth = 1.5;
      context.setLineDash(viewer.freehandErases ? [5, 4] : []);
      context.beginPath();
      drag.points.forEach(([i, j], n) => context[n ? "lineTo" : "moveTo"](...this.toScreen(i, j)));
      context.stroke();
      context.setLineDash([]);
    }
    const drawing = viewer.active === this && this.pointer && viewer.hover === this;
    if (drawing && viewer.tool !== "freehand") {          // brush outline, true to size
      context.strokeStyle = viewer.tool === "eraser" ? "rgba(255, 120, 120, 0.95)" : `rgb(${LESION})`;
      context.lineWidth = 1.25;
      context.beginPath();
      context.arc(this.pointer[0], this.pointer[1], Math.max(1.5, viewer.brushMm / 2 * viewer.view.scale), 0, 2 * Math.PI);
      context.stroke();
    }
  }
}

export class Viewer {
  // `root` is the grid element. Hooks: onEdit() after the label map changed, onState() after a tool or
  // setting changed from the keyboard, onReadout(reading) as the pointer moves, onPick(key) for "Draw here".
  constructor(root, hooks = {}) {
    this.root = root;
    this.hooks = hooks;
    this.ports = [];
    this.active = null;             // the viewport being drawn on; null in a read-only viewer
    this.labelmap = null;
    this.view = {x: 0, y: 0, scale: 1};     // patient point at the centre of every viewport; CSS pixels per mm
    this.focus = [0, 0, 0];         // patient point (LPS, mm) that links the viewports
    this.hover = null;
    this.drag = null;
    this.space = false;
    this.tool = "brush";
    this.brushMm = 10;              // brush diameter
    this.freehandErases = false;
    this.opacity = 0.4;
    this.overlay = true;
    this.fitted = false;            // false: frame the image again at the next draw
    this.adjusted = false;          // the user has zoomed or panned, so a resize keeps their view
    this.frame = 0;
    this.resizer = new ResizeObserver(() => {
      this.fitted = this.fitted && this.adjusted;
      this.draw();
    });
    this.onKeyDown = (event) => this.keyDown(event);
    this.onKeyUp = (event) => this.keyUp(event);
    this.onBlur = () => { this.space = false; };       // the key-up of a held space bar may go to another window
    document.addEventListener("keydown", this.onKeyDown);
    document.addEventListener("keyup", this.onKeyUp);
    window.addEventListener("blur", this.onBlur);
  }

  destroy() {
    cancelAnimationFrame(this.frame);
    this.resizer.disconnect();
    document.removeEventListener("keydown", this.onKeyDown);
    document.removeEventListener("keyup", this.onKeyUp);
    window.removeEventListener("blur", this.onBlur);
  }

  // panels: [{key, label, volume}], at most six.
  setPanels(panels) {
    this.ports = panels.map((panel) => new Viewport(this, panel));
    this.root.style.gridTemplateColumns = `repeat(${panels.length === 1 ? 1 : panels.length <= 4 ? 2 : 3}, 1fr)`;
    this.root.replaceChildren(...this.ports.map((port) => port.element));
    this.resizer.disconnect();
    for (const port of this.ports) {
      this.resizer.observe(port.canvas);
      this.listen(port);
    }
    this.active = null;
    this.fitted = false;
    const {nx, ny, nz} = this.ports[0].volume;
    this.setFocus(this.ports[0].volume.toWorld((nx - 1) / 2, (ny - 1) / 2, Math.floor(nz / 2)));
  }

  port(key) {
    return this.ports.find((port) => port.key === key);
  }

  // Make one viewport the drawing target, with the label map that belongs to its volume.
  setActive(key, labelmap) {
    for (const port of this.ports) {
      const active = port.key === key;
      port.element.classList.toggle("active", active);
      port.tag.textContent = active ? "drawing" : "";
      port.pick.hidden = active || !this.hooks.onPick;
      port.layers = active ? [{data: labelmap.data, color: LESION, labelmap}] : [];
    }
    this.active = this.port(key);
    this.labelmap = labelmap;
    this.fitted = false;
    this.draw();
  }

  // Read-only masks over a viewport: [{data, color, outlineOnly}].
  setLayers(key, layers) {
    const port = this.port(key);
    port.layers = layers;
    port.pick.hidden = true;
    this.draw();
  }

  // Frame the whole slice of the drawing viewport's volume (the first viewport's in a read-only viewer).
  fit() {
    const port = this.active || this.ports[0], {nx, ny} = port.volume;
    const corners = [[-0.5, -0.5], [nx - 0.5, -0.5], [-0.5, ny - 0.5], [nx - 0.5, ny - 0.5]].map(([i, j]) => port.volume.toWorld(i, j, port.slice));
    const xs = corners.map((corner) => corner[0]), ys = corners.map((corner) => corner[1]);
    this.view = {x: (Math.min(...xs) + Math.max(...xs)) / 2, y: (Math.min(...ys) + Math.max(...ys)) / 2,
                 scale: 0.97 * Math.min(port.canvas.clientWidth / (Math.max(...xs) - Math.min(...xs)),
                                        port.canvas.clientHeight / (Math.max(...ys) - Math.min(...ys)))};
    this.fitted = true;
    this.adjusted = false;
  }

  // Link the viewports on a patient point: each one shows its slice nearest to it.
  setFocus(point) {
    this.focus = point;
    for (const port of this.ports) {
      const depth = port.volume.toIndex(point)[2];
      port.slice = clamp(Math.round(depth), 0, port.volume.nz - 1);
      port.outside = Math.abs(depth - port.slice) > 0.5 + 1e-6;
    }
    this.draw();
  }

  draw() {
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => {
      if (!this.ports.length || !this.ports[0].canvas.clientWidth) return;
      if (!this.fitted) this.fit();
      for (const port of this.ports) port.render();
    });
  }

  // Move every viewport by whole slices of `port`; positive steps go towards the feet.
  scroll(port, steps) {
    const towardsFeet = port.volume.m[8] > 0 ? -1 : 1;
    const k = clamp(port.slice + steps * towardsFeet, 0, port.volume.nz - 1);
    const [i, j] = port.pointer ? port.toIndex(port.pointer) : port.volume.toIndex(this.focus);
    this.setFocus(port.volume.toWorld(i, j, k));
    this.report(port);
  }

  report(port) {
    if (!this.hooks.onReadout || !port.pointer) return;
    const {nx, ny, data, intercept} = port.volume;
    const [i, j] = port.toIndex(port.pointer).map(Math.round), k = port.slice;
    const inside = i >= 0 && i < nx && j >= 0 && j < ny;
    this.hooks.onReadout({label: port.label, world: port.volume.toWorld(i, j, k), index: [i, j, k],
                          value: inside ? data[(k * ny + j) * nx + i] + intercept : null});
  }

  listen(port) {
    const canvas = port.canvas;
    const position = (event) => [event.offsetX, event.offsetY];
    canvas.addEventListener("contextmenu", (event) => event.preventDefault());
    canvas.addEventListener("mousedown", (event) => event.preventDefault());     // no middle-button autoscroll
    canvas.addEventListener("pointerdown", (event) => {
      canvas.setPointerCapture(event.pointerId);
      const point = position(event);
      if (event.button === 1 || (event.button === 0 && this.space)) this.drag = {kind: "pan", port, last: point};
      else if (event.button === 2) this.drag = {kind: "window", port, last: point};
      else if (event.button === 0 && port === this.active) this.beginStroke(port, point);
    });
    canvas.addEventListener("pointermove", (event) => {
      port.pointer = position(event);
      this.hover = port;
      const drag = this.drag;
      if (drag?.kind === "pan") {
        this.view.x -= (port.pointer[0] - drag.last[0]) / this.view.scale;
        this.view.y -= (port.pointer[1] - drag.last[1]) / this.view.scale;
        this.adjusted = true;
        drag.last = port.pointer;
      } else if (drag?.kind === "window") {
        const unit = (port.volume.window.high - port.volume.window.low) / 300;      // per pixel of travel
        const width = Math.max(unit, port.window.high - port.window.low + 2 * unit * (port.pointer[0] - drag.last[0]));
        const level = (port.window.low + port.window.high) / 2 + unit * (port.pointer[1] - drag.last[1]);
        port.window = {low: level - width / 2, high: level + width / 2};
        drag.last = port.pointer;
      } else if (drag) {
        this.continueStroke(port.toIndex(port.pointer));
      }
      if (drag?.kind === "pan" || drag?.kind === "window") this.draw();
      else this.setFocus(port.volume.toWorld(...port.toIndex(port.pointer), port.slice));
      this.report(port);
    });
    const release = () => {
      if (this.drag?.kind === "paint" || this.drag?.kind === "freehand") this.endStroke();
      this.drag = null;
      this.draw();
    };
    canvas.addEventListener("pointerup", release);
    canvas.addEventListener("pointercancel", release);
    canvas.addEventListener("pointerleave", () => {
      if (this.hover === port) this.hover = null;
      port.pointer = this.drag ? port.pointer : null;
      this.draw();
    });
    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      if (this.drag) return;
      port.pointer = position(event);
      if (event.ctrlKey) {                                  // zoom about the pointer
        const scale = clamp(this.view.scale * Math.exp(-event.deltaY * 0.0015), 0.2, 40);
        const dx = port.pointer[0] - canvas.clientWidth / 2, dy = port.pointer[1] - canvas.clientHeight / 2;
        this.view.x += dx / this.view.scale - dx / scale;
        this.view.y += dy / this.view.scale - dy / scale;
        this.view.scale = scale;
        this.adjusted = true;
        this.draw();
      } else if (event.deltaY) {
        this.scroll(port, Math.sign(event.deltaY));
      }
    }, {passive: false});
    port.pick.addEventListener("click", () => this.hooks.onPick(port.key));
  }

  beginStroke(port, point) {
    const [i, j] = port.toIndex(point);
    this.labelmap.begin(port.slice);
    if (this.tool === "freehand") {
      this.drag = {kind: "freehand", port, points: [[i, j]]};
    } else {
      this.drag = {kind: "paint", port, last: [i, j], value: this.tool === "brush" ? 1 : 0};
      this.labelmap.paintDisc(port.slice, i, j, this.brushMm / 2, this.drag.value);
    }
    this.draw();
  }

  continueStroke([i, j]) {
    const drag = this.drag, {m} = drag.port.volume;
    if (drag.kind === "freehand") {
      drag.points.push([i, j]);
      return;
    }
    const di = i - drag.last[0], dj = j - drag.last[1];
    const travelled = Math.hypot(m[0] * di + m[1] * dj, m[3] * di + m[4] * dj);        // mm
    const stamps = Math.max(1, Math.ceil(travelled / Math.max(0.25, this.brushMm / 6)));
    for (let n = 1; n <= stamps; n++) {
      this.labelmap.paintDisc(drag.port.slice, drag.last[0] + di * n / stamps, drag.last[1] + dj * n / stamps, this.brushMm / 2, drag.value);
    }
    drag.last = [i, j];
  }

  endStroke() {
    const drag = this.drag;
    if (drag.kind === "freehand" && drag.points.length >= 3) {
      this.labelmap.fillPolygon(drag.port.slice, drag.points, this.freehandErases ? 0 : 1);
    }
    this.labelmap.commit();
    this.hooks.onEdit?.();
  }

  // Undo, redo and clearing go through here so the screen updates with them.
  edit(action) {
    if (!this.labelmap || this.drag) return;
    if (action === "undo") this.labelmap.undo();
    else if (action === "redo") this.labelmap.redo();
    else if (action === "clear-slice") this.labelmap.clear([this.active.slice]);
    else this.labelmap.clear(this.labelmap.counts.keys());
    this.draw();
    this.hooks.onEdit?.();
  }

  set(name, value) {
    this[name] = value;
    this.draw();
    this.hooks.onState?.();
  }

  keyDown(event) {
    if (!this.ports.length || event.target.matches(TYPING) || event.altKey) return;
    const key = event.key.length === 1 ? event.key.toLowerCase() : event.key, command = event.ctrlKey || event.metaKey;
    const reference = this.hover || this.active || this.ports[0];
    if (key === " ") this.space = true;
    else if (["ArrowDown", "ArrowRight", "PageDown"].includes(key)) this.scroll(reference, 1);
    else if (["ArrowUp", "ArrowLeft", "PageUp"].includes(key)) this.scroll(reference, -1);
    else if (!this.labelmap) return;
    else if (key === "z") this.edit(event.shiftKey ? "redo" : "undo");
    else if (key === "y" && command) this.edit("redo");
    else if (command) return;
    else if (key === "b") this.set("tool", "brush");
    else if (key === "e") this.set("tool", "eraser");
    else if (key === "f") this.set("tool", "freehand");
    else if (key === "[") this.set("brushMm", Math.max(1, this.brushMm - 1));
    else if (key === "]") this.set("brushMm", Math.min(60, this.brushMm + 1));
    else return;
    event.preventDefault();
  }

  keyUp(event) {
    if (event.key !== " ") return;
    this.space = false;
    if (!event.target.matches(TYPING)) event.preventDefault();      // no click on the button that has the focus
  }
}
