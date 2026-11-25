// Step 3: draw the lesion on one sequence, with the other mapped sequences linked beside it.

import {api, gzip} from "./api.js";
import {fixed, h} from "./dom.js";
import {Labelmap, Viewer} from "./viewer.js";

const TOOLS = [["brush", "Brush", "B"], ["eraser", "Eraser", "E"], ["freehand", "Freehand", "F"]];
const SHORTCUTS = [["Wheel, arrows, PgUp/PgDn", "slice"], ["Ctrl + wheel", "zoom"], ["Middle or Space + drag", "pan"],
                   ["Right drag", "window / level"], ["B  E  F", "brush, eraser, freehand"], ["[  ]", "brush size"],
                   ["Z / Shift+Z, Ctrl+Z / Ctrl+Y", "undo / redo"]];

// The mapped sequences in acquisition order, at most six, always including the one drawn on.
export function panelKeys(app) {
  const mapped = Object.keys(app.sequences).filter((sequence) => sequence in app.kase.mapping);
  const shown = mapped.slice(0, 6);
  if (!shown.includes(app.kase.source)) shown[5] = app.kase.source;
  return shown;
}

export async function loadPanels(app, keys) {
  const volumes = await Promise.all(keys.map((key) => app.volume(app.kase.mapping[key])));
  return keys.map((key, index) => ({key, label: app.sequences[key], volume: volumes[index]}));
}

export function readoutText(reading) {
  const [x, y, z] = reading.world, [i, j, k] = reading.index;
  const value = reading.value === null ? "" : `   value ${Number.isInteger(reading.value) ? reading.value : fixed(reading.value, 2)}`;
  return `${reading.label}   L ${fixed(x)}  P ${fixed(y)}  S ${fixed(z)} mm   voxel ${i}, ${j}, ${k + 1}${value}`;
}

export function showSegment(root, app) {
  const kase = app.kase, source = kase.source;
  let alive = true, labelmap = null, stored = false;      // stored: the backend holds the mask as it is shown
  const grid = h("div", {class: "viewer-grid"}, h("div", {class: "loading"}, "Loading images…"));
  const readout = h("span", {class: "readout"});
  const volumeText = h("b", {id: "lesion-volume"}, "—"), slicesText = h("b", {id: "lesion-slices"}, "—");
  const saveState = h("span", {class: "muted", id: "save-state"});
  const liverState = h("div", {class: "liver-state"});

  const viewer = new Viewer(grid, {
    onReadout: (reading) => { readout.textContent = readoutText(reading); },
    onEdit: showStats,
    onState: syncControls,
    onPick: async (key) => {
      if (labelmap.stats().voxels && !confirm("Only one sequence is drawn on per case. Drawing on another one discards the current mask. Continue?")) return;
      labelmap.dirty = false;
      try {
        await api.post("/case/mapping", {mapping: kase.mapping, source: key});
        await app.go("segment");
      } catch (error) {
        app.error(error);
      }
    },
  });

  // --- controls -------------------------------------------------------------------------------------------
  const toolButtons = TOOLS.map(([tool, label, key]) =>
    h("button", {type: "button", "data-tool": tool, title: `${label} (${key})`, onclick: () => viewer.set("tool", tool)}, label, h("kbd", {}, key)));
  const sizeText = h("output", {}), opacityText = h("output", {});
  const size = h("input", {type: "range", id: "brush-size", min: "1", max: "60", step: "1",
    oninput: (event) => viewer.set("brushMm", Number(event.target.value)), onchange: (event) => event.target.blur()});
  const opacity = h("input", {type: "range", id: "opacity", min: "0", max: "100", step: "5",
    oninput: (event) => viewer.set("opacity", Number(event.target.value) / 100), onchange: (event) => event.target.blur()});
  const visible = h("input", {type: "checkbox", id: "show-overlay", onchange: (event) => viewer.set("overlay", event.target.checked)});
  const modeButtons = [[false, "Fill"], [true, "Erase"]].map(([erases, label]) =>
    h("button", {type: "button", "data-erases": String(erases), onclick: () => viewer.set("freehandErases", erases)}, label));
  const edit = (action, label, title) => h("button", {type: "button", "data-edit": action, title, onclick: () => viewer.edit(action)}, label);

  function syncControls() {
    for (const button of toolButtons) button.classList.toggle("selected", button.dataset.tool === viewer.tool);
    for (const button of modeButtons) button.classList.toggle("selected", button.dataset.erases === String(viewer.freehandErases));
    size.value = viewer.brushMm;
    sizeText.textContent = `${viewer.brushMm} mm`;
    opacity.value = Math.round(viewer.opacity * 100);
    opacityText.textContent = `${Math.round(viewer.opacity * 100)}%`;
    visible.checked = viewer.overlay;
  }

  function showStats() {
    const stats = labelmap.stats();
    volumeText.textContent = stats.voxels ? `${fixed(stats.ml, 2)} mL` : "—";
    slicesText.textContent = stats.voxels ? `${stats.first + 1} – ${stats.last + 1}` : "—";
    saveState.textContent = labelmap.dirty ? "Unsaved changes" : stored ? "Saved" : "";
  }

  async function save() {
    if (!labelmap?.dirty) return;
    labelmap.dirty = false;             // edits made while the upload runs mark it dirty again
    saveState.textContent = "Saving…";
    try {
      await api.put("/case/mask", await gzip(labelmap.data));
      stored = true;
    } catch (error) {
      labelmap.dirty = true;
      throw error;
    } finally {
      showStats();
    }
  }

  async function watchLiver(job) {
    while (alive && job) {
      liverState.textContent = {queued: "Liver segmentation is waiting to start.", running: "Liver segmentation is running in the background.",
                                done: "Liver segmentation is ready.", cancelled: "",
                                error: `Liver segmentation failed (${job.error}). It is tried again when the case is processed.`}[job.state];
      liverState.className = `liver-state ${job.state}`;
      if (job.state !== "queued" && job.state !== "running") return;
      await new Promise((resolve) => setTimeout(resolve, 1500));
      job = await api.get(`/jobs/${job.id}`).catch(() => null);
    }
  }

  const next = h("button", {type: "button", class: "primary", id: "continue", onclick: () => {
    if (!labelmap?.stats().voxels) return app.error("Draw the lesion before continuing.");
    app.clearError();
    app.go("process");
  }}, "Continue to processing");

  root.append(h("div", {class: "workspace"},
    h("aside", {class: "panel tools"},
      h("h3", {}, "Draw"),
      h("div", {class: "button-row"}, toolButtons),
      h("label", {class: "slider"}, h("span", {}, "Brush diameter", sizeText), size),
      h("div", {class: "field-row"}, h("span", {}, "Freehand"), h("div", {class: "segmented"}, modeButtons)),
      h("div", {class: "button-row"}, edit("undo", "Undo", "Undo (Z)"), edit("redo", "Redo", "Redo (Shift+Z)")),
      h("div", {class: "button-row"}, edit("clear-slice", "Clear slice", "Remove the mask from this slice"),
        edit("clear-all", "Clear all", "Remove the whole mask")),
      h("h3", {}, "Overlay"),
      h("label", {class: "slider"}, h("span", {}, "Opacity", opacityText), opacity),
      h("label", {class: "check"}, visible, "Show mask"),
      h("h3", {}, "Lesion"),
      h("div", {class: "stat"}, "Volume", volumeText),
      h("div", {class: "stat"}, "Slices", slicesText),
      h("div", {class: "button-row"}, h("button", {type: "button", id: "save", onclick: () => save().catch((error) => app.error(error))}, "Save mask"), saveState),
      liverState,
      h("h3", {}, "Mouse and keys"),
      h("dl", {class: "shortcuts"}, SHORTCUTS.map(([keys, action]) => [h("dt", {}, keys), h("dd", {}, action)]))),
    grid,
    h("div", {class: "bottom-bar"},
      h("button", {type: "button", onclick: () => app.go("sequences")}, "Back"),
      h("button", {type: "button", onclick: () => { viewer.fit(); viewer.draw(); }}, "Fit view"),
      readout, next)));

  async function load() {
    const panels = await loadPanels(app, panelKeys(app));
    const saved = await api.bytes("/case/mask");
    if (!alive) return;
    viewer.setPanels(panels);
    labelmap = new Labelmap(viewer.port(source).volume);
    if (saved) labelmap.load(new Uint8Array(saved));
    stored = Boolean(saved);
    viewer.setActive(source, labelmap);
    const stats = labelmap.stats();
    if (stats.voxels) {                 // resume on the middle slice of the mask
      const {nx, ny} = labelmap.volume;
      viewer.setFocus(labelmap.volume.toWorld((nx - 1) / 2, (ny - 1) / 2, Math.round((stats.first + stats.last) / 2)));
    }
    showStats();
  }

  syncControls();
  watchLiver(kase.jobs.liver);
  load().catch((error) => alive && app.error(error));
  return {viewer, leave: save, destroy: () => { alive = false; viewer.destroy(); }};
}
