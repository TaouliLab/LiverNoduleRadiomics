// Step 4: run the processing job, then review the lesion contour on every sequence.

import {api, follow} from "./api.js";
import {computeNote, h, progressBar} from "./dom.js";
import {loadPanels, panelKeys, readoutText} from "./segment.js";
import {LESION, LIVER, Viewer} from "./viewer.js";

const sentence = (text) => `${text.charAt(0).toUpperCase()}${text.slice(1)}.`;

export function showProcess(root, app) {
  let alive = true, viewer = null;
  const page = h("div", {class: "page"});
  root.append(page);

  async function run() {
    const bar = progressBar();
    page.replaceChildren(h("section", {class: "panel center-card", id: "processing"},
      h("h2", {}, "Processing the case"),
      h("p", {class: "muted"}, "The liver is segmented on each sequence, the lesion is transferred from the sequence it was drawn on to the others, and its image features are measured. With a graphics card this takes one to two minutes."),
      computeNote(app.compute),
      bar.element,
      h("div", {class: "actions"}, h("button", {type: "button", onclick: () => app.go("segment")}, "Back to drawing"))));
    try {
      await follow(await api.post("/case/process"), (job) => bar.set(job, "Waiting for the liver segmentation to finish"));
      if (!alive) return;
      await app.refresh();
      await review();
    } catch (error) {
      if (!alive) return;
      page.replaceChildren(h("section", {class: "panel center-card"},
        h("h2", {}, "Processing did not finish"), h("p", {class: "error-text"}, error.message),
        h("div", {class: "actions"}, h("button", {type: "button", onclick: () => app.go("segment")}, "Back to drawing"),
          h("button", {type: "button", class: "primary", onclick: run}, "Try again"))));
    }
  }

  async function review() {
    const kase = app.kase, keys = panelKeys(app);
    const summary = await api.get("/case/processing");
    const grid = h("div", {class: "viewer-grid"}, h("div", {class: "loading"}, "Loading images…"));
    const readout = h("span", {class: "readout"});
    const liverToggle = h("input", {type: "checkbox", id: "show-liver"});
    const flagged = Object.values(summary.sequences).filter((entry) => entry.flags.length).length;

    page.className = "workspace";
    page.replaceChildren(
      h("aside", {class: "panel tools"},
        h("h3", {}, "Lesion on each sequence"),
        h("p", {class: flagged ? "warn-text" : "muted"}, flagged
          ? `${flagged} sequence(s) have warnings. Scroll through the lesion there and check the contour.`
          : "No warnings. Scroll through the lesion to check the contours."),
        keys.map((key) => {
          const entry = summary.sequences[key] || {origin: "drawn", flags: []};     // drawn on an additional sequence
          return h("div", {class: `qc${entry.flags.length ? " flagged" : ""}`, "data-sequence": key},
            h("div", {class: "qc-name"}, app.sequences[key]),
            h("div", {class: "muted"}, entry.origin === "drawn" ? "Drawn by you" : `Transferred, ${entry.stage}`),
            entry.flags.map((flag) => h("div", {class: "flag"}, sentence(flag))));
        }),
        h("label", {class: "check"}, liverToggle, "Show liver outline"),
        h("p", {class: "muted"}, "If a contour is misplaced, go back, redraw the lesion or draw it on another sequence, and process again.")),
      grid,
      h("div", {class: "bottom-bar"},
        h("button", {type: "button", onclick: () => app.go("segment")}, "Back to drawing"), readout,
        h("button", {type: "button", class: "primary", id: "continue", onclick: () => app.go("form")}, "Continue to inputs")));

    viewer = new Viewer(grid, {onReadout: (reading) => { readout.textContent = readoutText(reading); }});
    const panels = await loadPanels(app, keys);
    const masks = await Promise.all(keys.map((key) => api.bytes(summary.sequences[key] ? `/case/overlay/lesion/${key}` : "/case/mask")));
    if (!alive) return;
    viewer.setPanels(panels);
    const lesions = Object.fromEntries(keys.map((key, index) => [key, {data: new Uint8Array(masks[index]), color: LESION}]));
    const livers = {};
    keys.forEach((key) => viewer.setLayers(key, [lesions[key]]));

    liverToggle.addEventListener("change", async () => {
      try {
        for (const key of keys.filter((key) => liverToggle.checked && !livers[key])) {
          livers[key] = {data: new Uint8Array(await api.bytes(`/case/overlay/liver/${key}`)), color: LIVER, outlineOnly: true};
        }
        keys.forEach((key) => viewer.setLayers(key, liverToggle.checked ? [livers[key], lesions[key]] : [lesions[key]]));
      } catch (error) {
        app.error(error);
      }
    });

    // Start on the middle of the lesion as it was drawn.
    const drawn = viewer.port(kase.source), {nx, ny, nz} = drawn.volume, sum = [0, 0, 0];
    let count = 0;
    lesions[kase.source].data.forEach((value, p) => {
      if (!value) return;
      sum[0] += p % nx;
      sum[1] += Math.floor(p / nx) % ny;
      sum[2] += Math.floor(p / (nx * ny));
      count++;
    });
    if (count) viewer.setFocus(drawn.volume.toWorld(sum[0] / count, sum[1] / count, Math.min(nz - 1, Math.round(sum[2] / count))));
  }

  (app.kase.processed ? review() : run()).catch((error) => alive && app.error(error));
  return {get viewer() { return viewer; }, destroy: () => { alive = false; viewer?.destroy(); }};
}
