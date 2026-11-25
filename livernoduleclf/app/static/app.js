// Page controller: session state, the step indicator, the error banner, and switching between screens.

import {api, ApiError} from "./api.js";
import {h} from "./dom.js";
import {showCase} from "./case.js";
import {showSequences} from "./sequences.js";
import {showSegment} from "./segment.js";
import {showProcess} from "./process.js";
import {showForm} from "./form.js";
import {showResult} from "./result.js";
import {Volume} from "./viewer.js";

const STEPS = [["case", "Case", showCase], ["sequences", "Sequences", showSequences], ["segment", "Segment", showSegment],
               ["process", "Process", showProcess], ["form", "Inputs", showForm], ["result", "Result", showResult]];
const IMAGE_STEPS = ["sequences", "segment", "process"];
const root = document.getElementById("screen");
const banner = document.getElementById("banner");

export const app = {
  sequences: {},        // sequence key -> display name
  models: [],
  kase: null,           // the open case as the server describes it
  compute: null,        // what liver segmentation runs on: {name, fast, advice}
  step: "case",
  screen: null,         // the current screen's {leave, destroy} hooks, if it has any
  volumes: new Map(),   // volume id -> Volume, kept while the case is open

  get model() {
    return this.models.find((model) => model.name === this.kase?.model) || null;
  },

  async refresh() {
    this.kase = await api.get("/case");
    return this.kase;
  },

  async volume(id) {
    if (!this.volumes.has(id)) {
      const [header, voxels] = await Promise.all([api.get(`/case/volumes/${id}`), api.bytes(`/case/volumes/${id}/voxels`)]);
      this.volumes.set(id, new Volume(header, voxels));
    }
    return this.volumes.get(id);
  },

  // A step can be opened once the case holds what it needs.
  reachable(step) {
    const kase = this.kase, images = this.model?.sequences.length > 0;
    if (step === "case") return true;
    if (!kase) return false;
    if (IMAGE_STEPS.includes(step) && !images) return false;
    if (step === "sequences") return kase.volumes.length > 0;
    if (step === "segment") return Boolean(kase.source);
    if (step === "process") return kase.has_mask;
    if (step === "form") return images ? kase.processed : true;
    return kase.has_result;
  },

  async go(step) {
    try {
      if (this.screen?.leave) await this.screen.leave();
      if (this.kase) {
        await api.post("/case/step", {step});
        await this.refresh();
      }
      this.screen?.destroy?.();
      this.screen = null;
      this.step = step;
      root.replaceChildren();
      renderHeader();
      this.screen = await STEPS.find(([name]) => name === step)[2](root, this) || null;
    } catch (error) {
      this.error(error);
    }
    renderHeader();
  },

  error(error) {
    const text = error instanceof ApiError || typeof error === "string" ? String(error.message || error)
      : `Something went wrong in the page: ${error.message}`;
    document.getElementById("banner-text").textContent = text;
    banner.hidden = false;
  },

  clearError() {
    banner.hidden = true;
  },
};

function renderHeader() {
  const model = app.model, images = model ? model.sequences.length > 0 : true;
  const position = STEPS.findIndex(([name]) => name === app.step);
  document.getElementById("steps").replaceChildren(...STEPS.map(([name, label], index) => {
    const skipped = IMAGE_STEPS.includes(name) && !images;
    const state = name === app.step ? "current" : skipped ? "skipped" : index < position ? "done" : "todo";
    const open = name !== app.step && app.reachable(name);
    return h("li", {class: `step ${state}${open ? " open" : ""}`, onclick: () => open && app.go(name)},
      h("span", {class: "step-number"}, state === "done" ? "✓" : String(index + 1)), h("span", {class: "step-label"}, label));
  }));
  document.getElementById("model-chip").replaceChildren(...(model ? [
    h("span", {class: "model-name", title: model.label}, model.label),
    model.classifier && h("span", {class: "chip"}, model.classifier),
    model.provisional ? h("span", {class: "badge provisional"}, "Provisional model") : "",
  ] : []));
}

document.getElementById("banner-close").addEventListener("click", () => app.clearError());
window.addEventListener("unhandledrejection", (event) => app.error(event.reason));

try {
  const session = await api.get("/session");
  Object.assign(app, {sequences: session.sequences, models: session.models, kase: session.case, compute: session.compute});
  document.getElementById("version").textContent = `v${session.version}`;
  window.livernoduleclf = app;     // handle for the browser console and automated tests
  await app.go(app.kase && app.reachable(app.kase.step) ? app.kase.step : "case");
} catch (error) {
  root.replaceChildren(h("div", {class: "panel center-card"}, h("h2", {}, "Cannot open the app"), h("p", {}, error.message)));
}
