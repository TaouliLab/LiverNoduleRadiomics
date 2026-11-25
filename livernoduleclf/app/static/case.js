// Step 1: choose the model and the study folder, and scan it.

import {api, follow} from "./api.js";
import {folderChooser} from "./browse.js";
import {h, progressBar} from "./dom.js";

export function showCase(root, app) {
  let selected = app.kase?.model || app.models[0]?.name;
  const cards = h("div", {class: "model-list"});
  const side = h("section", {class: "panel"});

  function renderModels() {
    cards.replaceChildren(...app.models.map((model) =>
      h("label", {class: `model-card${model.name === selected ? " selected" : ""}`},
        h("input", {type: "radio", name: "model", checked: model.name === selected,
                    onchange: () => { selected = model.name; renderModels(); renderSide(); }}),
        h("div", {class: "model-body"},
          h("div", {class: "model-title"}, model.title, model.provisional && h("span", {class: "badge provisional"}, "Provisional")),
          model.description && h("div", {class: "muted"}, model.description),
          h("div", {class: "chips"}, model.sequences.length
            ? model.sequences.map((sequence) => h("span", {class: "chip"}, app.sequences[sequence]))
            : h("span", {class: "chip plain"}, "No images needed"))))));
  }

  // The open case is reused only while it is untouched; otherwise a new one starts and the old stays on disk.
  async function freshCase() {
    if (!app.kase || app.kase.model !== selected || app.kase.volumes.length || app.kase.has_result) {
      app.kase = await api.post("/case", {model: selected});
      app.volumes.clear();
    }
  }

  function renderSide() {
    const model = app.models.find((candidate) => candidate.name === selected);
    if (!model) {
      side.replaceChildren(h("h2", {}, "No model found"),
        h("p", {class: "muted"}, "There are no model bundles in the models folder. Start the app with --models-dir pointing to them."));
      return;
    }
    if (!model.sequences.length) {
      side.replaceChildren(h("h2", {}, "Inputs"),
        h("p", {class: "muted"}, "This model uses clinical and imaging-report inputs only. No study folder is needed."),
        h("div", {class: "actions"}, h("button", {type: "button", class: "primary", id: "continue", onclick: async () => {
          await freshCase();
          app.go("form");
        }}, "Continue")));
      return;
    }
    const loaded = app.kase?.model === selected && app.kase.volumes.length > 0;
    const path = h("input", {type: "text", id: "folder", placeholder: "/path/to/study", spellcheck: "false", autocomplete: "off"});
    const chooser = h("div", {hidden: true});
    const bar = progressBar();
    const scan = h("button", {type: "button", class: "primary", id: "scan"}, "Scan folder");
    const cancel = h("button", {type: "button", hidden: true}, "Cancel");
    bar.element.hidden = true;

    scan.addEventListener("click", async () => {
      if (!path.value.trim()) return app.error("Enter the path of the study folder, or choose it with Browse.");
      app.clearError();
      scan.disabled = true;
      try {
        await freshCase();
        let job = await api.post("/case/scan", {folder: path.value.trim()});
        bar.element.hidden = cancel.hidden = false;
        cancel.onclick = () => api.post(`/jobs/${job.id}/cancel`);
        job = await follow(job, (update) => bar.set(update));
        if (job.state === "done") return app.go("sequences");
      } catch (error) {
        app.error(error);
      }
      scan.disabled = false;
      bar.element.hidden = cancel.hidden = true;
    });

    side.replaceChildren(
      h("h2", {}, "Study folder"),
      h("p", {class: "muted"}, "A folder with the DICOM files of one MRI exam (sub-folders are searched), or a folder of converted volumes (.nii, .nii.gz, .nrrd)."),
      h("div", {class: "path-row"}, path,
        h("button", {type: "button", id: "browse", onclick: () => {
          if (chooser.hidden) chooser.replaceChildren(folderChooser(path.value.trim(), (picked) => { path.value = picked; chooser.hidden = true; }, (error) => app.error(error)));
          chooser.hidden = !chooser.hidden;
        }}, "Browse…")),
      chooser,
      h("div", {class: "actions"}, scan, cancel,
        loaded && h("button", {type: "button", onclick: () => app.go("sequences")}, `Keep the ${app.kase.volumes.length} volumes already loaded`)),
      bar.element);
  }

  renderModels();
  renderSide();
  root.append(h("div", {class: "page two-column"},
    h("section", {class: "panel"}, h("h2", {}, "Model"), cards), side));
}
