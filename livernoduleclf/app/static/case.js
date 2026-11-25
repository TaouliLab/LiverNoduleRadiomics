// Step 1: choose the model and the study folder, and scan it.

import {api, follow} from "./api.js";
import {folderChooser} from "./browse.js";
import {computeNote, h, progressBar} from "./dom.js";

// Models that take the same inputs are one choice; the classifier is chosen within it.
function inputSets(models) {
  const sets = new Map();
  for (const model of models) {
    if (!sets.has(model.label)) sets.set(model.label, {label: model.label, variants: []});
    sets.get(model.label).variants.push(model);
  }
  return [...sets.values()];
}

function summary(model) {
  const {radiomic = 0, clinical = 0, semantic = 0} = model.inputs;
  const parts = [];
  if (radiomic) parts.push(`${radiomic} radiomic feature${radiomic > 1 ? "s" : ""} measured on the lesion`);
  if (clinical) parts.push(`${clinical} clinical variable${clinical > 1 ? "s" : ""}`);
  if (semantic) parts.push(`${semantic} imaging finding${semantic > 1 ? "s" : ""}`);
  return parts.join(" · ");
}

export function showCase(root, app) {
  const sets = inputSets(app.models);
  let selected = app.kase?.model || app.models[0]?.name;
  const cards = h("div", {class: "model-list"});
  const side = h("section", {class: "panel"});
  const choose = (name) => { selected = name; renderModels(); renderSide(); };

  function renderModels() {
    cards.replaceChildren(...sets.map((set) => {
      const current = set.variants.find((model) => model.name === selected), shown = current || set.variants[0];
      return h("label", {class: `model-card${current ? " selected" : ""}`},
        h("input", {type: "radio", name: "model", checked: Boolean(current), onchange: () => choose(shown.name)}),
        h("div", {class: "model-body"},
          h("div", {class: "model-title"}, set.label, shown.provisional && h("span", {class: "badge provisional"}, "Provisional")),
          h("div", {class: "muted"}, summary(shown)),
          h("div", {class: "chips"}, shown.sequences.length
            ? shown.sequences.map((sequence) => h("span", {class: "chip"}, app.sequences[sequence]))
            : h("span", {class: "chip plain"}, "No images needed")),
          current && set.variants.length > 1 && h("div", {class: "classifier-row"},
            h("span", {class: "muted"}, "Classifier"),
            h("div", {class: "segmented", id: "classifier"}, set.variants.map((model) =>
              h("button", {type: "button", class: model.name === selected ? "selected" : "", "data-model": model.name,
                           onclick: (event) => { event.preventDefault(); choose(model.name); }}, model.classifier || model.title))))));
    }));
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
        h("p", {class: "muted"}, "This model needs no images: no study folder and no drawing. Continue to enter its inputs."),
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
  const guide = [["Choose", "the model and, for a model that reads images, the folder of the MRI exam."],
                 ["Draw", "the lesion on one sequence. It is transferred to the other sequences for you."],
                 ["Check", "the transferred contours, then enter the clinical values and imaging findings."],
                 ["Read", "the probability of malignancy and what moved it, and save the report."]];
  root.append(h("div", {class: "page two-column"},
    h("section", {class: "panel"}, h("h2", {}, "Model"),
      h("p", {class: "muted"}, "Choose what the prediction is based on. Models without images need no study folder and no drawing."),
      cards), side,
    app.compute && !app.compute.fast ? h("section", {class: "guide-note"}, computeNote(app.compute)) : "",
    h("section", {class: "guide"}, guide.map(([verb, rest], index) =>
      h("div", {class: "guide-step"}, h("span", {class: "guide-number"}, String(index + 1)),
        h("p", {}, h("b", {}, verb), ` ${rest}`))))));
}
