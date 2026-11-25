// Step 6: the prediction, its explanation figures, and saving the case's files.

import {api} from "./api.js";
import {folderChooser} from "./browse.js";
import {fixed, h} from "./dom.js";

const HANDLING = {missing: "left missing; the model accounts for missing values", estimated: "estimated from the other inputs"};
const percent = (value) => `${fixed(100 * value, 1)}%`;

export async function showResult(root, app) {
  const result = await api.get("/case/result");
  const stamp = encodeURIComponent(result.created);     // a new prediction must not show the previous figures
  const figure = (name, alt) => h("img", {class: "figure", src: `${api.url(`/case/files/${name}`)}&v=${stamp}`, alt});
  // The two thresholds that separate the low, intermediate and high risk groups.
  const thresholds = ["rule_out", "rule_in"].filter((name) => name in result.thresholds)
    .map((name) => `${name.replace("_", "-")} ${percent(result.thresholds[name])}`).join(", ");
  const flagged = Object.entries(result.masks).filter(([, mask]) => mask.flags.length);
  const destination = h("input", {type: "text", id: "destination", placeholder: "/path/to/folder", spellcheck: "false", autocomplete: "off"});
  const chooser = h("div", {hidden: true});
  const saved = h("div", {class: "saved", id: "saved"});
  const saving = h("div", {class: "save-box", hidden: true},
    h("p", {class: "muted"}, "Choose the folder to copy the result files, report and masks into. A sub-folder named after this case is created there."),
    h("div", {class: "path-row"}, destination,
      h("button", {type: "button", onclick: () => {
        if (chooser.hidden) chooser.replaceChildren(folderChooser(destination.value.trim(), (picked) => { destination.value = picked; chooser.hidden = true; }, (error) => app.error(error)));
        chooser.hidden = !chooser.hidden;
      }}, "Browse…"),
      h("button", {type: "button", class: "primary", id: "export", onclick: async () => {
        if (!destination.value.trim()) return app.error("Enter or choose the destination folder.");
        try {
          const copied = await api.post("/case/export", {folder: destination.value.trim()});
          saved.textContent = `Saved to ${copied.folder}`;
          app.clearError();
        } catch (error) {
          app.error(error);
        }
      }}, "Copy here")),
    chooser);

  root.append(h("div", {class: "page result"},
    h("div", {class: "research-notice"}, "Research use only — not for clinical decisions."),
    h("div", {class: "result-columns"},
      h("div", {class: "result-main"},
        h("section", {class: "panel headline"},
          h("div", {class: "headline-main"},
            h("div", {},
              h("div", {class: "muted"}, "Predicted probability of malignancy"),
              h("div", {class: "probability", id: "probability"}, percent(result.probability))),
            h("div", {},
              h("div", {class: `risk ${result.risk_group}`, id: "risk-group"}, `${result.risk_group.charAt(0).toUpperCase()}${result.risk_group.slice(1)} risk group`),
              thresholds && h("div", {class: "muted"}, `Risk group thresholds: ${thresholds}`))),
          h("div", {class: "model-line"}, h("span", {class: "muted"}, "Model"),
            h("span", {}, result.model.classifier ? `${result.model.label} · ${result.model.classifier}` : result.model.label),
            /provisional/i.test(result.model.status) && h("span", {class: "badge provisional"}, "Provisional model: for software testing only"))),
        h("section", {class: "panel light"}, figure("probability.png", "Probability bar")),
        h("section", {class: "panel light"}, figure("waterfall.png", "Contribution of each input to the prediction"))),
      h("div", {class: "result-side"},
        h("section", {class: "panel"}, h("h3", {}, "Inputs not provided"),
          result.not_provided.length
            ? h("ul", {class: "plain-list", id: "not-provided"}, result.not_provided.map((item) =>
                h("li", {}, h("b", {}, item.label), h("span", {class: "muted"}, ` — ${HANDLING[item.handling]}`))))
            : h("p", {class: "muted"}, "All clinical and imaging inputs of the model were provided.")),
        Object.keys(result.masks).length > 0 && h("section", {class: "panel"}, h("h3", {}, "Lesion masks"),
          flagged.length
            ? h("ul", {class: "plain-list"}, flagged.map(([sequence, mask]) =>
                h("li", {class: "flag"}, h("b", {}, app.sequences[sequence]), `: ${mask.flags.join("; ")}`)))
            : h("p", {class: "muted"}, "No warnings from the lesion transfer.")),
        h("section", {class: "panel"}, h("h3", {}, "Files"),
          h("p", {class: "muted"}, "Results are already written to the case folder:"),
          h("p", {class: "path"}, result.folder),
          h("div", {class: "actions"},
            h("a", {class: "button", href: api.url("/case/files/report.pdf"), target: "_blank", rel: "noopener"}, "Open report (PDF)"),
            h("button", {type: "button", id: "save-results", onclick: () => { saving.hidden = !saving.hidden; }}, "Save results…"),
            h("button", {type: "button", id: "new-case", onclick: async () => {
              try {
                await api.remove("/case");
                app.kase = null;
                app.volumes.clear();
                await app.go("case");
              } catch (error) {
                app.error(error);
              }
            }}, "New case")),
          saving, saved)))));
}
