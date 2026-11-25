// Step 5: clinical and imaging-report inputs, generated from the model's field list.
//
// Raw entries go to the backend as they are. Derived scores (FIB-4, MELD 3.0, ...) are previewed by asking the
// backend, which computes them with the same code the prediction uses.

import {api} from "./api.js";
import {fixed, h} from "./dom.js";

const GROUPS = [["clinical", "Clinical"], ["semantic", "Imaging findings"]];

export function showForm(root, app) {
  const fields = app.model.form, byName = Object.fromEntries(fields.map((field) => [field.name, field]));
  const values = Object.fromEntries(fields.map((field) => [field.name, app.kase.values[field.name] ?? null]));
  const scores = fields.filter((field) => field.derived_from.length);
  const mirrors = [];           // read-only echoes of inputs that are entered elsewhere on the page
  const previews = {};
  let timer = 0;

  function changed() {
    for (const mirror of mirrors) mirror();
    clearTimeout(timer);
    timer = setTimeout(preview, 250);
  }

  async function preview() {
    let computed;
    try {
      computed = await api.post("/case/derive", {values});
    } catch (error) {
      return app.error(error);
    }
    for (const score of scores) {
      const missing = score.derived_from.filter((name) => values[name] === null).map((name) => byName[name].label);
      const typed = values[score.name] !== null, value = computed[score.name];
      previews[score.name].replaceChildren(
        h("span", {class: "preview-label"}, "Computed from the inputs"),
        h("span", {class: `preview-value${value === null ? " none" : ""}`, "data-score": score.name}, value === null ? "—" : fixed(value, 2)),
        h("span", {class: "muted"}, typed ? "not used: the typed score takes precedence"
          : value !== null ? "used for the prediction"
          : missing.length ? `still needs ${missing.join(", ")}` : "cannot be computed from these values"));
    }
  }

  function numberInput(field) {
    const [low, high] = field.limits;
    const input = h("input", {type: "number", step: "any", id: `field-${field.name}`, placeholder: "not provided", value: values[field.name] ?? ""});
    const warning = h("div", {class: "range-warning"});
    const check = () => {
      const value = values[field.name], outside = value !== null && ((low != null && value < low) || (high != null && value > high));
      warning.textContent = outside ? `Outside the usual range (${low} to ${high}${field.unit ? ` ${field.unit}` : ""}). Check the value and its unit.` : "";
    };
    input.addEventListener("input", () => {
      values[field.name] = input.value.trim() === "" || Number.isNaN(Number(input.value)) ? null : Number(input.value);
      check();
      changed();
    });
    check();
    return [h("div", {class: "input-unit"}, input, field.unit && h("span", {class: "unit"}, field.unit)), warning];
  }

  function choiceInput(field) {
    if (field.kind === "category") {
      return h("select", {id: `field-${field.name}`, onchange: (event) => { values[field.name] = event.target.value || null; changed(); }},
        h("option", {value: ""}, "not provided"),
        field.choices.map((choice) => h("option", {value: choice, selected: values[field.name] === choice}, choice)));
    }
    const buttons = field.choices.map((choice) => h("button", {type: "button", "data-choice": choice, onclick: () => {
      values[field.name] = values[field.name] === choice ? null : choice;      // a second click clears the answer
      show();
      changed();
    }}, choice));
    const state = h("span", {class: "muted"});
    const show = () => {
      for (const button of buttons) button.classList.toggle("selected", values[field.name] === button.dataset.choice);
      state.textContent = values[field.name] === null ? "not provided" : "";
    };
    show();
    return h("div", {class: "choice-row"}, h("div", {class: "segmented", id: `field-${field.name}`}, buttons), state);
  }

  const entry = (field) => h("div", {class: "field", "data-field": field.name},
    h("label", {for: `field-${field.name}`}, field.label), field.kind === "number" ? numberInput(field) : choiceInput(field));

  function scoreCard(score) {
    previews[score.name] = h("div", {class: "preview"});
    return h("div", {class: "score-card", "data-score-card": score.name},
      h("div", {class: "score-title"}, score.label),
      h("p", {class: "muted"}, `Enter the inputs below and ${score.label} is computed for you, or type the score itself. Either is enough.`),
      h("div", {class: "field-grid"}, score.derived_from.map((name) => {
        const part = byName[name];
        if (part.needed_for === score.label) return entry(part);
        const echo = h("span", {class: "mirror-value"});          // this input has its own field elsewhere on the page
        mirrors.push(() => { echo.textContent = values[name] === null ? "not provided" : `${values[name]}${part.unit ? ` ${part.unit}` : ""}`; });
        return h("div", {class: "field mirror"}, h("label", {}, part.label), echo, h("div", {class: "muted"}, "entered in its own field"));
      })),
      previews[score.name],
      h("div", {class: "field direct"}, h("label", {for: `field-${score.name}`}, `Or type ${score.label}`), numberInput(score)));
  }

  const columns = GROUPS.map(([group, heading]) => {
    const own = fields.filter((field) => field.group === group);
    const plain = own.filter((field) => !field.derived_from.length && !field.needed_for);
    if (!own.length) return null;
    return h("section", {class: "panel"}, h("h2", {}, heading),
      h("div", {class: "field-grid"}, plain.map(entry)),
      own.filter((field) => field.derived_from.length).map(scoreCard));
  });

  const submit = h("button", {type: "button", class: "primary", id: "predict", onclick: async () => {
    submit.disabled = true;
    try {
      await api.post("/case/predict", {values});
      await app.go("result");
    } catch (error) {
      app.error(error);
      submit.disabled = false;
    }
  }}, "Calculate risk");

  root.append(h("div", {class: "page form"},
    h("div", {class: "form-columns"}, columns),
    h("div", {class: "bottom-bar"},
      h("button", {type: "button", onclick: () => app.go(app.model.sequences.length ? "process" : "case")}, "Back"),
      h("span", {class: "muted"}, "Every field may be left empty. Missing inputs are reported with the result."), submit)));
  for (const mirror of mirrors) mirror();
  preview();
  return {destroy: () => clearTimeout(timer)};
}
