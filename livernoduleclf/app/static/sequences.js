// Step 2: say which volume is which sequence, starting from the backend's suggestion.

import {api} from "./api.js";
import {fixed, h} from "./dom.js";

export function showSequences(root, app) {
  const kase = app.kase, required = app.model.sequences;
  const mapping = {...kase.suggested, ...kase.mapping};
  let source = kase.source || (required.includes("aphe") ? "aphe" : required[0]);
  const slots = h("div", {class: "slots"});
  const grid = h("div", {class: "volume-grid"});
  const hint = h("span", {class: "muted"});
  const next = h("button", {type: "button", class: "primary", id: "continue"}, "Continue to drawing");

  const needed = () => [...new Set([...required, source])];
  const thumbnail = (id) => h("img", {class: "thumb", src: api.url(`/case/volumes/${id}/thumbnail`), alt: "", draggable: "false"});
  const title = (volume) => volume.name + (volume.part ? ` [${volume.part}]` : "");

  function assign(sequence, id) {
    if (id) mapping[sequence] = id;
    else delete mapping[sequence];
    render();
  }

  function render() {
    const sequences = needed();
    const used = sequences.map((sequence) => mapping[sequence]).filter(Boolean);
    const repeated = used.some((id, index) => used.indexOf(id) !== index);
    const missing = sequences.filter((sequence) => !mapping[sequence]);

    slots.replaceChildren(...sequences.map((sequence) => {
      const select = h("select", {"data-sequence": sequence, onchange: (event) => assign(sequence, event.target.value)},
        h("option", {value: ""}, "— not assigned —"),
        ...kase.volumes.map((volume) => h("option", {value: volume.id, selected: mapping[sequence] === volume.id},
          `${title(volume)}${volume.time ? `  ·  ${volume.time}` : ""}`)));
      const row = h("div", {class: `slot${mapping[sequence] ? "" : " empty"}`},
        mapping[sequence] ? thumbnail(mapping[sequence]) : h("div", {class: "thumb placeholder"}, "drop here"),
        h("div", {class: "slot-body"},
          h("div", {class: "slot-name"}, app.sequences[sequence],
            required.includes(sequence) && h("span", {class: "tag"}, "required"),
            sequence === source && h("span", {class: "tag draw"}, "drawing")),
          select));
      row.addEventListener("dragover", (event) => { event.preventDefault(); row.classList.add("over"); });
      row.addEventListener("dragleave", () => row.classList.remove("over"));
      row.addEventListener("drop", (event) => { event.preventDefault(); assign(sequence, event.dataTransfer.getData("text/plain")); });
      return row;
    }));

    grid.replaceChildren(...kase.volumes.map((volume) => {
      const roles = sequences.filter((sequence) => mapping[sequence] === volume.id);
      const [nx, ny, nz] = volume.size, [sx, sy, sz] = volume.spacing;
      return h("div", {class: `volume-card${roles.length ? " used" : ""}`, draggable: "true",
                       ondragstart: (event) => event.dataTransfer.setData("text/plain", volume.id)},
        thumbnail(volume.id),
        h("div", {class: "volume-name", title: title(volume)}, title(volume)),
        h("div", {class: "volume-meta"}, volume.time || "time not recorded"),
        h("div", {class: "volume-meta"}, `${nx} × ${ny} × ${nz}`),
        h("div", {class: "volume-meta"}, `${fixed(sx, 2)} × ${fixed(sy, 2)} × ${fixed(sz, 1)} mm`),
        volume.meta.contrast?.agent && h("div", {class: "volume-meta"}, `contrast: ${volume.meta.contrast.agent}`),
        h("div", {class: "roles"}, roles.map((sequence) => h("span", {class: "tag draw"}, app.sequences[sequence]))));
    }));

    next.disabled = missing.length > 0 || repeated;
    hint.textContent = repeated ? "One volume is assigned to two sequences."
      : missing.length ? `Still to assign: ${missing.map((sequence) => app.sequences[sequence]).join(", ")}.`
      : "Check the assignment, then continue. Liver segmentation starts in the background.";
  }

  next.addEventListener("click", async () => {
    next.disabled = true;
    try {
      const sequences = needed();
      await api.post("/case/mapping", {mapping: Object.fromEntries(sequences.map((sequence) => [sequence, mapping[sequence]])), source});
      await app.go("segment");
    } catch (error) {
      app.error(error);
      render();
    }
  });

  const drawOn = h("select", {id: "source", onchange: (event) => { source = event.target.value; render(); }},
    h("optgroup", {label: "Required by the model"},
      required.map((sequence) => h("option", {value: sequence, selected: sequence === source}, app.sequences[sequence]))),
    h("optgroup", {label: "Additional sequence"},
      Object.keys(app.sequences).filter((sequence) => !required.includes(sequence))
        .map((sequence) => h("option", {value: sequence, selected: sequence === source}, app.sequences[sequence]))));

  render();
  root.append(h("div", {class: "page sequences"},
    h("section", {class: "panel slots-panel"},
      h("h2", {}, "Sequences"),
      h("p", {class: "muted"}, "Pre-filled from series names and acquisition order. Change a slot with its list, or drag a volume onto it."),
      h("label", {class: "field-row"}, h("span", {}, "Draw the lesion on"), drawOn),
      slots),
    h("section", {class: "panel volumes-panel"}, h("h2", {}, `Volumes in the study (${kase.volumes.length})`), grid),
    h("div", {class: "bottom-bar"}, h("button", {type: "button", onclick: () => app.go("case")}, "Back"), hint, next)));
}
