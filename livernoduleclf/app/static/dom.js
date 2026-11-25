// Small DOM helpers. Text always goes in as text nodes, so series descriptions cannot inject markup.

export function h(tag, props = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (name === "class") element.className = value;
    else if (name.startsWith("on")) element.addEventListener(name.slice(2), value);
    else if (value === true) element.setAttribute(name, "");
    else if (value !== false && value != null) element.setAttribute(name, value);
  }
  element.append(...children.flat(Infinity).filter((child) => child != null && child !== false));
  return element;
}

// A labelled progress bar; `set` takes a job snapshot from the server.
export function progressBar() {
  const fill = h("div", {class: "bar-fill"});
  const text = h("div", {class: "bar-text"});
  const clock = h("div", {class: "bar-clock"});
  const element = h("div", {class: "progress"}, h("div", {class: "bar"}, fill), h("div", {class: "bar-line"}, text, clock));
  const started = Date.now();
  return {
    element,
    // A queued job shows the progress of the job it waits for, when the server reports one.
    set(job, waiting = "Waiting to start") {
      const queued = job.state === "queued", shown = queued && job.waiting_for?.message ? job.waiting_for : job;
      fill.style.width = `${Math.round(100 * shown.progress)}%`;
      fill.classList.toggle("indeterminate", queued && !job.waiting_for?.message);
      text.textContent = queued && !job.waiting_for?.message ? waiting : shown.message;
      const seconds = Math.floor((Date.now() - started) / 1000);
      clock.textContent = seconds >= 5 ? `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}` : "";
    },
  };
}

// What liver segmentation runs on; a warning when it is the processor, with what to do about it.
export function computeNote(compute) {
  if (!compute) return "";
  return compute.fast
    ? h("p", {class: "compute"}, "Liver segmentation runs on the graphics card: ", h("b", {}, compute.name), ".")
    : h("p", {class: "compute slow"}, h("b", {}, "Slow: no graphics card in use. "), compute.advice);
}

export function fixed(value, digits = 1) {
  return Number(value).toFixed(digits);
}
