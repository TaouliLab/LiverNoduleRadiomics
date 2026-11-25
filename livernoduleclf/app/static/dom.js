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
  const element = h("div", {class: "progress"}, h("div", {class: "bar"}, fill), text);
  return {
    element,
    set(job, waiting = "Waiting to start") {
      const queued = job.state === "queued";
      fill.style.width = `${Math.round(100 * job.progress)}%`;
      fill.classList.toggle("indeterminate", queued);
      text.textContent = queued ? waiting : job.message;
    },
  };
}

export function fixed(value, digits = 1) {
  return Number(value).toFixed(digits);
}
