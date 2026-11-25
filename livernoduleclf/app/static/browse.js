// Folder chooser. The page cannot read local paths, so the backend lists the folders of the machine it runs on.

import {api} from "./api.js";
import {h} from "./dom.js";

// Returns the chooser element; `onPick(path)` is called when the user confirms a folder.
export function folderChooser(start, onPick, onError) {
  const here = h("div", {class: "chooser-path"});
  const list = h("div", {class: "chooser-list"});
  const count = h("span", {class: "muted"});
  let current = null;

  async function open(path) {
    let listing;
    try {
      listing = await api.get(`/browse?path=${encodeURIComponent(path || "")}`);
    } catch (error) {
      if (current === null && path) return open("");     // an unusable starting point: begin at the home folder
      return onError(error);
    }
    current = listing.path;
    here.textContent = listing.path;
    count.textContent = `${listing.folders.length} folder(s), ${listing.files} file(s) here`;
    const separator = listing.path.includes("\\") ? "\\" : "/";
    list.replaceChildren(
      listing.parent && h("button", {type: "button", class: "chooser-row up", onclick: () => open(listing.parent)}, "↑  Up one level"),
      ...listing.folders.map((name) => h("button", {type: "button", class: "chooser-row",
        onclick: () => open(listing.path.replace(/[\\/]$/, "") + separator + name)}, name)));
    list.scrollTop = 0;
  }

  open(start);
  return h("div", {class: "chooser"}, here, list,
    h("div", {class: "chooser-foot"}, count, h("button", {type: "button", class: "primary", onclick: () => current && onPick(current)}, "Use this folder")));
}
