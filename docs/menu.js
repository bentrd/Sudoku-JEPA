// A single open menu. Navigation links and puzzle choices share the same controls.
let current = null;

function activateTab(tab) {
  for (const other of tab.parentElement.children) {
    other.setAttribute("aria-selected", String(other === tab));
    other.tabIndex = other === tab ? 0 : -1;
    const panel = document.getElementById(other.getAttribute("aria-controls"));
    panel.hidden = other !== tab;
    const choice = panel.querySelector('[aria-pressed=true]') || panel.firstElementChild;
    for (const item of panel.children) item.tabIndex = item === choice ? 0 : -1;
  }
}

function closeMenu(returnFocus = false) {
  if (!current) return;
  const {trigger, list} = current;
  current = null;
  list.hidden = true;
  trigger.setAttribute("aria-expanded", "false");
  if (returnFocus) trigger.focus({preventScroll: true});
}

function showMenu(trigger, last = false) {
  closeMenu();
  const list = document.getElementById(trigger.getAttribute("aria-controls"));
  const selected = list.querySelector('[aria-pressed=true]');
  if (selected) activateTab(document.getElementById(selected.parentElement.getAttribute("aria-labelledby")));
  const group = list.querySelector('[role=tabpanel]:not([hidden])') || list;
  const items = [...group.children];
  if (!items.length) return;
  current = {trigger, list};
  if (group === list) items.forEach(item => item.tabIndex = -1);
  trigger.setAttribute("aria-expanded", "true");
  list.hidden = false;
  const active = last ? items.at(-1) : selected || items[0];
  active.focus({preventScroll: true});
  list.scrollIntoView({block: "nearest"});
  active.scrollIntoView({block: "nearest"});
}

for (const trigger of document.querySelectorAll(".trigger")) {
  const list = document.getElementById(trigger.getAttribute("aria-controls"));
  trigger.addEventListener("click", () => {
    if (trigger === current?.trigger) closeMenu(true);
    else showMenu(trigger);
  });
  trigger.addEventListener("keydown", event => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      showMenu(trigger, event.key === "ArrowUp");
    }
  });
  list.addEventListener("click", event => {
    const tab = event.target.closest('[role=tab]');
    if (tab) activateTab(tab);
    else if (event.target.closest("button, a")) closeMenu(true);
  });
  list.addEventListener("keydown", event => {
    const group = event.target.parentElement;
    const items = [...group.children];
    const index = items.indexOf(document.activeElement);
    const tabs = group.matches('[role=tablist]');
    const columns = getComputedStyle(group).gridTemplateColumns.split(" ").length;
    const offsets = {ArrowDown: columns, ArrowUp: -columns, ArrowRight: 1, ArrowLeft: -1};
    let next;
    if (tabs && ["ArrowUp", "ArrowDown"].includes(event.key)) {
      event.preventDefault();
      list.querySelector('[role=tabpanel]:not([hidden]) [tabindex="0"]')?.focus();
      return;
    }
    if (group.matches('[role=tabpanel]') && event.key === "ArrowUp" && index < columns) {
      event.preventDefault();
      list.querySelector('[aria-selected=true]').focus();
      return;
    }
    if (event.key in offsets) next = (index + offsets[event.key] + items.length) % items.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = items.length - 1;
    else if (event.key === " " && event.target instanceof HTMLAnchorElement) {
      event.preventDefault();
      event.target.click();
      return;
    } else return;
    event.preventDefault();
    if (items[next].disabled) return;
    if (tabs) activateTab(items[next]);
    else if (group !== list) items.forEach((item, i) => item.tabIndex = i === next ? 0 : -1);
    items[next].focus();
  });
}

document.addEventListener("keydown", event => {
  if (!current) return;
  if (event.key === "Escape") {
    event.preventDefault();
    closeMenu(true);
  } else if (event.key === "Tab" && current.list.matches('[role=menu]')) closeMenu(true);
});
document.addEventListener("pointerdown", event => {
  if (current && !current.trigger.parentElement.contains(event.target)) closeMenu();
});
document.addEventListener("focusin", event => {
  if (current && !current.trigger.parentElement.contains(event.target)) closeMenu();
});
