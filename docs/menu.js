// A single open menu. Navigation links and puzzle choices share the same controls.
let current = null;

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
  const items = [...list.children];
  if (!items.length) return;
  current = {trigger, list};
  items.forEach(item => item.tabIndex = -1);
  trigger.setAttribute("aria-expanded", "true");
  list.hidden = false;
  const choice = list.querySelector('[aria-checked="true"]');
  const active = last ? items.at(-1) : choice || items[0];
  active.focus({preventScroll: true});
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
    if (event.target.closest("button, a")) closeMenu(true);
  });
  list.addEventListener("keydown", event => {
    const items = [...list.children];
    const index = items.indexOf(document.activeElement);
    const columns = getComputedStyle(list).gridTemplateColumns.split(" ").length;
    const offsets = {ArrowDown: columns, ArrowUp: -columns, ArrowRight: 1, ArrowLeft: -1};
    let next;
    if (event.key in offsets) next = (index + offsets[event.key] + items.length) % items.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = items.length - 1;
    else if (event.key === " " && event.target instanceof HTMLAnchorElement) {
      event.preventDefault();
      event.target.click();
      return;
    } else return;
    event.preventDefault();
    items[next].focus();
  });
}

document.addEventListener("keydown", event => {
  if (!current) return;
  if (event.key === "Escape") {
    event.preventDefault();
    closeMenu(true);
  } else if (event.key === "Tab") closeMenu(true);
});
document.addEventListener("pointerdown", event => {
  if (current && !current.trigger.parentElement.contains(event.target)) closeMenu();
});
document.addEventListener("focusin", event => {
  if (current && !current.trigger.parentElement.contains(event.target)) closeMenu();
});
