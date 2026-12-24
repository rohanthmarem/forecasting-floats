(() => {
  const previousLinks = {
    "#the-june-only-replay": "#the-2021-replay",
    "#back-to-2021-and-one-buoy": "#the-2021-replay",
    "#why-we-changed-the-score": "#testing-two-more-years",
    "#a-tie-on-hidden-data": "#testing-two-more-years",
    "#the-first-replay": "#a-messy-dry-run",
  };
  if (previousLinks[location.hash]) location.replace(previousLinks[location.hash]);
  const main = document.querySelector("main");
  const wide = window.matchMedia("(min-width: 1180px)");
  const notes = [...document.querySelectorAll(".sn")].map((note) => ({
    note,
    mark: document.getElementById(note.id.replace("note", "ref")),
  }));

  function placeNotes() {
    let floor = 0;
    for (const { note, mark } of notes) {
      if (!wide.matches) {
        note.style.top = "";
        mark.setAttribute("aria-expanded", String(note.classList.contains("open")));
        continue;
      }
      mark.removeAttribute("aria-expanded");
      const top = Math.max(floor, mark.getBoundingClientRect().top - main.getBoundingClientRect().top - 2);
      note.style.top = `${top}px`;
      floor = top + note.offsetHeight + 18;
    }
  }

  for (const { note, mark } of notes) {
    mark.setAttribute("aria-controls", note.id);
    mark.addEventListener("click", (event) => {
      event.preventDefault();
      if (!wide.matches) mark.setAttribute("aria-expanded", String(note.classList.toggle("open")));
      note.classList.add("lit");
      setTimeout(() => note.classList.remove("lit"), 1200);
    });
    const light = (on) => () => {
      note.classList.toggle("lit", on);
      mark.classList.toggle("lit", on);
    };
    for (const node of [note, mark]) {
      node.addEventListener("pointerenter", light(true));
      node.addEventListener("pointerleave", light(false));
    }
  }

  const links = [...document.querySelectorAll(".toc a")];
  const menu = document.querySelector(".toc ul");
  const heads = links.map((link) => document.getElementById(link.getAttribute("href").slice(1)));
  for (const link of [...links, document.querySelector(".byline .update"), document.querySelector(".skip")]) {
    link.addEventListener("click", (event) => {
      if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      const target = document.getElementById(link.hash.slice(1));
      if (!target) return;
      if (location.hash !== link.hash) history.pushState(null, "", link.hash);
      event.preventDefault();
      target.tabIndex = -1;
      target.focus({ preventScroll: true });
      target.scrollIntoView();
    });
  }
  let active;
  function markSection() {
    let current = -1;
    heads.forEach((head, i) => {
      if (head.getBoundingClientRect().top < window.innerHeight * 0.35) current = i;
    });
    if (window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2) current = heads.length - 1;
    if (current === active) return;
    active = current;
    links.forEach((link, i) => (i === current ? link.setAttribute("aria-current", "true") : link.removeAttribute("aria-current")));
    if (wide.matches && current >= 0) {
      const item = links[current].parentElement;
      const end = item.offsetTop + item.offsetHeight;
      if (item.offsetTop < menu.scrollTop) menu.scrollTop = item.offsetTop;
      else if (end > menu.scrollTop + menu.clientHeight) menu.scrollTop = end - menu.clientHeight;
    }
  }

  new ResizeObserver(placeNotes).observe(main);
  wide.addEventListener("change", placeNotes);
  document.fonts.ready.then(placeNotes);
  window.addEventListener("scroll", markSection, { passive: true });
  markSection();
})();
