window.trialFigures = ({ el, leads, scores }) => {
  const methods = [
    ["opus", "Opus", "#d7533e"],
    ["winner", "Wasson", "#283a4e"],
    ["astra", "Astra", "#007bc4"],
    ["velocity", "Straight line", "#687f90"],
    ["persistence", "Staying put", "#84978b"],
  ];
  const modes = {
    cutoff: [["total", "All 88 buoys"], ["complete", "75 complete tracks"]],
    comparison: [["skill", "Skill"], ["points", "DARPA points"], ["moving", "Points on moving buoys"]],
    distance: leads.map((day, index) => [index, "Day " + day]),
  };
  const selected = { cutoff: "total", comparison: "skill", distance: 4 };
  const link = (name, title) => el("a", { href: "assets/results/" + name, download: name.endsWith("csv") ? name : null }, title);
  function draw(host, chart) {
    const buttons = el("div", { class: "switches", role: "group", "aria-label": host.previousElementSibling.textContent });
    const list = el("div", { class: "bar-list", "aria-live": "polite" });
    const note = el("p", { class: "trial-note" });
    function show(mode) {
      selected[chart] = mode;
      modes[chart].forEach(([key], i) => buttons.children[i].setAttribute("aria-pressed", String(key === mode)));
      const skill = mode === "skill";
      const distance = chart === "distance";
      const min = skill ? -10 : 0;
      const max = skill ? 35 : distance ? 145 : chart === "cutoff" ? 600 : 12000;
      const pc = (value) => 100 * (value - min) / (max - min);
      list.replaceChildren();
      for (const [key, label, color] of methods) {
        const value = key === "winner" ? (mode === "total" ? 498 : null) : distance ? scores[key].median[mode] : scores[key][mode];
        const track = el("span", { class: "bar-field", "aria-hidden": "true" });
        const decimals = skill ? 2 : distance ? 1 : 0;
        let text = "N/A";
        if (value !== null) {
          text = value.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals }).replace("-", "−");
          if (distance) text += " km";
          track.append(el("span", { class: "bar-part", style: `left:${pc(Math.min(0, value))}%;width:${Math.abs(pc(value) - pc(0))}%;--fill:${color}` }));
          if (skill) track.append(el("span", { class: "bar-zero", style: `left:${pc(0)}%` }));
        } else {
          track.style.background = "transparent";
        }
        list.append(el("div", { class: "bar-row" }, el("span", { class: "bar-name" }, label), track, el("span", { class: "bar-value" }, text)));
      }
      note.textContent = mode === "total" ? "Wasson · official 2021 score. All other scores · replay." : "Wasson · only the 2021 total is available to us.";
    }
    for (const [key, label] of modes[chart]) buttons.append(el("button", { type: "button", class: "btn", onclick: () => show(key) }, label));
    show(selected[chart]);
    host.replaceChildren(buttons, list, note);
    if (chart === "cutoff") host.append(el("div", { class: "sources" }, link("june-brief.txt", "Read the exact brief"), link("sandbox.py.txt", "Sandbox code"), link("replay.csv", "Points by buoy (CSV)")));
    if (chart === "distance") host.append(el("div", { class: "sources" }, link("daily-errors.csv", "Errors by date and day (CSV)")));
  }
  return Object.fromEntries(Object.keys(modes).map(name => [name, host => draw(host, name)]));
};
