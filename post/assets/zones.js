window.zoneFigures = ({ el, leads }) => {
  const { examples, areas } = window.ZONES;
  const COLORS = { zone: "#a63d8f", opus: "#d7533e", astra: "#007bc4", ink: "#202932", past: "#7c8791", sea: "#f6f9fb", grid: "#e0e8ef" };
  const METHODS = [
    ["blended", "Blended", COLORS.zone],
    ["opus_circle", "Opus", COLORS.opus],
    [null, "Wasson", null],
    ["astra_circle", "Astra", COLORS.astra],
    ["straight_line_circle", "Straight line", "#687f90"],
    ["stay_put_circle", "Staying put", "#84978b"],
  ];
  const selected = { buoy: 0, day: 10, area: 10 };
  const rounded = (km2) => (km2 >= 10000 ? Math.round(km2 / 1000) * 1000 : Math.round(km2 / 100) * 100).toLocaleString("en-US");
  const outcome = (spot) => `${spot.inside ? "Caught" : "Missed"} on day ${spot.day}`;

  function map(buoy, day, width, height) {
    const spot = buoy.days.find((entry) => entry.day === day);
    const extent = [...buoy.past, ...buoy.days.flatMap((entry) => [...entry.zone, entry.truth])];
    const [xs, ys] = [0, 1].map((axis) => extent.map((point) => point[axis]));
    const [west, east, south, north] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const scale = Math.min((width - 24) / (east - west), (height - 52) / (north - south));
    const place = ([x, y]) => [width / 2 + (x - (west + east) / 2) * scale, (height - 24) / 2 - (y - (south + north) / 2) * scale];
    const route = (points) => "M" + points.map((point) => place(point).map((value) => value.toFixed(1)).join(",")).join("L");
    const dot = (point, radius, fill) => {
      const [cx, cy] = place(point);
      return el("circle", { cx, cy, r: radius, fill, stroke: "#fff", "stroke-width": 2 });
    };
    const spacing = [20, 50, 100, 200, 500].find((km) => km * scale > 44);
    const step = spacing * scale;
    const [homeX, homeY] = place([0, 0]);
    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `${buoy.title}. ${outcome(spot)} by a zone of ${rounded(spot.km2)} square kilometers.` });
    svg.append(el("rect", { width, height, rx: 8, fill: COLORS.sea }));
    for (let x = homeX % step; x < width; x += step) svg.append(el("path", { d: `M${x},0V${height}`, stroke: COLORS.grid }));
    for (let y = homeY % step; y < height; y += step) svg.append(el("path", { d: `M0,${y}H${width}`, stroke: COLORS.grid }));
    for (const other of buoy.days) {
      if (other.day !== day) svg.append(el("path", { d: route(other.zone) + "Z", fill: "none", stroke: COLORS.zone, "stroke-opacity": 0.28 }));
    }
    svg.append(el("path", { d: route(spot.zone) + "Z", fill: COLORS.zone, "fill-opacity": 0.13, stroke: COLORS.zone, "stroke-width": 2 }));
    const simulated = el("g", { fill: COLORS.opus, "fill-opacity": 0.45 });
    for (const point of spot.cloud) {
      const [cx, cy] = place(point);
      if (cx > 2 && cx < width - 2 && cy > 2 && cy < height - 2) simulated.append(el("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: 1.5 }));
    }
    svg.append(simulated);
    svg.append(el("path", { d: route(buoy.past), fill: "none", stroke: COLORS.past, "stroke-width": 2, "stroke-linejoin": "round" }));
    const seen = [[0, 0], ...buoy.days.filter((entry) => entry.day <= day).map((entry) => entry.truth)];
    svg.append(el("path", { d: route(seen), fill: "none", stroke: COLORS.ink, "stroke-width": 1.6, "stroke-dasharray": "2 4" }));
    svg.append(dot(spot.opus, 5, COLORS.opus), dot(spot.astra, 5, COLORS.astra), dot(spot.truth, 6.5, COLORS.ink));
    svg.append(el("path", { d: `M14,${height - 16}v4h${step}v-4`, fill: "none", stroke: "#435361", "stroke-width": 1.5 }));
    svg.append(el("text", { x: 14, y: height - 22, stroke: COLORS.sea, "stroke-width": 4, "paint-order": "stroke" }, `${spacing} km`));
    return svg;
  }

  function key() {
    const item = (name, ...shape) => el("span", {}, el("svg", { viewBox: "0 0 14 14", "aria-hidden": "true" }, ...shape), name);
    const disc = (r, fill) => el("circle", { cx: 7, cy: 7, r, fill });
    return el("div", { class: "legend zone-key" },
      item("90 percent zone", el("circle", { cx: 7, cy: 7, r: 5.5, fill: COLORS.zone, "fill-opacity": 0.16, stroke: COLORS.zone, "stroke-width": 2 })),
      item("Opus’s simulated buoys", el("g", { fill: COLORS.opus, "fill-opacity": 0.7 }, ...[[3, 4], [9, 3], [6, 8], [11, 10], [3, 11]].map(([cx, cy]) => el("circle", { cx, cy, r: 1.5 })))),
      item("Opus pin", disc(5, COLORS.opus)),
      item("Astra pin", disc(5, COLORS.astra)),
      item("Real buoy", disc(6, COLORS.ink)),
      item("Last 5 days of GPS", el("path", { d: "M1,11L6,4L13,7", fill: "none", stroke: COLORS.past, "stroke-width": 2 })));
  }

  function choices(name, options, current, choose) {
    const buttons = options.map(([value, label]) => el("button", { type: "button", class: "btn", onclick: () => pick(value) }, label));
    const mark = (value) => options.forEach(([option], i) => buttons[i].setAttribute("aria-pressed", String(option === value)));
    const pick = (value) => { mark(value); choose(value); };
    mark(current);
    return el("div", { class: "switches", role: "group", "aria-label": name }, ...buttons);
  }

  const days = leads.map((day) => [day, "Day " + day]);

  function zones(host, width) {
    const chart = el("div", {});
    const verdict = el("p", { class: "zone-verdict", "aria-live": "polite" });
    const show = () => {
      const buoy = examples[selected.buoy];
      const spot = buoy.days.find((entry) => entry.day === selected.day);
      verdict.replaceChildren(el("b", {}, outcome(spot)), ` · ${rounded(spot.km2)} km² zone`);
      chart.replaceChildren(map(buoy, selected.day, width, Math.round(Math.min(430, Math.max(320, width * 0.62)))));
    };
    show();
    host.replaceChildren(
      choices("Buoy", examples.map((buoy, i) => [i, buoy.title]), selected.buoy, (value) => { selected.buoy = value; show(); }),
      choices("Forecast day", days, selected.day, (value) => { selected.day = value; show(); }),
      verdict, chart, key());
  }

  function area(host) {
    const list = el("div", { class: "bar-list", "aria-live": "polite" });
    const show = () => {
      const widest = Math.max(...METHODS.filter(([method]) => method).map(([method]) => areas[method][selected.area][0]));
      list.replaceChildren(...METHODS.map(([method, name, color]) => {
        const track = el("span", { class: "bar-field", "aria-hidden": "true" });
        const value = el("span", { class: "bar-value" });
        if (method) {
          const [km2, caught] = areas[method][selected.area];
          track.append(el("span", { class: "bar-part", style: `left:0;width:${(100 * km2) / widest}%;--fill:${color}` }));
          value.append(`${rounded(km2)} km²`, el("small", {}, `${(100 * caught).toFixed(1)}%`));
        } else {
          track.style.background = "transparent";
          value.append("N/A");
        }
        return el("div", { class: "bar-row" }, el("span", { class: "bar-name" }, name), track, value);
      }));
    };
    show();
    host.replaceChildren(
      choices("Forecast day", days, selected.area, (value) => { selected.area = value; show(); }),
      list,
      el("p", { class: "trial-note" }, "Wasson · only the 2021 total is available to us."),
      el("div", { class: "sources" }, el("a", { href: "assets/results/zone-sizes.csv", download: "zone-sizes.csv" }, "Zone size and catch rate by day (CSV)")));
  }

  return { zones, area, map, key };
};
