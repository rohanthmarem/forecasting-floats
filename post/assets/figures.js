(() => {
  const { leads, buoys, scores } = window.FLOATS;
  const GIVEN = 160;
  const KM = 111.195;
  const INK = "#252824";
  const RULE = "#E4E7EA";
  const RULE_STRONG = "#D2D7DC";
  const byId = (id) => buoys.find((buoy) => buoy.id === id);

  function el(name, attributes = {}, ...children) {
    const svg = ["svg", "g", "path", "line", "circle", "rect", "text", "tspan", "image"].includes(name);
    const node = svg ? document.createElementNS("http://www.w3.org/2000/svg", name) : document.createElement(name);
    for (const [key, value] of Object.entries(attributes)) {
      if (value === null || value === undefined) continue;
      if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value);
    }
    node.append(...children.filter((child) => child !== null && child !== undefined));
    return node;
  }

  const canvas = (width, height, label) => el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
  const line = (x1, y1, x2, y2, stroke = RULE, width = 1, dash = null) =>
    el("line", { x1, y1, x2, y2, stroke, "stroke-width": width, "stroke-dasharray": dash });
  const label = (x, y, text, kind = "", anchor = "start") => el("text", { x, y, class: kind, "text-anchor": anchor }, text);
  const route = (points) => points.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");
  const stroke = (points, color, width = 2, dash = null) =>
    el("path", { d: route(points), fill: "none", stroke: color, "stroke-width": width, "stroke-dasharray": dash, "stroke-linecap": "round", "stroke-linejoin": "round" });

  function marker(shape, x, y, color, size = 5) {
    const ring = { stroke: "#fff", "stroke-width": 2, "paint-order": "stroke" };
    if (shape === "dot") return el("circle", { cx: x, cy: y, r: size, fill: color, ...ring });
    if (shape === "diamond") {
      const s = size * 1.25;
      return el("path", { d: `M${x},${y - s}L${x + s},${y}L${x},${y + s}L${x - s},${y}Z`, fill: color, ...ring });
    }
    if (shape === "bar") return el("rect", { x: x - 2.5, y: y - size * 1.8, width: 5, height: size * 3.6, rx: 1.5, fill: color, ...ring });
    return el("circle", { cx: x, cy: y, r: size - 0.8, fill: "#fff", stroke: color, "stroke-width": 2 });
  }

  function distance([lon1, lat1], [lon2, lat2]) {
    const rad = Math.PI / 180;
    const h = Math.sin(((lat2 - lat1) * rad) / 2) ** 2 + Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * Math.sin(((lon2 - lon1) * rad) / 2) ** 2;
    return 2 * 6371.0088 * Math.asin(Math.sqrt(h));
  }

  function flatten(center) {
    const squeeze = Math.cos((center[1] * Math.PI) / 180);
    return {
      to: ([lon, lat]) => [(lon - center[0]) * squeeze * KM, (center[1] - lat) * KM],
      from: ([x, y]) => [center[0] + x / (squeeze * KM), center[1] - y / KM],
    };
  }

  const pathPoints = (buoy, from, to) => {
    const points = [];
    for (let i = from; i <= Math.min(to, buoy.path.length / 2 - 1); i++) points.push([buoy.path[i * 2] / 1000, buoy.path[i * 2 + 1] / 1000]);
    return points;
  };

  const guessState = { index: 0, guess: null, you: 0, model: 0, cursor: null };
  const GUESS_BUOYS = ["SPOT-1297", "SPOT-1186", "SPOT-1249", "SPOT-1189", "SPOT-1325"];

  function guess(host, width) {
    const buoy = byId(GUESS_BUOYS[guessState.index]);
    const height = Math.round(Math.max(300, width * 0.6));
    const past = pathPoints(buoy, 0, GIVEN);
    const next = pathPoints(buoy, GIVEN, 240);
    const now = past[past.length - 1];
    const plane = flatten(now);
    const scale = width / (width > 520 ? 900 : 760);
    const middle = [width / 2, height / 2];
    const place = (spot) => {
      const [x, y] = plane.to(spot);
      return [middle[0] + x * scale, middle[1] + y * scale];
    };
    const real = buoy.checks[4].at;
    const svg = canvas(width, height, `Map of buoy ${buoy.id} with its first 20 days drawn as a dotted line. Tap to guess where it will be ten days later, or use the arrow keys and Enter.`);
    svg.setAttribute("tabindex", "0");
    const spacing = 100 * scale;
    for (let x = middle[0] % spacing; x < width; x += spacing) svg.append(line(x, 0, x, height, "#D8ECF8"));
    for (let y = middle[1] % spacing; y < height; y += spacing) svg.append(line(0, y, width, y, "#D8ECF8"));
    svg.append(line(16, height - 18, 16 + spacing, height - 18, INK, 1.5), label(16, height - 26, "100 km", "quiet"));
    svg.append(stroke(past.map(place), INK, 2, "0.1 5"));
    const start = place(past[0]);
    if (start[0] > 10 && start[0] < width - 10 && start[1] > 10 && start[1] < height - 10) {
      svg.append(el("circle", { cx: start[0], cy: start[1], r: 3.5, fill: INK }), label(start[0] + 9, start[1] + 4, "day 1", "quiet"));
    }
    const answer = el("g", {});
    svg.append(answer);
    svg.append(el("image", { href: "assets/img/buoy.webp", x: middle[0] - 14, y: middle[1] - 13, width: 28, height: 26 }));
    const map = el("div", { class: "guess-map" }, svg);
    const say = el("p", { class: "guess-say", "aria-live": "polite" });
    const button = el("button", { type: "button", class: "btn", onclick: advance });

    function advance() {
      if (guessState.guess) {
        const finished = guessState.index === GUESS_BUOYS.length - 1;
        guessState.index = finished ? 0 : guessState.index + 1;
        if (finished) guessState.you = guessState.model = 0;
      } else {
        guessState.index = (guessState.index + 1) % GUESS_BUOYS.length;
      }
      guessState.guess = null;
      guessState.cursor = null;
      guess(host, width);
    }

    function reveal(spot, fresh) {
      const [x, y] = place(spot);
      const mine = distance(spot, real);
      const theirs = buoy.checks[4].km;
      if (fresh) {
        guessState.guess = spot;
        if (mine < theirs) guessState.you++;
        else guessState.model++;
      }
      const forecast = [now, ...buoy.forecast].map(place);
      const actual = next.map(place);
      const end = place(real);
      const guessEnd = forecast[forecast.length - 1];
      const actualLine = stroke(actual, INK, 2.5);
      answer.replaceChildren(
        line(x, y, end[0], end[1], "#B88113", 1.5, "4 4"),
        stroke(forecast, "#007BC4", 2.5),
        actualLine,
        marker("dot", guessEnd[0], guessEnd[1], "#007BC4", 6),
        marker("dot", end[0], end[1], INK, 6),
        el("circle", { cx: x, cy: y, r: 7, fill: "#B88113", stroke: "#fff", "stroke-width": 2 }),
      );
      const tags = [
        { at: [x, y], text: "your guess" },
        { at: guessEnd, text: "Opus" },
        { at: end, text: "the buoy" },
      ].sort((a, b) => a.at[1] - b.at[1]);
      let floor = -Infinity;
      for (const tag of tags) {
        const left = tag.at[0] > width - 100 || (tag.at[0] < middle[0] && tag.at[0] > 100);
        const ty = Math.max(tag.at[1] + 4, floor + 16);
        floor = ty;
        const text = label(tag.at[0] + (left ? -12 : 12), ty, tag.text, "strong", left ? "end" : "start");
        text.setAttribute("stroke", "#EDF7FD");
        text.setAttribute("stroke-width", "4");
        text.setAttribute("paint-order", "stroke");
        answer.append(text);
      }
      if (fresh && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        const length = actualLine.getTotalLength();
        actualLine.animate([{ strokeDasharray: `${length} ${length}`, strokeDashoffset: length }, { strokeDasharray: `${length} ${length}`, strokeDashoffset: 0 }], { duration: 1100, easing: "ease-out" });
      }
      map.classList.add("done");
      const last = guessState.index === GUESS_BUOYS.length - 1;
      say.replaceChildren(el("b", {}, `You were ${Math.round(mine)} km off. Opus was ${Math.round(theirs)} km off.`), ` Closest so far: you ${guessState.you}, Opus ${guessState.model}.`);
      button.textContent = last ? "Start again" : "Next buoy";
      button.classList.add("primary");
    }

    const ghost = el("g", {});
    svg.append(ghost);
    svg.addEventListener("click", (event) => {
      if (guessState.guess) return;
      const box = svg.getBoundingClientRect();
      const x = ((event.clientX - box.left) / box.width) * width;
      const y = ((event.clientY - box.top) / box.height) * height;
      reveal(plane.from([(x - middle[0]) / scale, (y - middle[1]) / scale]), true);
    });
    svg.addEventListener("keydown", (event) => {
      if (guessState.guess) return;
      const moves = { ArrowLeft: [-12, 0], ArrowRight: [12, 0], ArrowUp: [0, -12], ArrowDown: [0, 12] };
      const cursor = guessState.cursor || [...middle];
      if (moves[event.key]) {
        event.preventDefault();
        guessState.cursor = [
          Math.max(8, Math.min(width - 8, cursor[0] + moves[event.key][0])),
          Math.max(8, Math.min(height - 8, cursor[1] + moves[event.key][1])),
        ];
        const [x, y] = guessState.cursor;
        ghost.replaceChildren(el("circle", { cx: x, cy: y, r: 7, fill: "none", stroke: "#B88113", "stroke-width": 2 }));
      } else if (event.key === "Enter" && guessState.cursor) {
        event.preventDefault();
        ghost.replaceChildren();
        reveal(plane.from([(cursor[0] - middle[0]) / scale, (cursor[1] - middle[1]) / scale]), true);
      }
    });

    say.textContent = `Buoy ${guessState.index + 1} of ${GUESS_BUOYS.length}. Tap where you think it will be ten days from now.`;
    button.textContent = "Skip this one";
    host.replaceChildren(map, el("div", { class: "controls" }, say, button));
    if (guessState.guess) reveal(guessState.guess, false);
  }

  const BANDS = ["within 4 km", "within 8 km", "within 16 km", "within 32 km", "further out"];
  const MATRIX = [
    [5, 10, 25, 50, 100],
    [2, 4, 10, 20, 40],
    [1, 2, 5, 10, 20],
    [0, 0, 1, 2, 5],
  ];
  const EXAMPLES = [
    { name: "Buoy 1", rows: [0, 0, 1, 1, 0], end: "Never more than 8 km off, so it earns 145 of a possible 190." },
    { name: "Buoy 2", rows: [1, 3, 3, 2, 0], end: "It wanders, stays inside 32 km, and a very close day 10 brings it to 113." },
    { name: "Buoy 3", rows: [2, 3, 4], end: "Over 32 km on day 6, so it stops at 1 point. A perfect day 10 would not count." },
  ];
  let example = 1;

  function scoring(host, width) {
    const left = width > 520 ? 104 : 84;
    const top = 28;
    const row = 40;
    const column = (width - left) / 5;
    const svg = canvas(width, top + row * 5 + 4, "Points by day and distance. Within 4 km is worth 5, 10, 25, 50 and 100 points on days 2, 4, 6, 8 and 10. Over 32 km ends the buoy's run.");
    leads.forEach((day, i) => svg.append(label(left + column * (i + 0.5), 14, `day ${day}`, "quiet", "middle")));
    BANDS.forEach((band, i) => svg.append(label(0, top + row * (i + 0.5) + 4, band, "quiet")));
    const tint = (points) => {
      const share = points ? Math.log(points + 1) / Math.log(101) : 0;
      const mix = [237, 247, 253].map((from, k) => Math.round(from + ([0, 123, 196][k] - from) * share ** 1.5));
      return `rgb(${mix.join(",")})`;
    };
    const chosen = EXAMPLES[example];
    for (let r = 0; r < 5; r++) {
      for (let c = 0; c < 5; c++) {
        const points = r < 4 ? MATRIX[r][c] : null;
        svg.append(el("rect", { x: left + column * c + 1, y: top + row * r + 1, width: column - 2, height: row - 2, rx: 4, fill: r < 4 ? tint(points) : "#F6F7F8" }));
      }
    }
    const spots = chosen.rows.map((r, c) => [left + column * (c + 0.5), top + row * (r + 0.5)]);
    svg.append(stroke(spots, INK, 2));
    for (let r = 0; r < 5; r++) {
      for (let c = 0; c < 5; c++) {
        const hit = chosen.rows[c] === r;
        const x = left + column * (c + 0.5);
        const y = top + row * (r + 0.5);
        const points = r < 4 ? MATRIX[r][c] : null;
        if (hit) svg.append(el("circle", { cx: x, cy: y, r: 15, fill: INK, stroke: "#fff", "stroke-width": 2 }));
        svg.append(label(x, y + 4.5, r < 4 ? String(points) : "out", hit || points === 100 ? "on" : r < 4 ? "" : "quiet", "middle"));
      }
    }
    const buttons = EXAMPLES.map((item, i) =>
      el("button", { type: "button", class: "btn", "aria-pressed": String(i === example), onclick: () => { example = i; scoring(host, width); host.querySelectorAll(".btn")[i].focus(); } }, item.name));
    host.replaceChildren(svg, el("div", { class: "controls" }, ...buttons, el("p", { class: "guess-say", "aria-live": "polite" }, chosen.end)));
  }

  const { zones, area } = window.zoneFigures({ el, leads });
  const FIGURES = { guess, scoring, zones, area, ...window.trialFigures({ el, leads, scores }) };
  const panels = [...document.querySelectorAll("[data-fig]")].map((figure) => {
    const host = figure.querySelector(".fig-body");
    return { host, draw: FIGURES[figure.dataset.fig], width: host.clientWidth };
  });
  for (const panel of panels) {
    if (panel.width) panel.draw(panel.host, panel.width);
    new ResizeObserver(([entry]) => {
      const width = Math.round(entry.contentRect.width);
      if (!width || width === panel.width) return;
      panel.width = width;
      requestAnimationFrame(() => {
        if (width === panel.width) panel.draw(panel.host, width);
      });
    }).observe(panel.host);
  }

})();
