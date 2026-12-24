(() => {
  const { coast, buoys } = window.FLOATS;
  const scene = document.getElementById("sea");
  const ground = scene.querySelector(".sea-ground");
  const life = scene.querySelector(".sea-life");
  const card = scene.querySelector(".sea-card");
  const slider = document.querySelector(".sea-track input");
  const dateLabel = document.querySelector(".sea-date");
  const playButton = document.querySelector(".sea-play");

  const VIEW = { west: -83, east: -3, north: 53, south: 20.5 };
  const DEPTH = 0.05;
  const STEPS = 240;
  const GIVEN = 160;
  const STEPS_PER_SECOND = 6;
  const HOLD_SECONDS = 4;
  const START = Date.UTC(2021, 10, 2, 17);
  const COLORS = {
    water: [140, 203, 239],
    waterDeep: [126, 193, 233],
    waterLight: [156, 212, 243],
    shallow: [178, 224, 246],
    crest: [221, 241, 252],
    land: [240, 233, 218],
    grass: [203, 221, 172],
    shore: [201, 187, 153],
    waterSide: [82, 156, 206],
    waterSideLow: [62, 131, 182],
    landSide: [203, 188, 155],
    outline: [20, 40, 75],
  };
  const PROPS = [
    { name: "lighthouse", lon: -65.6, lat: 45.6, width: 0.027, still: true },
    { name: "ship", lon: -27, lat: 46.5, width: 0.055, speed: 0.045 },
    { name: "whale", lon: -57, lat: 25.2, width: 0.04, speed: -0.014 },
    { name: "sailboat", lon: -17.5, lat: 27.2, width: 0.034, speed: -0.02 },
  ];

  const sprite = (name) => {
    const image = new Image();
    image.src = `assets/img/${name}.webp`;
    return image;
  };
  const buoyImage = sprite("buoy");
  PROPS.forEach((prop) => (prop.image = sprite(prop.name)));

  const calm = window.matchMedia("(prefers-reduced-motion: reduce)");
  let step = calm.matches ? GIVEN : 0;
  let playing = !calm.matches;
  let visible = true;
  let hovered = null;
  let held = 0;
  let clock = 0;
  let lastFrame = 0;
  let lastWater = -1;
  let size = { width: 0, height: 0, map: 0 };
  let grid = null;

  const seaX = (lon) => ((lon - VIEW.west) / (VIEW.east - VIEW.west)) * size.width;
  const seaY = (lat) => ((VIEW.north - lat) / (VIEW.north - VIEW.south)) * size.map;
  const hash = (x, y) => {
    const value = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
    return value - Math.floor(value);
  };

  function landMask(columns, rows) {
    const canvas = document.createElement("canvas");
    canvas.width = columns;
    canvas.height = rows;
    const pen = canvas.getContext("2d", { willReadFrequently: true });
    pen.beginPath();
    for (const ring of coast) {
      for (let i = 0; i < ring.length; i += 2) {
        const x = ((ring[i] / 100 - VIEW.west) / (VIEW.east - VIEW.west)) * columns;
        const y = ((VIEW.north - ring[i + 1] / 100) / (VIEW.north - VIEW.south)) * rows;
        if (i) pen.lineTo(x, y);
        else pen.moveTo(x, y);
      }
      pen.closePath();
    }
    pen.fill("evenodd");
    const pixels = pen.getImageData(0, 0, columns, rows).data;
    return Uint8Array.from({ length: columns * rows }, (_, i) => (pixels[i * 4 + 3] > 120 ? 1 : 0));
  }

  function nearLand(mask, columns, rows, x, y, reach) {
    for (let dy = -reach; dy <= reach; dy++) {
      for (let dx = -reach; dx <= reach; dx++) {
        const cx = x + dx;
        const cy = y + dy;
        if (cx >= 0 && cy >= 0 && cx < columns && cy < rows && mask[cy * columns + cx]) return true;
      }
    }
    return false;
  }

  function buildGrid() {
    const cell = size.width > 620 ? 3 : 2;
    const columns = Math.round(size.width / cell);
    const rows = Math.round(size.map / cell);
    const side = Math.max(4, Math.round((size.height - size.map) / cell) - 1);
    const mask = landMask(columns, rows);
    const kinds = new Uint8Array(columns * rows);
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < columns; x++) {
        const i = y * columns + x;
        if (mask[i]) {
          const open = [[1, 0], [-1, 0], [0, 1], [0, -1]].some(([dx, dy]) => {
            const cx = x + dx;
            const cy = y + dy;
            return cx >= 0 && cy >= 0 && cx < columns && cy < rows && !mask[cy * columns + cx];
          });
          const patch = Math.sin(x * 0.19) + Math.sin(y * 0.27 + 1.4) + Math.sin((x + y) * 0.11 + 0.6);
          kinds[i] = open ? 3 : patch > 0.75 ? 2 : 1;
        } else {
          kinds[i] = nearLand(mask, columns, rows, x, y, 2) ? 4 : 0;
        }
      }
    }
    ground.width = columns;
    ground.height = rows + side + 1;
    const pen = ground.getContext("2d");
    grid = { columns, rows, side, kinds, pen, image: pen.createImageData(columns, rows + side + 1) };
    lastWater = -1;
  }

  function paintWater(phase) {
    const { columns, rows, side, kinds, pen, image } = grid;
    const data = image.data;
    const total = rows + side + 1;
    const put = (i, color, alpha = 255) => {
      data[i * 4] = color[0];
      data[i * 4 + 1] = color[1];
      data[i * 4 + 2] = color[2];
      data[i * 4 + 3] = alpha;
    };
    const landColors = { 1: COLORS.land, 2: COLORS.grass, 3: COLORS.shore, 4: COLORS.shallow };
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < columns; x++) {
        const i = y * columns + x;
        const kind = kinds[i];
        if (kind) {
          put(i, landColors[kind]);
          continue;
        }
        const swell = Math.sin(x * 0.07 + phase * 0.16) + Math.sin(y * 0.16 - phase * 0.11) + Math.sin((x * 0.6 + y) * 0.09 + phase * 0.07);
        put(i, swell > 1.25 ? COLORS.waterLight : swell < -1.25 ? COLORS.waterDeep : COLORS.water);
      }
    }
    for (let y = 2; y < rows - 2; y += 5) {
      for (let x = 2; x < columns - 6; x += 9) {
        const chance = hash(x, y);
        if (chance > 0.24) continue;
        const life = (phase * 0.09 + chance * 41) % 6;
        if (life > 1) continue;
        const from = x + Math.floor(hash(y, x) * 5);
        const length = life > 0.25 && life < 0.75 ? 4 : 2;
        for (let k = 0; k < length; k++) {
          const i = y * columns + from + k;
          if (from + k < columns && !kinds[i]) put(i, COLORS.crest);
        }
      }
    }
    for (let y = rows; y < total; y++) {
      for (let x = 0; x < columns; x++) {
        const above = kinds[(rows - 1) * columns + x];
        const land = above > 0 && above < 4;
        const low = y - rows > side * 0.5;
        put(y * columns + x, land ? COLORS.landSide : low ? COLORS.waterSideLow : COLORS.waterSide);
      }
    }
    for (let x = 0; x < columns; x++) {
      put(x, COLORS.outline);
      put((total - 1) * columns + x, COLORS.outline);
    }
    for (let y = 0; y < total; y++) {
      put(y * columns, COLORS.outline);
      put(y * columns + columns - 1, COLORS.outline);
    }
    for (const [x, y] of [[0, 0], [columns - 1, 0], [0, total - 1], [columns - 1, total - 1]]) put(y * columns + x, COLORS.outline, 0);
    pen.putImageData(image, 0, 0);
  }

  function resize() {
    const box = scene.getBoundingClientRect();
    size = { width: box.width, height: box.height, map: box.height * (1 - DEPTH) };
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    life.width = Math.round(box.width * ratio);
    life.height = Math.round(box.height * ratio);
    life.getContext("2d").setTransform(ratio, 0, 0, ratio, 0, 0);
    buildGrid();
    render();
  }

  function position(buoy, at) {
    const last = buoy.path.length / 2 - 1;
    const spot = Math.min(at, last);
    const i = Math.floor(spot);
    const share = spot - i;
    const j = Math.min(last, i + 1);
    const mix = (offset) => (buoy.path[i * 2 + offset] * (1 - share) + buoy.path[j * 2 + offset] * share) / 1000;
    return [seaX(mix(0)), seaY(mix(1))];
  }

  function trace(pen, buoy, from, to) {
    if (to <= from) return;
    pen.beginPath();
    pen.moveTo(...position(buoy, from));
    for (let i = Math.ceil(from); i < to; i++) pen.lineTo(...position(buoy, i));
    pen.lineTo(...position(buoy, to));
    pen.stroke();
  }

  function drawTrail(pen, buoy, from, to) {
    pen.strokeStyle = "rgba(255,255,255,.95)";
    trace(pen, buoy, from, Math.min(to, GIVEN));
    pen.strokeStyle = "#ED6248";
    trace(pen, buoy, Math.max(from, GIVEN), to);
  }

  function drawForecast(pen, buoy) {
    pen.strokeStyle = "#005A98";
    pen.setLineDash([4, 3]);
    pen.beginPath();
    pen.moveTo(...position(buoy, GIVEN));
    for (const [lon, lat] of buoy.forecast) pen.lineTo(seaX(lon), seaY(lat));
    pen.stroke();
    pen.setLineDash([]);
  }

  function drawProps(pen) {
    for (const prop of PROPS) {
      if (!prop.image.complete || !prop.image.naturalWidth) continue;
      const width = Math.max(18, prop.width * size.width);
      const height = (width * prop.image.naturalHeight) / prop.image.naturalWidth;
      const drift = prop.still ? 0 : Math.sin(clock * Math.abs(prop.speed)) * 2.4 * Math.sign(prop.speed);
      const bob = prop.still ? 0 : Math.round(Math.sin(clock * 1.4 + prop.lon) * 1.2);
      pen.drawImage(prop.image, seaX(prop.lon + drift) - width / 2, seaY(prop.lat) - height * 0.75 + bob, width, height);
    }
  }

  function drawBuoy(pen, buoy, index, scale = 1) {
    if (!buoyImage.complete || !buoyImage.naturalWidth) return;
    const [x, y] = position(buoy, step);
    const width = Math.max(10, size.width * 0.0205) * scale;
    const height = (width * buoyImage.naturalHeight) / buoyImage.naturalWidth;
    const bob = playing ? Math.sin(clock * 2.1 + index * 1.7) * 0.9 : 0;
    pen.drawImage(buoyImage, x - width / 2, y - height / 2 + bob, width, height);
  }

  function render() {
    const pen = life.getContext("2d");
    pen.clearRect(0, 0, size.width, size.height);
    pen.lineCap = "round";
    pen.lineJoin = "round";
    const quiet = hovered ? 0.35 : 1;
    pen.save();
    pen.beginPath();
    pen.rect(3, 3, size.width - 6, size.map - 3);
    pen.clip();
    drawProps(pen);
    pen.globalAlpha = 0.8 * quiet;
    pen.lineWidth = size.width > 620 ? 1.4 : 1;
    for (const buoy of buoys) if (buoy !== hovered) drawTrail(pen, buoy, Math.max(0, step - 44), step);
    pen.globalAlpha = quiet;
    buoys.forEach((buoy, i) => buoy !== hovered && drawBuoy(pen, buoy, i));
    pen.globalAlpha = 1;
    if (hovered) {
      pen.lineWidth = 2.2;
      drawTrail(pen, hovered, 0, STEPS);
      drawForecast(pen, hovered);
      drawBuoy(pen, hovered, buoys.indexOf(hovered), 1.35);
    }
    pen.restore();
    slider.value = Math.round(step);
    const day = new Date(START + step * 3 * 3600 * 1000);
    const label = day.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
    if (dateLabel.textContent !== label) dateLabel.textContent = label;
  }

  function placeCard() {
    if (!hovered) {
      card.hidden = true;
      return;
    }
    const [x, y] = position(hovered, step);
    const points = hovered.total === 1 ? "1 point" : `${hovered.total} points`;
    const finished = hovered.checks.length === 5;
    const last = hovered.checks[hovered.checks.length - 1];
    card.replaceChildren();
    const name = document.createElement("b");
    name.textContent = hovered.id;
    const story = document.createElement("span");
    story.textContent = finished
      ? `Ended up ${hovered.moved} km from where it was on day 20. Opus was ${Math.round(last.km)} km off and earned ${points}.`
      : `Its last position is missing. Opus earned ${points} before that.`;
    card.append(name, story);
    card.hidden = false;
    const width = card.offsetWidth;
    const height = card.offsetHeight;
    const left = Math.min(size.width - width - 6, Math.max(6, x - width / 2));
    const top = y - height - 18 > 0 ? y - height - 18 : y + 20;
    card.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
  }

  function pick(event) {
    const box = scene.getBoundingClientRect();
    const px = event.clientX - box.left;
    const py = event.clientY - box.top;
    let best = null;
    let near = event.pointerType === "touch" ? 30 : 18;
    for (const buoy of buoys) {
      const [x, y] = position(buoy, step);
      const gap = Math.hypot(x - px, y - py);
      if (gap < near) {
        near = gap;
        best = buoy;
      }
    }
    if (best !== hovered) {
      hovered = best;
      life.style.cursor = best ? "pointer" : "";
      placeCard();
      render();
    }
  }

  function setPlaying(next) {
    playing = next;
    playButton.innerHTML = playing
      ? '<svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M2 1h3v10H2zM7 1h3v10H7z" fill="currentColor"/></svg>'
      : '<svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 1l8 5-8 5z" fill="currentColor"/></svg>';
    playButton.setAttribute("aria-label", playing ? "Pause the buoys" : "Play the buoys");
  }

  function tick(now) {
    requestAnimationFrame(tick);
    const passed = Math.min(0.1, (now - lastFrame) / 1000);
    lastFrame = now;
    if (!visible || document.hidden || !grid) return;
    if (!playing) {
      if (lastWater < 0) paintWater((lastWater = 0));
      return;
    }
    clock += passed;
    const water = Math.floor(clock * 5);
    if (water !== lastWater) paintWater((lastWater = water));
    if (!hovered) {
      if (step < STEPS) step = Math.min(STEPS, step + passed * STEPS_PER_SECOND);
      else if ((held += passed) > HOLD_SECONDS) {
        held = 0;
        step = 0;
      }
    }
    render();
  }

  scene.addEventListener("pointermove", pick);
  scene.addEventListener("pointerdown", pick);
  scene.addEventListener("pointerleave", (event) => {
    if (event.pointerType === "touch") return;
    hovered = null;
    placeCard();
    render();
  });
  document.addEventListener("pointerdown", (event) => {
    if (hovered && !scene.contains(event.target)) {
      hovered = null;
      placeCard();
      render();
    }
  });
  slider.addEventListener("input", () => {
    step = Number(slider.value);
    held = 0;
    hovered = null;
    placeCard();
    setPlaying(false);
    render();
  });
  playButton.addEventListener("click", () => {
    if (!playing && step >= STEPS) step = 0;
    setPlaying(!playing);
    render();
  });
  new IntersectionObserver(([entry]) => (visible = entry.isIntersecting)).observe(scene);
  new ResizeObserver(resize).observe(scene);
  buoyImage.addEventListener("load", () => render());
  PROPS.forEach((prop) => prop.image.addEventListener("load", () => render()));
  setPlaying(playing);
  requestAnimationFrame(tick);
  window.SEA = { show: (at) => { step = at; setPlaying(false); render(); } };
})();
