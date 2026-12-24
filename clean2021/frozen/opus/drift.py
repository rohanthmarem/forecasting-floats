import numpy as np
from scipy.linalg import LinAlgError, cho_solve, cholesky, solve_triangular

from inputs import great_circle_km
from ocean import EARTH_M, ROTATION

KM_PER_DEGREE = np.pi / 180 * 6371.0
DAY = 86400.0
TIDE = 2 * np.pi / 0.5175251


def spin(lat):
    return 2 * ROTATION * np.sin(np.deg2rad(lat))


def stacked(values):
    return np.concatenate([values.real, values.imag])


def offsets(lat, lon, lat2, lon2):
    east = (lon - lon2) * np.cos(np.deg2rad((lat + lat2) / 2)) * KM_PER_DEGREE
    return east, (lat - lat2) * KM_PER_DEGREE


def lower_root(matrix):
    for lift in (0.0, 1e-5, 1e-4, 1e-3):
        try:
            return cholesky(matrix + lift * np.eye(len(matrix)), lower=True, check_finite=False)
        except LinAlgError:
            continue
    raise LinAlgError("covariance is not positive definite")


class Winds:
    def __init__(self, gfs, gefs, cutoff, settings, lat, lon):
        self.gfs, self.gefs, self.cutoff = gfs, gefs, cutoff
        self.leads, self.shares = settings["blend_days"], settings["blend_share"]
        self.days = np.arange(0.5, 10.01, 0.5)
        gap = [np.sqrt(np.mean(np.abs(gfs.at(cutoff + d * DAY, lat, lon) - gefs.at(cutoff + d * DAY, lat, lon)) ** 2) / 2)
               for d in self.days]
        floor = settings["wind_error_floor"] + settings["wind_error_growth"] * self.days
        self.errors = np.r_[settings["wind_error_floor"], np.maximum(settings["wind_error_gap"] * np.array(gap), floor)]
        self.days = np.r_[0.0, self.days]

    def at(self, day, lat, lon):
        share = float(np.interp(day, self.leads, self.shares)) if day > 0 else 0.0
        wind = self.gfs.at(self.cutoff + day * DAY, lat, lon)
        return wind if share <= 0 else (1 - share) * wind + share * self.gefs.at(self.cutoff + day * DAY, lat, lon)

    def error(self, day):
        return float(np.interp(day, self.days, self.errors))


def slab_history(track, winds, cutoff, damping):
    start = max(winds.gfs.times[0], cutoff - 8 * DAY)
    times = np.arange(min(start, track[-1, 0] - 1800.0), track[-1, 0] + 1, 1800.0)
    lat, lon = np.interp(times, track[:, 0], track[:, 1]), np.interp(times, track[:, 0], track[:, 2])
    wind = winds.gfs.along(times, lat, lon)
    decay = np.exp(-(damping / DAY + 1j * spin(lat)) * 1800.0)
    push = np.r_[0, (wind[1:] + wind[:-1]) / 2] * 1800.0 * np.sqrt(decay)
    slab = np.zeros(len(times), complex)
    for j in range(1, len(times)):
        slab[j] = decay[j] * slab[j - 1] + push[j]
    return times, slab * 1e-4


def observations(tracks, winds, currents, cutoff, settings):
    rows, slabs = [], []
    window, start = settings["window_hours"] * 3600.0, cutoff - settings["history_days"] * DAY
    for buoy, track in enumerate(tracks):
        times, slab = slab_history(track, winds, cutoff, settings["slab_damping"])
        slabs.append(slab[-1])
        t, lat, lon = track[track[:, 0] >= max(start, winds.gfs.times[0])].T
        if len(t) < 2:
            continue
        flow, wind = currents.along(t, lat, lon), winds.gfs.along(t, lat, lon)
        lagged = np.interp(t, times, slab.real) + 1j * np.interp(t, times, slab.imag)
        first = 0
        while first < len(t) - 1:
            last = int(np.searchsorted(t, t[first] + window - 600))
            if last >= len(t):
                break
            span = t[last] - t[first]
            if span <= 2 * window:
                piece = slice(first, last + 1)
                share = np.gradient(t[piece])
                share[[0, -1]] *= 0.5 if last - first > 1 else 1.0
                share = share / share.sum()
                east = np.deg2rad(lon[last] - lon[first]) * np.cos(np.deg2rad((lat[first] + lat[last]) / 2))
                speed = (east + 1j * np.deg2rad(lat[last] - lat[first])) * EARTH_M / span
                rows.append((buoy, ((t[first] + t[last]) / 2 - cutoff) / DAY, lat[piece] @ share, lon[piece] @ share,
                             speed, flow[piece] @ share, wind[piece] @ share, lagged[piece] @ share))
            first = last
    table = np.array(rows, complex).reshape(-1, 8)
    return {"buoy": table[:, 0].real.astype(int), "day": table[:, 1].real, "lat": table[:, 2].real, "lon": table[:, 3].real,
            "speed": table[:, 4], "flow": table[:, 5], "wind": table[:, 6], "slab": table[:, 7]}, np.array(slabs)


class Covariance:
    def __init__(self, p):
        self.p = p
        self.scales = ((p["small_share"], p["small_km"], p["small_days"]), (1 - p["small_share"], p["large_km"], p["large_days"]))
        self.drift = p["westward"] * 86.4

    def amplitude(self, energy):
        return np.sqrt(self.p["eddy_floor"] ** 2 + self.p["eddy_ratio"] ** 2 * energy)

    def eddies(self, dx, dy, lag, scale):
        dx = dx + self.drift * lag
        xx, yy = dx * dx, dy * dy
        uu = vv = uv = 0.0
        for share, length, memory in self.scales:
            e = np.exp(-(xx + yy) / (2 * length * length)) * (share * np.exp(-np.abs(lag) / memory) * scale)
            uu, vv, uv = uu + e * (1 - yy / length ** 2), vv + e * (1 - xx / length ** 2), uv + e * dx * dy / length ** 2
        return uu, vv, uv

    def own(self, lag, rate, energy):
        p, size = self.p, np.abs(lag)
        turning = p["inertial"] ** 2 * np.exp(-size / p["inertial_days"])
        tidal = p["tidal"] ** 2 * np.exp(-size / p["tidal_days"])
        slow = (p["slip"] ** 2 + p["slip_energy"] ** 2 * energy) * np.exp(-size / p["slip_days"])
        return slow + turning * np.cos(rate * lag) + tidal * np.cos(TIDE * lag), turning * np.sin(rate * lag) + tidal * np.sin(TIDE * lag)

    def matrix(self, lat, lon, day, energy, buoy):
        dx, dy = offsets(lat[:, None], lon[:, None], lat[None], lon[None])
        lag, scale = day[:, None] - day[None], self.amplitude(energy)
        uu, vv, uv = self.eddies(dx, dy, lag, scale[:, None] * scale[None])
        same = buoy[:, None] == buoy[None]
        rate = spin((lat[:, None] + lat[None]) / 2) * DAY
        along, across = self.own(lag, rate, energy[:, None] * energy[None])
        along, across = along * same, across * same
        full = np.block([[uu + along, uv + across], [uv - across, vv + along]])
        full[np.diag_indices(2 * len(lat))] += self.p["noise"] ** 2 + 1e-10
        return full

    def processes(self, energy, rate):
        p = self.p
        return ((np.hypot(p["slip"], p["slip_energy"] * energy), p["slip_days"], 0.0),
                (p["inertial"], p["inertial_days"], rate), (p["tidal"], p["tidal_days"], TIDE))


def groups(obs, limit=80.0, largest=14):
    names = sorted(set(obs["buoy"].tolist()))
    place = {b: np.column_stack([obs["lat"], obs["lon"]])[obs["buoy"] == b][::4] for b in names}
    parent, size, links = {b: b for b in names}, {b: 1 for b in names}, []

    def root(b):
        while parent[b] != b:
            b = parent[b]
        return b

    for k, a in enumerate(names):
        for b in names[k + 1:]:
            pa, pb = place[a], place[b]
            if abs(pa[:, 0].mean() - pb[:, 0].mean()) <= 5 and abs(pa[:, 1].mean() - pb[:, 1].mean()) <= 7:
                gap = great_circle_km(pa[:, None, 0], pa[:, None, 1], pb[None, :, 0], pb[None, :, 1]).min()
                if gap < limit:
                    links.append((gap, a, b))
    for _, a, b in sorted(links):
        a, b = root(a), root(b)
        if a != b and size[a] + size[b] <= largest:
            parent[b] = a
            size[a] += size[b]
    out = {}
    for b in names:
        out.setdefault(root(b), []).append(b)
    return list(out.values())


def response_basis(flow, wind, slab):
    return flow, wind, 1j * wind, slab, 1j * slab


def fit_response(obs, energy, covariance, prior_mean, prior_spread):
    precision = np.diag(1 / np.asarray(prior_spread) ** 2)
    score = precision @ np.asarray(prior_mean)
    if len(obs["day"]):
        design = np.column_stack([stacked(v) for v in response_basis(obs["flow"], obs["wind"], obs["slab"])])
        target = stacked(obs["speed"])
        for members in groups(obs):
            pick = np.isin(obs["buoy"], members)
            both = np.r_[pick, pick]
            root = lower_root(covariance.matrix(obs["lat"][pick], obs["lon"][pick], obs["day"][pick], energy[pick], obs["buoy"][pick]))
            white = solve_triangular(root, np.column_stack([target[both], design[both]]), lower=True, check_finite=False)
            precision = precision + white[:, 1:].T @ white[:, 1:]
            score = score + white[:, 1:].T @ white[:, 0]
    spread = np.linalg.inv(precision)
    return spread @ score, (spread + spread.T) / 2


def wander(rng, times, members, sigma, memory, rate):
    draw = lambda: rng.standard_normal(members) + 1j * rng.standard_normal(members)
    out = np.zeros((len(times), members), complex)
    now = sigma * draw()
    out[0] = now
    for k in range(1, len(times)):
        step = times[k] - times[k - 1]
        keep = np.exp(-step / memory)
        now = now * keep * np.exp(-1j * rate * step) + sigma * np.sqrt(max(1 - keep * keep, 0.0)) * draw()
        out[k] = now
    return out


class RandomEddies:
    def __init__(self, rng, covariance, members, waves):
        self.parts = []
        for share, length, memory in covariance.scales:
            count = waves if share > 0.5 else waves // 2
            k = rng.standard_normal((count, 2)) / length
            speed = np.clip(rng.standard_cauchy(count), -40, 40) / memory + k[:, 0] * covariance.drift
            weight = rng.standard_normal((2, count, members)) * np.sqrt(share / count) * length
            self.parts.append([a.astype(np.float32) for a in (k, speed, weight[0], weight[1])])

    def flow(self, east, north, day, paired):
        east, north, day, total = np.float32(east), np.float32(north), np.float32(day), 0.0
        for k, speed, cosine, sine in self.parts:
            phase = np.outer(east, k[:, 0]) + np.outer(north, k[:, 1]) + np.multiply.outer(day, speed)
            c, s = np.cos(phase), np.sin(phase)
            if paired:
                slope = c * sine.T - s * cosine.T
                total = total - slope @ k[:, 1] + 1j * (slope @ k[:, 0])
            else:
                total = total - ((c * k[:, 1]) @ sine - (s * k[:, 1]) @ cosine) + 1j * ((c * k[:, 0]) @ sine - (s * k[:, 0]) @ cosine)
        return total


def ensemble(buoy, tracks, obs, energy, slabs, response, winds, currents, covariance, cutoff, settings, leads, members, seed):
    rng = np.random.default_rng([seed, buoy])
    t0, lat0, lon0 = tracks[buoy][-1]
    begin = (t0 - cutoff) / DAY
    step = settings["step_hours"] / 24
    before = np.linspace(begin, 0, max(int(np.ceil(-begin / step - 1e-9)), 1) + 1) if begin < 0 else np.zeros(1)
    after = np.arange(1, int(np.ceil(max(leads) / step - 1e-9)) + 1) * step
    nodes = np.r_[before, after]
    path = np.empty(2 * len(nodes) - 1)
    path[::2], path[1::2] = nodes, (nodes[1:] + nodes[:-1]) / 2
    rate = spin(lat0) * DAY
    home = currents.energy(np.array([lat0]), np.array([lon0]))[0]

    distance = great_circle_km(lat0, lon0, obs["lat"], obs["lon"])
    pick = np.flatnonzero((distance < settings["neighbour_km"]) | (obs["buoy"] == buoy))
    if len(pick) > settings["most_observations"]:
        rank = distance[pick] / 50 - obs["day"][pick] / 3 - 100 * (obs["buoy"][pick] == buoy)
        pick = np.sort(pick[np.argsort(rank, kind="stable")[:settings["most_observations"]]])
    lat, lon, day, owner, local = (obs[k][pick] for k in ("lat", "lon", "day", "buoy", "speed"))
    power = energy[pick]
    mine = owner == buoy
    beta = response[0][:, None] + np.linalg.cholesky(response[1]) @ rng.standard_normal((len(response[0]), members))
    eddies = RandomEddies(rng, covariance, members, settings["waves"])

    noise = 0.0
    for sigma, memory, turn in covariance.processes(home, rate):
        everything = np.r_[day[mine], path]
        order = np.argsort(everything, kind="stable")
        drawn = np.empty((len(everything), members), complex)
        drawn[order] = wander(rng, everything[order], members, sigma, memory, turn)
        noise = noise + drawn
    ahead = noise[mine.sum():]
    gusts = wander(rng, path, members, 1.0, settings["wind_error_days"], 0.0)

    if len(pick):
        basis = response_basis(obs["flow"][pick], obs["wind"][pick], obs["slab"][pick])
        explained = np.column_stack([stacked(v) for v in basis]) @ beta
        east, north = offsets(lat, lon, lat0, lon0)
        prior = covariance.amplitude(power)[:, None] * eddies.flow(east, north, day, False)
        prior[mine] += noise[:mine.sum()]
        for other in sorted(set(owner[~mine].tolist())):
            who = np.flatnonzero(owner == other)
            for sigma, memory, turn in covariance.processes(power[who].mean(), spin(lat[who].mean()) * DAY):
                prior[who] += wander(rng, day[who], members, sigma, memory, turn)
        gap = stacked(local)[:, None] - explained - np.concatenate([prior.real, prior.imag])
        gap -= covariance.p["noise"] * rng.standard_normal(gap.shape)
        solved = cho_solve((lower_root(covariance.matrix(lat, lon, day, power, owner)), True), gap, check_finite=False)
        east_weight, north_weight = solved[:len(pick)].T, solved[len(pick):].T
        sizes = covariance.amplitude(power)

    def velocity(index, y, x, slab):
        now = path[index]
        wind = winds.at(now, y, x) + winds.error(now) * gusts[index]
        size = covariance.amplitude(currents.energy(y, x))
        total = ahead[index] + sum(b * v for b, v in zip(beta, response_basis(currents.at(cutoff + now * DAY, y, x), wind, slab)))
        if now > 0:
            total = total + currents.shift(cutoff + now * DAY, y, x)
        east, north = offsets(y, x, lat0, lon0)
        total = total + size * eddies.flow(east, north, np.full(members, now), True)
        if len(pick):
            lag = now - day
            dx, dy = offsets(y[:, None], x[:, None], lat[None], lon[None])
            uu, vv, uv = covariance.eddies(dx, dy, lag, sizes)
            total = total + size * ((uu * east_weight + uv * north_weight).sum(1) + 1j * (uv * east_weight + vv * north_weight).sum(1))
            if mine.any():
                along, across = covariance.own(lag, rate, home * power)
                along, across = along * mine, across * mine
                total = total + (east_weight @ along + north_weight @ across) + 1j * (north_weight @ along - east_weight @ across)
        return total, wind

    y, x, slab = np.full(members, lat0), np.full(members, lon0), np.full(members, slabs[buoy])
    seen = np.empty((len(nodes), members, 2))
    seen[0] = np.column_stack([y, x])
    damping = settings["slab_damping"]
    for k in range(len(nodes) - 1):
        h = (nodes[k + 1] - nodes[k]) * DAY
        move, wind = velocity(2 * k, y, x, slab)
        ym = y + np.rad2deg(move.imag * h / 2 / EARTH_M)
        xm = x + np.rad2deg(move.real * h / 2 / EARTH_M / np.cos(np.deg2rad(y)))
        decay = np.exp(-(damping / DAY + 1j * spin(y)) * h / 2)
        move, middle = velocity(2 * k + 1, ym, xm, decay * slab + wind * h / 2 * np.sqrt(decay) * 1e-4)
        y = np.clip(y + np.rad2deg(move.imag * h / EARTH_M), -85, 85)
        x = x + np.rad2deg(move.real * h / EARTH_M / np.cos(np.deg2rad(ym)))
        slab = decay * decay * slab + middle * h * decay * 1e-4
        seen[k + 1] = np.column_stack([y, x])
    out = np.empty((members, len(leads), 2))
    for j, lead in enumerate(leads):
        k = int(np.clip(np.searchsorted(nodes, lead - 1e-9), 1, len(nodes) - 1)) if len(nodes) > 1 else 0
        share = 0.0 if k == 0 else (lead - nodes[k - 1]) / (nodes[k] - nodes[k - 1])
        share = min(max(share, 0.0), 1.0)
        out[:, j] = seen[k] if share > 1 - 1e-9 else (1 - share) * seen[k - 1] + share * seen[k]
    return out
