import numpy as np
from numba import njit, prange
from scipy.linalg import cho_factor, cho_solve

from tracks import KM, OMEGA

SCALES = (30, 60)
SOFT = (0, 40, 80)
SNAPSHOT_WEIGHTS = (0.1, 0.35, 0.55)
DEFAULT = dict(
    a30=0.45, a60=0.10, z30=0.15, z60=0.15, q0=0.25, q40=0.05, q80=0.05, r0=0.05, r40=0.15, r80=0.25, drift=1.0,
    dx=0.0077, dy=-0.0064, ux=0.0263, uy=-0.0066, sd=0.004, su=0.0045, lk=1.0, lo=0.0, wpow=0.05, blend=150.0,
    sA0=0.047, sA1=0.42, LA=78.0, TA=440.0, sB0=0.044, sB1=0.19, TB=20.7, pB=1.16, sC0=0.025, sC1=0.084, TC=280.0,
    swd=0.0015, sgd=0.075, sgb=0.067, noise=0.088, nk=0.3, nold=0.2, east=0.14,
    eA=1.0, eB=1.0, eC=1.0, eT=96.0, p0=0.3, eW=2.5, eWT=36.0, eS=0.8, wlat=0.0, gr=0.0, felt=1.0,
)
NAMES = list(DEFAULT)
INDEX = {name: i for i, name in enumerate(NAMES)}
I_a30 = 0
I_a60 = 1
I_z30 = 2
I_z60 = 3
I_q0 = 4
I_q40 = 5
I_q80 = 6
I_r0 = 7
I_r40 = 8
I_r80 = 9
I_drift = 10
I_dx = 11
I_dy = 12
I_ux = 13
I_uy = 14
I_sd = 15
I_su = 16
I_lk = 17
I_lo = 18
I_wpow = 19
I_blend = 20
I_sA0 = 21
I_sA1 = 22
I_LA = 23
I_TA = 24
I_sB0 = 25
I_sB1 = 26
I_TB = 27
I_pB = 28
I_sC0 = 29
I_sC1 = 30
I_TC = 31
I_swd = 32
I_sgd = 33
I_sgb = 34
I_noise = 35
I_nk = 36
I_nold = 37
I_east = 38
I_eA = 39
I_eB = 40
I_eC = 41
I_eT = 42
I_p0 = 43
I_eW = 44
I_eWT = 45
I_eS = 46
I_wlat = 47
I_gr = 48
I_felt = 49


def pack(params):
    return np.array([float({**DEFAULT, **params}[name]) for name in NAMES])


@njit
def bilinear(field, y, x):
    ny, nx = field.shape[-2], field.shape[-1]
    y = min(max(y, 0.0), ny - 1.001)
    x = min(max(x, 0.0), nx - 1.001)
    j, i = int(y), int(x)
    a, b = y - j, x - i
    c00, c10, c01, c11 = (1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b
    u = field[0, j, i] * c00 + field[0, j + 1, i] * c10 + field[0, j, i + 1] * c01 + field[0, j + 1, i + 1] * c11
    v = field[1, j, i] * c00 + field[1, j + 1, i] * c10 + field[1, j, i + 1] * c01 + field[1, j + 1, i + 1] * c11
    return u, v


@njit
def scalar_at(field, y, x):
    ny, nx = field.shape
    y = min(max(y, 0.0), ny - 1.001)
    x = min(max(x, 0.0), nx - 1.001)
    j, i = int(y), int(x)
    a, b = y - j, x - i
    return field[j, i] * (1 - a) * (1 - b) + field[j + 1, i] * a * (1 - b) + field[j, i + 1] * (1 - a) * b + field[j + 1, i + 1] * a * b


@njit
def wave_speed(lat):
    phi = np.radians(max(abs(lat), 10.0))
    return 2 * OMEGA * np.cos(phi) / 6.371e6 * (2.6 / (2 * OMEGA * np.sin(phi))) ** 2


@njit
def wind_at(gfs, gefs, t0, dt, t, lat, lon, blend):
    if t < t0 - 1:
        return bilinear(gefs[0], (lat - 14.0) / 0.5, (lon + 86.0) / 0.5)
    k = max((t - t0) / dt, 1.0)
    j = int(min(max(np.floor(k), 0), gfs.shape[0] - 2))
    w = min(max(k - j, 0.0), 1.0)
    y, x = (lat - 14.0) / 0.5, (lon + 86.0) / 0.5
    m = np.exp(-((max(t, 0.0) / blend) ** 2))
    u = v = 0.0
    if m > 1e-3:
        u0, v0 = bilinear(gfs[j], y, x)
        u1, v1 = bilinear(gfs[j + 1], y, x)
        u, v = m * ((1 - w) * u0 + w * u1), m * ((1 - w) * v0 + w * v1)
    if m < 1 - 1e-3:
        u0, v0 = bilinear(gefs[j], y, x)
        u1, v1 = bilinear(gefs[j + 1], y, x)
        u += (1 - m) * ((1 - w) * u0 + w * u1)
        v += (1 - m) * ((1 - w) * v0 + w * v1)
    return u, v


@njit
def shape_wind(u, v, p):
    speed = max(np.sqrt(u * u + v * v), 1.0)
    factor = (speed / 7.0) ** (-p[I_wpow])
    return u * factor, v * factor


@njit
def slant(lat, p):
    return -p[I_wlat] * (lat - 32.0) / 10.0


@njit
def current_at(sea, flow, flow_t0, t_sea, t, lat, lon, p):
    trust = 1 - p[I_east] * min(max((lon + 30.0) / 10.0, 0.0), 1.0)
    shift = p[I_drift] * wave_speed(lat) * 3.6 * (t - t_sea) / KM / np.cos(np.radians(lat))
    y, x = (lat - 16.0) / 0.08, (lon + shift + 84.96) / 0.08
    s = min(max(t / 240.0, 0.0), 1.0)
    u0, v0 = bilinear(sea[0], y, x)
    u1, v1 = bilinear(sea[1], y, x)
    u, v = (1 - s) * u0 + s * u1, (1 - s) * v0 + s * v1
    k = min(max((t - flow_t0) / 24.0, 0.0), flow.shape[0] - 1.001)
    j = int(k)
    w = k - j
    y, x = (lat - 16.04) / 0.16, (lon + 84.88) / 0.16
    u0, v0 = bilinear(flow[j], y, x)
    u1, v1 = bilinear(flow[j + 1], y, x)
    return trust * (u + (1 - w) * u0 + w * u1), trust * (v + (1 - w) * v0 + w * v1)


@njit
def rough_at(rough, lat, lon):
    return scalar_at(rough, (lat - 16.0) / 0.08, (lon + 84.96) / 0.08)


@njit
def confidence(rough, p):
    return min(max(1.0 - p[I_gr] * (rough - 0.17) / 0.1, 0.5), 1.4)


@njit
def observe(sea, flow, flow_t0, t_sea, rough, gfs, gefs, wt0, wdt, lat, lon, times, felt, p):
    n = len(lat)
    out = np.zeros((n, 6))
    for i in range(n):
        out[i, 4] = rough_at(rough, lat[i], lon[i])
        sure = confidence(out[i, 4], p)
        u, v = current_at(sea, flow, flow_t0, t_sea, times[i], lat[i], lon[i], p)
        out[i, 0], out[i, 1] = sure * u, sure * v
        u, v = wind_at(gfs, gefs, wt0, wdt, times[i], lat[i], lon[i], p[I_blend])
        if times[i] >= wt0 + wdt and p[I_felt] > 0:
            u, v = felt[i].real, felt[i].imag
        out[i, 2], out[i, 3] = shape_wind(u, v, p)
        out[i, 5] = slant(lat[i], p)
    return out


@njit
def level(rough, a, b):
    return np.sqrt(a * a + (b * rough) ** 2)


@njit
def covariance(lat, lon, times, buoy, seen, noise, p):
    n = len(lat)
    out = np.zeros((2 * n, 2 * n))
    slide = np.empty(n)
    sA, sB, sC = np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        slide[i] = p[I_drift] * wave_speed(lat[i]) * 3.6 * times[i]
        sA[i] = level(seen[i, 4], p[I_sA0], p[I_sA1])
        sB[i] = level(seen[i, 4], p[I_sB0], p[I_sB1])
        sC[i] = level(seen[i, 4], p[I_sC0], p[I_sC1])
    LA2 = p[I_LA] ** 2
    for i in range(n):
        gu, gv, wu, wv = seen[i, 0], seen[i, 1], seen[i, 2], seen[i, 3]
        for j in range(i + 1):
            gap = abs(times[i] - times[j])
            dx = (lon[i] - lon[j]) * KM * np.cos(np.radians(0.5 * (lat[i] + lat[j]))) + slide[i] - slide[j]
            dy = (lat[i] - lat[j]) * KM
            r2 = dx * dx + dy * dy
            uu = vv = uv = vu = 0.0
            if r2 < 14 * LA2:
                k = sA[i] * sA[j] * np.exp(-0.5 * r2 / LA2 - gap / p[I_TA])
                uu += k * (1 - dy * dy / LA2)
                vv += k * (1 - dx * dx / LA2)
                uv += k * dx * dy / LA2
                vu += k * dx * dy / LA2
            sw, sg = p[I_swd] ** 2, p[I_sgd] ** 2
            if buoy[i] == buoy[j]:
                k = sB[i] * sB[j] * np.exp(-((gap / p[I_TB]) ** p[I_pB])) + sC[i] * sC[j] * np.exp(-gap / p[I_TC])
                uu += k
                vv += k
                sg += p[I_sgb] ** 2
            hu, hv, xu, xv = seen[j, 0], seen[j, 1], seen[j, 2], seen[j, 3]
            dot, cross = sw * (wu * xu + wv * xv), sw * (wu * xv - wv * xu)
            uu += dot + sg * gu * hu
            vv += dot + sg * gv * hv
            uv += cross + sg * gu * hv
            vu += -cross + sg * gv * hu
            if i == j:
                uu += noise[i] ** 2
                vv += noise[i] ** 2
            out[i, j] = out[j, i] = uu
            out[n + i, n + j] = out[n + j, n + i] = vv
            out[i, n + j] = out[n + j, i] = uv
            out[n + i, j] = out[j, n + i] = vu
    return out


@njit
def correction(lat, lon, t, me, rough, obs, alpha, sigma, slide, buoy, chosen, count, p):
    LA2 = p[I_LA] ** 2
    mA, mB, mC = level(rough, p[I_sA0], p[I_sA1]), level(rough, p[I_sB0], p[I_sB1]), level(rough, p[I_sC0], p[I_sC1])
    here = p[I_drift] * wave_speed(lat) * 3.6 * t
    near_cos = np.cos(np.radians(lat))
    u = v = 0.0
    for q in range(count):
        j = chosen[q]
        gap = abs(t - obs[j, 2])
        dx = (lon - obs[j, 1]) * KM * 0.5 * (near_cos + obs[j, 3]) + here - slide[j]
        dy = (lat - obs[j, 0]) * KM
        r2 = dx * dx + dy * dy
        au, av = alpha[j, 0], alpha[j, 1]
        if r2 < 14 * LA2:
            k = mA * sigma[j, 0] * np.exp(-0.5 * r2 / LA2 - gap / p[I_TA])
            cross = dx * dy / LA2
            u += k * ((1 - dy * dy / LA2) * au + cross * av)
            v += k * (cross * au + (1 - dx * dx / LA2) * av)
        if buoy[j] == me:
            k = mB * sigma[j, 1] * np.exp(-((gap / p[I_TB]) ** p[I_pB])) + mC * sigma[j, 2] * np.exp(-gap / p[I_TC])
            u += k * au
            v += k * av
    return u, v


@njit(parallel=True)
def advance(sea, flow, flow_t0, t_sea, rough, gfs, gefs, wt0, wdt, start_lat, start_lon, response, gain, obs, alpha, sigma, slide, buoy, near, near_count, lean, offset, p, dt, draws):
    B, M = start_lat.shape
    steps = int(round(240 / dt))
    every = int(round(48 / dt))
    out = np.empty((B, M, 5, 2))
    keepA, keepB, keepC, keepW = np.exp(-dt / p[I_eT]), np.exp(-dt / p[I_TB]), np.exp(-dt / p[I_TC]), np.exp(-dt / p[I_eWT])
    for b in prange(B):
        for m in range(M):
            lat, lon = start_lat[b, m], start_lon[b, m]
            state = np.zeros(8)
            pu = pv = 0.0
            if m > 0:
                for c in range(6):
                    state[c] = np.sqrt(p[I_p0]) * draws[0, b, m, c]
            ru, rv = response[b, m, 0], response[b, m, 1]
            own = alpha.copy() if m > 0 else alpha
            if m > 0:
                for q in range(near_count[b]):
                    j = near[b, q]
                    own[j, 0] += lean[b, j, 0, 0] * offset[b, m, 0] + lean[b, j, 0, 1] * offset[b, m, 1]
                    own[j, 1] += lean[b, j, 1, 0] * offset[b, m, 0] + lean[b, j, 1, 1] * offset[b, m, 1]
            for n in range(steps):
                t = n * dt
                eu = ev = 0.0
                if m > 0:
                    r = rough_at(rough, lat, lon)
                    qA, qB, qC = p[I_eA] * level(r, p[I_sA0], p[I_sA1]), p[I_eB] * level(r, p[I_sB0], p[I_sB1]), p[I_eC] * level(r, p[I_sC0], p[I_sC1])
                    grow = p[I_eW] * min(1.0, (t + 0.5 * dt) / 168.0)
                    eu = p[I_eS] * (qA * state[0] + qB * state[2] + qC * state[4] + ru * grow * state[6] - rv * grow * state[7])
                    ev = p[I_eS] * (qA * state[1] + qB * state[3] + qC * state[5] + rv * grow * state[6] + ru * grow * state[7])
                a, o = lat, lon
                for stage in range(1 if n > 0 else 0, 2):
                    now = t + 0.5 * dt * stage
                    if stage == 1:
                        a = lat + pv * 1.8 * dt / KM
                        o = lon + pu * 1.8 * dt / KM / np.cos(np.radians(lat))
                    r = rough_at(rough, a, o)
                    gu, gv = current_at(sea, flow, flow_t0, t_sea, now, a, o, p)
                    sure = confidence(r, p)
                    gu, gv = sure * gu, sure * gv
                    wu, wv = wind_at(gfs, gefs, wt0, wdt, now, a, o, p[I_blend])
                    wu, wv = shape_wind(wu, wv, p)
                    cu, cv = correction(a, o, now, b, r, obs, own, sigma, slide, buoy, near[b], near_count[b], p)
                    tilt = slant(a, p)
                    pu = gain[b] * gu + (ru + tilt) * wu - rv * wv + cu + eu
                    pv = gain[b] * gv + (ru + tilt) * wv + rv * wu + cv + ev
                a = lat + pv * 3.6 * dt / KM
                o = lon + pu * 3.6 * dt / KM / np.cos(np.radians(lat))
                lat, lon = min(max(a, -80.0), 80.0), o
                if m > 0:
                    d = draws[n + 1, b, m]
                    for c in range(2):
                        state[c] = keepA * state[c] + np.sqrt(1 - keepA**2) * d[c]
                        state[2 + c] = keepB * state[2 + c] + np.sqrt(1 - keepB**2) * d[2 + c]
                        state[4 + c] = keepC * state[4 + c] + np.sqrt(1 - keepC**2) * d[4 + c]
                        state[6 + c] = keepW * state[6 + c] + np.sqrt(1 - keepW**2) * d[6 + c]
                if (n + 1) % every == 0:
                    k = (n + 1) // every - 1
                    out[b, m, k, 0] = lat
                    out[b, m, k, 1] = lon
    return out


def sea_fields(case, p):
    get = lambda name: np.float32(p[INDEX[name]])
    sea = np.stack([get("a30") * case["sea"][0] + get("a60") * case["sea"][1], get("z30") * case["sea"][0] + get("z60") * case["sea"][1]])
    ramp = np.clip(case["flow_t"] / 240, 0, 1).astype(np.float32)[:, None, None, None]
    flow = sum(((1 - ramp) * get(f"q{km}") + ramp * get(f"r{km}")) * case["flow"][:, s] for s, km in enumerate(SOFT))
    return sea, flow.astype(np.float32)


def gaussian_state(precision, shift, mean, spread):
    prior = np.eye(2) / spread**2
    total = precision + prior
    lift = shift + prior @ mean
    cover = np.linalg.inv(total)
    centre = cover @ lift
    score = -2 * np.log(spread) - 0.5 * np.log(np.linalg.det(total)) + 0.5 * lift @ centre - 0.5 * mean @ prior @ mean
    return score, centre, cover


def drogue_states(gram, lift, logit, p, rounds=12):
    get = lambda name: p[INDEX[name]]
    means = np.array([[get("dx"), get("dy")], [get("ux"), get("uy")]])
    spreads = (get("sd"), get("su"))
    B = len(logit)
    prior = 1 / (1 + np.exp(-np.clip(get("lk") * logit + get("lo"), -8, 8)))
    mean = prior[:, None] * means[0] + (1 - prior[:, None]) * means[1]
    weight = prior.copy()
    centres = np.repeat(means[None], B, 0)
    covers = np.array([[np.eye(2) * s**2 for s in spreads]] * B)
    evidence = 0.0
    for _ in range(rounds):
        evidence = 0.0
        for b in range(B):
            here = slice(2 * b, 2 * b + 2)
            precision = gram[here, here]
            shift = lift[here] - gram[here] @ mean.ravel() + precision @ mean[b]
            parts = [gaussian_state(precision, shift, means[c], spreads[c]) for c in range(2)]
            logs = np.array([parts[0][0] + np.log(prior[b]), parts[1][0] + np.log(1 - prior[b])])
            top = logs.max()
            share = np.exp(logs - top)
            evidence += top + np.log(share.sum())
            weight[b] = share[0] / share.sum()
            centres[b] = parts[0][1], parts[1][1]
            covers[b] = parts[0][2], parts[1][2]
            mean[b] = weight[b] * centres[b, 0] + (1 - weight[b]) * centres[b, 1]
    return mean, weight, centres, covers, evidence


def assimilate(case, p, every=12, span=168, old=300, stride=24, flow=None):
    sea, plain = sea_fields(case, p)
    flow = plain if flow is None else flow
    flow_t0, t_sea = float(case["flow_t"][0]), float(case["sea_t"])
    hist = case["hist"]
    index = np.arange(len(hist) - 1, len(hist) - 1 - span, -every)[::-1]
    if old > 0:
        index = np.r_[np.arange(index[0] - stride, max(0, len(hist) - 1 - old), -stride)[::-1], index]
    B, K = len(case["hlat"]), len(index)
    buoy = np.repeat(np.arange(B), K)
    use = np.repeat(case["moving"], K) & (np.tile(hist[index], B) >= -24 * np.repeat(case["age"], K))
    lat, lon = case["hlat"][:, index].ravel(), case["hlon"][:, index].ravel()
    speed = case["vs"][:, index].ravel()
    times = np.tile(hist[index].astype(float), B)
    buoy, lat, lon, speed, times = buoy[use], lat[use], lon[use], speed[use], times[use]
    get = lambda name: p[INDEX[name]]
    n = len(lat)
    seen = observe(sea, flow, flow_t0, t_sea, case["rough"], case["gfs"], case["gefs"], case["hrs"][0], case["hrs"][1] - case["hrs"][0], lat, lon, times, case["felt"][:, index].ravel()[use], p)
    noise = np.sqrt(get("noise") ** 2 + (get("nk") * case["noise"][buoy] / 43.2) ** 2 + get("nold") ** 2 * (times < case["hrs"][0] - 1))
    matrix = covariance(lat, lon, times, buoy, seen, noise, p)
    design = np.zeros((2 * n, 2 * B))
    row = np.arange(n)
    design[row, 2 * buoy], design[row, 2 * buoy + 1] = seen[:, 2], -seen[:, 3]
    design[n + row, 2 * buoy], design[n + row, 2 * buoy + 1] = seen[:, 3], seen[:, 2]
    y = np.r_[speed.real - seen[:, 0] - seen[:, 5] * seen[:, 2], speed.imag - seen[:, 1] - seen[:, 5] * seen[:, 3]]
    right = np.concatenate([y[:, None], design], 1)
    factor = cho_factor(matrix.astype(np.float32), lower=True, overwrite_a=True, check_finite=False)
    solved = cho_solve(factor, right.astype(np.float32), check_finite=False).astype(np.float64)
    for _ in range(2):
        solved += cho_solve(factor, (right - matrix @ solved).astype(np.float32), check_finite=False)
    gram = design.T @ solved[:, 1:]
    gram = 0.5 * (gram + gram.T)
    mean, weight, centres, covers, evidence = drogue_states(gram, design.T @ solved[:, 0], case["logit"], p)
    alpha = solved[:, 0] - solved[:, 1:] @ mean.ravel()
    nll = 0.5 * y @ solved[:, 0] + np.log(np.diag(factor[0]).astype(float)).sum() + n * np.log(2 * np.pi) - evidence
    au, av = alpha[:n], alpha[n:]
    swd, sgd, sgb = (get(k) ** 2 for k in ("swd", "sgd", "sgb"))
    common = swd * np.array([(seen[:, 2] * au + seen[:, 3] * av).sum(), (seen[:, 2] * av - seen[:, 3] * au).sum()])
    along = seen[:, 0] * au + seen[:, 1] * av
    gain = 1 + sgd * along.sum() + sgb * np.bincount(buoy, along, B)
    amp = lambda a, b: np.sqrt(get(a) ** 2 + (get(b) * seen[:, 4]) ** 2)
    phi = np.radians(np.maximum(np.abs(lat), 10))
    slide = get("drift") * 2 * OMEGA * np.cos(phi) / 6.371e6 * (2.6 / (2 * OMEGA * np.sin(phi))) ** 2 * 3.6 * times
    lean = -solved[:, 1:].reshape(2, n, B, 2).transpose(2, 1, 0, 3).copy()
    return dict(sea=sea, flow=flow, flow_t0=flow_t0, t_sea=t_sea, mean=mean, common=common, weight=weight, centres=centres, covers=covers, lean=lean, gain=gain,
                obs=np.stack([lat, lon, times, np.cos(np.radians(lat))], 1), alpha=np.stack([au, av], 1),
                sigma=np.stack([amp("sA0", "sA1"), amp("sB0", "sB1"), amp("sC0", "sC1")], 1), slide=slide, buoy=buoy, nll=nll / n, gram=gram, lift=design.T @ solved[:, 0])


def forecast(case, p, state, members=1, dt=12.0, seed=0):
    B = len(case["hlat"])
    lat, lon = case["start_lat"], case["start_lon"]
    obs = state["obs"]
    away = np.hypot((lon[:, None] - obs[None, :, 1]) * KM * np.cos(np.radians(lat))[:, None], (lat[:, None] - obs[None, :, 0]) * KM)
    close = (away < 900) | (np.arange(B)[:, None] == state["buoy"][None])
    count = close.sum(1)
    near = np.zeros((B, max(1, count.max())), np.int64)
    for b in range(B):
        near[b, : count[b]] = np.flatnonzero(close[b])
    steps = int(round(240 / dt))
    draws = np.zeros((1, 1, 1, 1))
    offset = np.zeros((B, members, 2))
    if members > 1:
        rng = np.random.default_rng(seed)
        half = (members - 1) // 2
        kicks = rng.standard_normal((B, half, 2))
        rank = (np.arange(half) + 0.5) / half
        for b in range(B):
            for c, chosen in enumerate((rank < state["weight"][b], rank >= state["weight"][b])):
                swing = kicks[b, chosen] @ np.linalg.cholesky(state["covers"][b, c]).T
                shift = state["centres"][b, c] - state["mean"][b]
                offset[b, 1 : half + 1][chosen] = shift + swing
                offset[b, half + 1 :][chosen] = shift - swing
        draws = np.zeros((steps + 1, B, members, 8))
        draws[:, :, 1 : half + 1] = rng.standard_normal((steps + 1, B, half, 8))
        draws[:, :, half + 1 :] = -draws[:, :, 1 : half + 1]
    response = state["mean"][:, None] + state["common"] + offset
    return advance(state["sea"], state["flow"], state["flow_t0"], state["t_sea"], case["rough"], case["gfs"], case["gefs"], case["hrs"][0], case["hrs"][1] - case["hrs"][0],
                   np.repeat(lat[:, None], members, 1), np.repeat(lon[:, None], members, 1), response, state["gain"], obs, state["alpha"], state["sigma"], state["slide"], state["buoy"], near, count, state["lean"], offset, p, dt, draws)
