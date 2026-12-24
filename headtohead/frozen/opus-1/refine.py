import numpy as np
from numba import njit

from dynamics import GRAVITY, Basin, calm_water, layer_speed, surface_flow
from engine import I_LA, I_TA, I_drift, I_east, I_sA0, I_sA1, confidence, level, rough_at, wave_speed
from tracks import KM, OMEGA


@njit
def spread_correction(lat, lon, rough, t, obs, alpha, sigma, slide, p):
    ny, nx = len(lat), len(lon)
    psi = np.zeros((ny, nx))
    flow = np.zeros((2, ny, nx))
    LA = p[I_LA]
    reach = np.sqrt(14.0) * LA
    for n in range(len(alpha)):
        fade = sigma[n, 0] * np.exp(-abs(t - obs[n, 2]) / p[I_TA])
        j0 = max(int((obs[n, 0] - reach / KM - lat[0]) / (lat[1] - lat[0])), 0)
        j1 = min(int((obs[n, 0] + reach / KM - lat[0]) / (lat[1] - lat[0])) + 2, ny)
        for j in range(j0, j1):
            dy = (lat[j] - obs[n, 0]) * KM
            side = KM * 0.5 * (np.cos(np.radians(lat[j])) + obs[n, 3])
            here = p[I_drift] * wave_speed(lat[j]) * 3.6 * t - slide[n]
            left, right = (-reach - here) / side + obs[n, 1], (reach - here) / side + obs[n, 1]
            i0 = max(int((left - lon[0]) / (lon[1] - lon[0])), 0)
            i1 = min(int((right - lon[0]) / (lon[1] - lon[0])) + 2, nx)
            for i in range(i0, i1):
                dx = (lon[i] - obs[n, 1]) * side + here
                r2 = dx * dx + dy * dy
                if r2 >= 14 * LA * LA:
                    continue
                k = fade * level(rough[j, i], p[I_sA0], p[I_sA1]) * np.exp(-0.5 * r2 / (LA * LA))
                psi[j, i] += 1000 * k * (-dy * alpha[n, 0] + dx * alpha[n, 1])
                cross = dx * dy / (LA * LA)
                flow[0, j, i] += k * ((1 - dy * dy / (LA * LA)) * alpha[n, 0] + cross * alpha[n, 1])
                flow[1, j, i] += k * (cross * alpha[n, 0] + (1 - dx * dx / (LA * LA)) * alpha[n, 1])
    return psi, flow


def prepare(case, p):
    lat, lon = 16.04 + 0.16 * np.arange(250), -84.88 + 0.16 * np.arange(531)
    if "basin" not in case:
        case["basin"] = Basin(lat, 0.16, calm_water(case["eta"], case["wet"], lat, 0.16), layer_speed)
        case["coarse_rough"] = np.array([[rough_at(case["rough"], a, b) for b in lon] for a in lat])
    rough = case["coarse_rough"]
    sure = np.array([[confidence(r, p) for r in row] for row in rough]) * (1 - p[I_east] * np.clip((lon + 30) / 10, 0, 1))
    return lat, lon, rough, sure


def refine_flow(case, p, state, mix, base=None, direction=1):
    lat, lon, rough, sure = prepare(case, p)
    eta, wet, times = case["eta"], case["wet"], case["flow_t"]
    first = int(np.flatnonzero(times >= 0)[0])
    track = (state["obs"], state["alpha"], state["sigma"], state["slide"], p)
    psi, _ = spread_correction(lat, lon, rough, times[first], *track)
    lift = np.where(wet, 2 * OMEGA * np.sin(np.radians(lat))[:, None] / GRAVITY * psi, 0)
    count = len(times) - 1 - first if direction > 0 else first - 1
    lifted = case["basin"].evolve(eta + lift, 24.0 * count, 1.2, 50.0, direction)
    plain = case["basin"].evolve(eta, 24.0 * count, 1.2, 50.0, direction)
    flow = (state["flow"] if base is None else base).copy()
    for n in range(0 if direction > 0 else 1, len(lifted)):
        if n > 0 and (np.array_equal(lifted[n], lifted[n - 1]) or np.array_equal(plain[n], plain[n - 1])):
            break
        frame = first + n * direction
        change = surface_flow(np.where(wet, lifted[n] - plain[n], 0), wet, lat)
        _, fixed = spread_correction(lat, lon, rough, times[frame], *track)
        fade = np.exp(-abs(times[frame] - times[first]) / p[I_TA])
        flow[frame] += (mix * (fade * change - fixed) / sure).astype(np.float32) * wet
    return flow
