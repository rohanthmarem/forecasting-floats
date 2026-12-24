import numpy as np
from scipy.stats import ncx2

EDGES = (4.0, 8.0, 16.0, 32.0)
REWARD_DAYS = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
REWARDS = np.array([[5, 2, 1, 0], [10, 4, 2, 0], [25, 10, 5, 1], [50, 20, 10, 2], [100, 40, 20, 5]], float)
RADII = np.arange(0.0, 401.0)
KM_PER_DEGREE = np.pi / 180 * 6371.0088
_tables = {}


def blurred_bands(width):
    key = round(float(np.clip(width, 1.0, 60.0)) * 2) / 2
    if key not in _tables:
        inside = np.stack([ncx2.cdf((edge / key) ** 2, 2, np.maximum((RADII / key) ** 2, 1e-9)) for edge in EDGES])
        _tables[key] = np.diff(np.concatenate([np.zeros((1, len(RADII))), inside]), axis=0), inside[-1]
    return _tables[key]


def look_up(table, radius):
    radius = np.clip(radius, 0, RADII[-1] - 1.001)
    k = radius.astype(np.int64)
    return (1 - radius + k) * table[k] + (radius - k) * table[k + 1]


def best_points(cloud, leads, blur, least_blur, candidates=96, sweeps=2):
    members, days = cloud.shape[:2]
    middle = np.median(cloud, axis=0)
    shrink = np.cos(np.deg2rad(middle[:, 0]))
    if blur <= 0:
        return middle
    east = (cloud[..., 1] - middle[:, 1]) * shrink * KM_PER_DEGREE
    north = (cloud[..., 0] - middle[:, 0]) * KM_PER_DEGREE
    spots = np.stack([east, north], axis=-1)
    scatter = np.median(np.hypot(east, north), axis=0) / 1.177
    widths = np.maximum(blur * scatter, least_blur)
    reward, alive = [], []
    for lead, width in zip(leads, widths):
        bands, inside = blurred_bands(width)
        reward.append(REWARDS[int(np.argmin(np.abs(REWARD_DAYS - lead)))] @ bands)
        alive.append(inside)
    chosen = np.zeros((days, 2))
    distance = lambda d: np.hypot(*(spots[:, d] - chosen[d]).T)
    subset = np.unique(np.linspace(0, members - 1, min(members, candidates)).astype(int))
    lattice = np.array([[a, b] for a in (-1, -0.5, 0, 0.5, 1) for b in (-1, -0.5, 0, 0.5, 1)])
    for _ in range(sweeps):
        for d in range(days):
            survived, later, chain = np.full(members, 1 / members), np.zeros(members), np.ones(members)
            for q in range(d):
                survived = survived * look_up(alive[q], distance(q))
            for q in range(d + 1, days):
                later += chain * look_up(reward[q], distance(q))
                chain = chain * look_up(alive[q], distance(q))

            def value(points):
                r = np.hypot(points[:, None, 0] - spots[None, :, d, 0], points[:, None, 1] - spots[None, :, d, 1])
                return (survived * (look_up(reward[d], r) + later * look_up(alive[d], r))).sum(1)

            points = np.concatenate([chosen[d][None], np.zeros((1, 2)), spots[subset, d]])
            best = points[np.argmax(value(points))]
            for reach in (0.8, 0.4, 0.2, 0.1):
                points = np.concatenate([best[None], best + lattice * widths[d] * reach])
                best = points[np.argmax(value(points))]
            chosen[d] = best
    return np.column_stack([middle[:, 0] + chosen[:, 1] / KM_PER_DEGREE, middle[:, 1] + chosen[:, 0] / KM_PER_DEGREE / shrink])
