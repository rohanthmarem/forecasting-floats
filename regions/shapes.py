import numpy as np
from scipy.ndimage import gaussian_filter

EARTH_KM = 6371.0088
REACH = 10.0
CELL = 0.08
AXIS = np.arange(-REACH, REACH + CELL / 2, CELL)
EDGES = np.r_[AXIS - CELL / 2, AXIS[-1] + CELL / 2]
MASSES = np.r_[np.arange(0.40, 0.95, 0.01), np.arange(0.95, 0.9996, 0.0005)]


def to_km(lat, lon, lat0, lon0):
    lat, lon, lat0, lon0 = (np.radians(np.asarray(v, float)) for v in (lat, lon, lat0, lon0))
    turn = lon - lon0
    stretch = np.sqrt(2 / (1 + np.sin(lat0) * np.sin(lat) + np.cos(lat0) * np.cos(lat) * np.cos(turn)))
    east = EARTH_KM * stretch * np.cos(lat) * np.sin(turn)
    north = EARTH_KM * stretch * (np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(turn))
    return np.stack([east, north], axis=-1)


def to_degrees(points, lat0, lon0):
    east, north = np.asarray(points, float).T
    lat0, lon0 = np.radians(lat0), np.radians(lon0)
    radius = np.maximum(np.hypot(east, north), 1e-9)
    angle = 2 * np.arcsin(np.clip(radius / (2 * EARTH_KM), -1, 1))
    lat = np.arcsin(np.cos(angle) * np.sin(lat0) + north * np.sin(angle) * np.cos(lat0) / radius)
    lon = lon0 + np.arctan2(east * np.sin(angle), radius * np.cos(lat0) * np.cos(angle) - north * np.sin(lat0) * np.sin(angle))
    return np.column_stack([np.degrees(lat), np.degrees(lon)])


def middle_of(first, second):
    halfway = to_km(second[:, 0], second[:, 1], first[:, 0], first[:, 1]) / 2
    return np.concatenate([to_degrees(step[None], *start) for step, start in zip(halfway, first)])


class Cloud:
    def __init__(self, places, smoothing=1.0):
        self.lat0, self.lon0 = np.median(places, axis=0)
        points = to_km(places[:, 0], places[:, 1], self.lat0, self.lon0)
        self.middle = points.mean(0)
        self.root = np.linalg.cholesky(np.cov(points.T) + 1e-6 * np.eye(2))
        self.spread = float(np.sqrt(np.linalg.det(self.root)))
        unit = np.linalg.solve(self.root, (points - self.middle).T)
        counts, _, _ = np.histogram2d(*unit, bins=[EDGES, EDGES])
        smooth = gaussian_filter(counts, smoothing * len(points) ** (-1 / 6) / CELL, mode="constant", truncate=6)
        self.density = smooth / smooth.sum()
        ranked = np.sort(self.density, axis=None)[::-1]
        self.ranked, self.mass = ranked, np.cumsum(ranked)

    def cells(self, lat, lon, stretch):
        offset = np.linalg.solve(self.root, to_km(lat, lon, self.lat0, self.lon0) - self.middle)
        place = np.rint((offset / stretch + REACH) / CELL).astype(int)
        return place if ((place >= 0) & (place < len(AXIS))).all() else None

    def level(self, lat, lon, stretch=1.0):
        place = self.cells(lat, lon, stretch)
        if place is None:
            return 1.0
        height = self.density[tuple(place)]
        if height <= 0:
            return 1.0
        return float(self.mass[np.searchsorted(-self.ranked, -height, side="right") - 1])

    def log_density(self, lat, lon, stretch=1.0):
        place = self.cells(lat, lon, stretch)
        height = 0.0 if place is None else self.density[tuple(place)]
        return float(np.log(max(height, 1e-12)) - 2 * np.log(stretch * self.spread * CELL))

    def areas(self, masses=MASSES):
        return (np.searchsorted(self.mass, masses) + 1) * (CELL * self.spread) ** 2

    def threshold(self, mass):
        return self.ranked[min(np.searchsorted(self.mass, mass), len(self.ranked) - 1)]
