import numpy as np
from ocean import KM, OMEGA, RAD, limit
from scipy import ndimage
from scipy.fft import dct, idct


def invert_vorticity(source, dx, dy, radius_squared):
    modes = 2 - 2 * np.cos(np.pi * np.arange(source.shape[1]) / source.shape[1])
    diagonal = 2 + dy**2 * (modes / dx**2 + 1 / radius_squared)
    diagonal[[0, -1]] -= 1
    spectrum = dct(source, axis=1)
    diagonal[0] = 1 / diagonal[0]
    spectrum[0] *= diagonal[0]
    for i in range(1, len(source)):
        diagonal[i] = 1 / (diagonal[i] - diagonal[i - 1])
        spectrum[i] = (spectrum[i] + spectrum[i - 1]) * diagonal[i]
    for i in range(len(source) - 2, -1, -1):
        spectrum[i] += diagonal[i] * spectrum[i + 1]
    return idct(spectrum, axis=1) * dy**2


def ocean_parameters(latitude):
    beta = 2 * OMEGA / 6371.0088 * np.cos(latitude * RAD)
    westward = np.interp(latitude, [16, 20, 26, 34, 42, 50, 56], [7.0, 4.5, 3.0, 2.1, 1.1, 0.5, 0.4])
    return beta, westward / beta


def tendency(f, wet, current):
    latitude = f.slat[:, None]
    dy = KM * np.mean(np.diff(f.slat))
    dx = KM * np.mean(np.diff(f.slon)) * np.cos(latitude * RAD)
    beta, radius_squared = ocean_parameters(latitude)
    ocean = np.clip((ndimage.distance_transform_edt(wet) - 6.0) / 8.0, 0.0, 1.0)
    flow = limit(current.astype(complex), 105.0)
    curl = np.gradient(flow.imag, axis=1) / dx - np.gradient(flow.real, axis=0) / dy
    advection = flow.real * np.gradient(curl, axis=1) / dx + flow.imag * (
        np.gradient(curl, axis=0) / dy + beta
    )
    stream = invert_vorticity(ocean * advection, dx, dy, radius_squared)
    rate = -np.gradient(stream, axis=0) / dy + 1j * np.gradient(stream, axis=1) / dx
    return limit(rate, 4.5).astype(np.complex64)
