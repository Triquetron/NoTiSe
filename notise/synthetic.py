import numpy as np

def sine(n: int, fs: float, freq: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / fs
    return np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))

def white_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n)

def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    x = np.fft.irfft(spec / np.sqrt(f), n)
    return (x - x.mean()) / x.std()
