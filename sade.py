"""Sade 0.1 · offline stereo rain prototype. Run python sade.py with NumPy, SciPy and FFmpeg."""
import subprocess
import numpy as np
from scipy import signal

RATE = 48000
SECONDS = 36
N = RATE * SECONDS
# Relative energy in frequency bands starting at 40, 200, 500, 1000, 2000, 4000, 8000 Hz.
# Approximate targets from Freesound previews. No recordings needed at runtime.
TARGET = {
    "Teltta": [-13, -8, -6, -6.7, -8, -11, -12],  # Bronxio 397916
    "Pelti": [-23, -15, -6, -3.6, -7, -13.5, -16],  # digifishmusic 23087
    "Vesi": [-6, -7.6, -10, -7.5, -9, -14, -10],  # Mjeno 399281
}


def rain(seed):
    rng = np.random.default_rng(seed)
    time = np.arange(N) / RATE
    intensity = np.interp(time, [0, 6, 12, 17, 23, 30, 36],
                          [.17, .24, .65, .95, .82, .23, .09])
    intensity *= 1 + .11*np.sin(time*2.7) + .07*np.sin(time*4.6)
    hits = np.flatnonzero(rng.random(N) < intensity * 290 / RATE)
    sizes = rng.beta(2, 4, hits.size)
    positions = rng.uniform(-1, 1, hits.size)
    return intensity, list(zip(hits, sizes, positions))


def impact(surface, size, rng):
    # The diffuse part of each impact and the object's vibration decay separately.
    t = np.arange(4800) / RATE
    noise = rng.standard_normal(len(t))
    pitch = rng.uniform(.86, 1.15) * (1.2 - .48*size)
    if surface == "Teltta":
        body = np.sin(2*np.pi*470*pitch*t)
        return (noise + .65*body) * np.exp(-t/(.003 + .006*size))
    if surface == "Pelti":
        modes = np.array([846, 963, 1070, 1280, 1490, 1740, 2430, 3370])
        weights = rng.normal(0, .16, len(modes))
        freq = modes * rng.uniform(.86, 1.14)
        ring = (weights[:, None]*np.sin(2*np.pi*freq[:, None]*t)).sum(axis=0)
        return noise*np.exp(-t/.002) + ring*np.exp(-t/(.003 + .005*size))
    splash = noise * np.exp(-t/.004)
    if rng.random() < .19*size:
        delay = t - rng.uniform(.002, .009)
        u = np.maximum(0, delay)
        freq = rng.uniform(650, 2900)*pitch
        bubble = np.sin(2*np.pi*freq*(u + 2.8*u*u))
        splash += .80*bubble*np.exp(-u/.006)*(1-np.exp(-u/.0007))
    return splash


def balance(audio, target):
    # One fixed, smooth EQ per render keeps the shower's dynamics intact.
    edges = [40, 200, 500, 1000, 2000, 4000, 8000, 16000]
    f, power = signal.welch(audio, RATE, nperseg=4096, axis=0)
    energy = [power[(f >= lo) & (f < hi)].sum()
              for lo, hi in zip(edges, edges[1:])]
    gain = np.sqrt(10**(np.array(target)/10) / energy)
    centers = np.sqrt(np.multiply(edges[1:], edges[:-1]))
    taps = signal.firwin2(2049, [0, 35, *centers, 19500, RATE/2],
                          [0, 0, *gain, 0, 0], fs=RATE)
    return signal.oaconvolve(audio, taps[:, None], mode="same", axes=0)


def render(surface, intensity, drops):
    rng = np.random.default_rng(815)
    spread, floor, exponent = {
        "Teltta": (.68, .10, 1.5),
        "Pelti": (1.41, .083, 2.0),
        "Vesi": (.78, .34, 1.6),
    }[surface]
    common = rng.standard_normal((N, 1))
    sound = common + spread*rng.standard_normal((N, 2))
    sound *= floor*np.sqrt(intensity[:, None])
    for start, size, pan in drops:
        hit = impact(surface, size, rng)[:N-start]
        angle = np.pi/4 + pan*spread*.55
        gains = np.array([np.cos(angle), np.sin(angle)]) * size**exponent
        sound[start:start+len(hit)] += hit[:, None]*gains
    sound = balance(sound, TARGET[surface])
    fade = np.linspace(0, 1, RATE//4)[:, None]
    sound[:len(fade)] *= fade
    sound[-len(fade):] *= fade[::-1]
    return sound


def export(surface, sound):
    # Integrated loudness measurement followed by a constant gain.
    pcm = (sound/np.max(np.abs(sound))*.85).astype("<f4")
    cmd = ["ffmpeg", "-hide_banner", "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", "-"]
    result = subprocess.run(cmd + ["-af", "ebur128", "-f", "null", "-"],
                            input=pcm.tobytes(), stderr=subprocess.PIPE, check=True)
    lufs = float(result.stderr.decode().rsplit("I:", 1)[1].split()[0])
    gain = min(-25-lufs, 0)
    subprocess.run(cmd + ["-v", "error", "-af", f"volume={gain}dB", "-b:a", "320k",
                          "-y", f"Sade-01-{surface}.mp3"], input=pcm.tobytes(), check=True)
    print(surface, lufs + gain, "LUFS")


if __name__ == "__main__":
    weather = rain(12345)
    print(len(weather[1]), "drops")
    for material in TARGET:
        export(material, render(material, *weather))
