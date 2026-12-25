"""Sade 0.2 · offline stereo rain prototype. Run python sade.py with NumPy, SciPy and FFmpeg."""
import subprocess
import numpy as np
from scipy import signal

RATE = 48000
SECONDS = 36
N = RATE * SECONDS
# Relative energy in frequency bands starting at 40, 200, 500, 1000, 2000, 4000, 8000 Hz.
# Approximate targets from Freesound previews. No recordings needed at runtime.
TARGET = {
    "Teltta": [-11, -5, -5, -8, -11, -15, -17],  # Bronxio 397916
    "Pelti": [-18, -12, -6, -4, -7, -11, -14],  # digifishmusic 23087
    "Purkki": [-22, -13, -4, -5, -8, -13, -17],
    "Tynnyri": [-5, -5, -8, -10, -12, -16, -18],
    "Romu": [-10, -8, -8, -6, -6, -9, -15],
    "Outo": [-12, -6, -6, -6, -9, -11, -14],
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


def scrap(size, rng):
    # Small fragments make short ticks. Larger pieces bounce with the same modes.
    if size < .50:
        t = np.arange(600) / RATE
        return .25*rng.standard_normal(len(t))*np.exp(-t/.001)
    t = np.arange(9600) / RATE
    base = rng.uniform(580, 1650) if size < .66 else rng.uniform(105, 370)
    ring = np.zeros_like(t)
    for ratio in [1, 1.53, 2.71, 4.12, 6.37]:
        freq = base * ratio * rng.uniform(.92, 1.08)
        decay = rng.uniform(.017, .054)
        ring += np.sin(2*np.pi*freq*t)*np.exp(-t/decay)/np.sqrt(ratio)
    ring += rng.standard_normal(len(t))*np.exp(-t/.003)
    result = np.zeros(20400)
    gap = rng.uniform(.035, .105)
    start = 0
    for bounce in range(rng.integers(2, 5)):
        result[start:start+len(t)] += ring * .54**bounce
        start += int(RATE*gap)
        gap *= rng.uniform(.42, .65)
    return result


def impact(surface, size, rng):
    if surface == "Romu":
        return scrap(size, rng)
    # The diffuse part of each impact and the object's vibration decay separately.
    t = np.arange(4800) / RATE
    noise = rng.standard_normal(len(t))
    pitch = rng.uniform(.86, 1.15) * (1.2 - .48*size)
    if surface == "Teltta":
        # A soft attack and dropping pitch as the fabric relaxes.
        phase = pitch * (315*t + .95*(1-np.exp(-t/.003)))
        body = np.sin(2*np.pi*phase) + .36*np.sin(2*np.pi*1.63*phase)
        attack = 1 - np.exp(-t/.00065)
        return attack*(noise*np.exp(-t/.003) + size*body*np.exp(-t/.008))
    if surface == "Pelti":
        # Short clusters of broad resonances with a noisy contact tail.
        modes = rng.uniform([620, 920, 1370, 2100], [930, 1350, 2100, 3600])
        ring = sum(np.sin(2*np.pi*f*t) for f in modes)
        return (noise + .13*ring)*np.exp(-t/(.0025 + .003*size))
    if surface in ("Purkki", "Tynnyri"):
        # Fixed wall modes, different excitation for each point of contact.
        if surface == "Purkki":
            modes, decay = [574, 858, 1321, 2027, 3197], .022
        else:
            modes, decay = [114, 198, 317, 518, 879], .038
        hit = noise*np.exp(-t/.002)
        for i, freq in enumerate(modes):
            tone = np.sin(2*np.pi*freq*t)
            hit += rng.normal(0, .35)*tone*np.exp(-t*(1+.35*i)/decay)
        return hit
    if surface == "Outo":
        # The largest drops pull the resonance down, small ones bend upwards.
        freq = 2500 * pitch * (1-size)
        phase = freq*(t + (1-2*size)*5*t*t)
        whistle = np.sin(2*np.pi*phase)*np.sin(2*np.pi*freq*.24*t)
        return noise*np.exp(-t/.002) + whistle*np.exp(-t/.024)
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
        "Pelti": (1.41, .11, 1.65),
        "Purkki": (1.1, .10, 1.65),
        "Tynnyri": (.9, .12, 1.65),
        "Romu": (1.25, .055, 1.4),
        "Outo": (1.2, .08, 1.8),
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
                          "-y", f"Sade-02-{surface}.mp3"], input=pcm.tobytes(), check=True)
    print(surface, lufs + gain, "LUFS")


if __name__ == "__main__":
    weather = rain(12345)
    print(len(weather[1]), "drops")
    for material in TARGET:
        export(material, render(material, *weather))
