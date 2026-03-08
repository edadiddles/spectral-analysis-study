# Phase 2 — FFT & Spectral Representations
### Spectral Analysis Learning Path | Deep Dive

**2–3 weeks · 4 core concepts · 2 build assignments · 4 checkpoints**

---

## Why This Phase Exists

In Phase 1 you built an O(N²) DFT and felt its cost directly. At N=1024 samples that is already 1 million operations. One second of audio at 44100 Hz with N=2048 would require nearly 4 billion. That is not a pipeline — it is a simulation.

The Fast Fourier Transform (FFT) solves this by exploiting a structural redundancy in the DFT computation: many of the complex exponentials evaluated across different bins are identical up to a sign. Cooley-Tukey's insight was to reorganize the computation to share this work recursively, reducing the cost to O(N log N). At N=2048 that is a ~200x speedup. At N=1048576 it is a ~50,000x speedup.

This phase also introduces the two spectral representations that every ML feature pipeline consumes: the **Power Spectral Density (PSD)** and the **Short-Time Fourier Transform (STFT)**. By the end you will have built a spectrogram from scratch — the direct input to Phase 3 feature extraction.

> **Phase 1 prerequisite:** You should have a working O(N²) DFT that produces correct magnitudes verified against numpy.fft.

---

## Concept 1 of 4 — The Cooley-Tukey FFT

### The Core Insight

Recall the DFT formula: `X[k] = Σ x[n] · e^(-2πikn/N)`. Now split the sum into even-indexed and odd-indexed samples:

```
X[k] = E[k] + W^k · O[k]
```

Where:
- `E[k]` = DFT of even-indexed samples `x[0], x[2], x[4]...`
- `O[k]` = DFT of odd-indexed samples `x[1], x[3], x[5]...`
- `W = e^(-2πi/N)` is the twiddle factor

Each sub-DFT has N/2 points, costing (N/2)² = N²/4 each. Two sub-DFTs cost N²/2 total — half the original cost. Apply recursively log₂(N) times → O(N log N).

### The Periodicity Trick

The twiddle factor W^k has period N/2. This means `W^(k + N/2) = −W^k`. So you only need to compute N/2 unique twiddle factors, and you get the second half of the output for free by negating:

```
X[k]     = E[k] + W^k · O[k]
X[k+N/2] = E[k] − W^k · O[k]
```

These two equations are the **butterfly** — named for the shape of the signal flow diagram. Each butterfly takes 1 complex multiplication and 2 complex additions. An N-point FFT requires `N/2 · log₂(N)` butterflies total.

At N=1024: **5,120 butterflies** vs **1,048,576 DFT multiplications**.

### Recursive to Iterative: The Bit-Reversal Reorder

The recursive FFT reorders input naturally through recursion. The iterative (in-place) version must explicitly reorder the input array before processing using **bit-reversal permutation**: the index of each element in the reordered array is the binary reversal of its original index.

| Original Index | Binary | Reversed | New Index |
|---|---|---|---|
| 0 | 000 | 000 | 0 |
| 1 | 001 | 100 | 4 |
| 2 | 010 | 010 | 2 |
| 3 | 011 | 110 | 6 |

After bit-reversal, the input is arranged so that the iterative butterfly stages process data in the correct order without additional memory allocation.

### The Algorithm Stages

| Stage | Operation | Detail |
|---|---|---|
| 1 | `bit_reverse_swap(x)` | Reorder input array in-place using bit-reversal permutation. O(N). |
| 2 | `for s in 1..log2(N):` | Outer loop: s is the current stage. There are log₂(N) stages. |
| 3 | `m = 2^s` | Block size at this stage doubles each iteration: 2, 4, 8, ..., N. |
| 4 | `W_m = e^(-2πi/m)` | Twiddle factor base for this stage. Computed once per stage. |
| 5 | `butterfly(k, j)` | Apply butterfly to pairs within each block. N/2 butterflies per stage. |

> **Systems insight:** The iterative FFT has excellent cache behavior: all memory accesses within a butterfly are to adjacent or nearby addresses. This is why production FFT libraries (FFTW, Intel MKL) can achieve near-theoretical peak FLOP rates. The recursive version blows the cache at deep recursion levels.

---

## Concept 2 of 4 — Power Spectral Density

### What It Is

The FFT output `X[k]` is a complex number. For most ML tasks, you do not need the phase — you need the **power**: how much energy is present at each frequency.

```
P[k] = |X[k]|² = X[k].re² + X[k].im²
```

- `P[k]` is always non-negative — easier to work with statistically than complex amplitudes.
- Phase information is discarded. For most classification tasks, this is desirable: the same pattern shifted in time should produce the same features.
- Squaring amplifies the contrast between strong and weak frequency components, making peaks easier to detect.

### Normalisation Variants

Different libraries normalise FFT output differently. This causes silent bugs when comparing features across codebases.

| Variant | Formula | When to Use |
|---|---|---|
| No normalisation | `X[k] = Σ x[n] · W^(kn)` | Default in numpy.fft.fft. Output magnitude scales with N. Use when normalising downstream anyway. |
| 1/N normalisation | `X[k] = (1/N) Σ x[n] · W^(kn)` | Output is N-independent. Parseval's theorem holds. Use when comparing signals of different lengths. |
| 1/√N normalisation | `X[k] = (1/√N) Σ x[n] · W^(kn)` | Symmetric forward/inverse. Common in signal processing literature. |

> **Production hazard:** Always check the normalisation convention when integrating a new FFT library. A silent 2x or N× magnitude difference between training and inference will degrade model performance in ways that are very hard to diagnose.

---

## Concept 3 of 4 — Windowing Functions

### The Leakage Problem

The FFT assumes your signal is periodic: it treats the N-sample chunk as if it repeats infinitely. If the signal does not start and end at the same value, there is a discontinuity at the boundary. This discontinuity contains high-frequency content that does not exist in the original signal — it **leaks** into frequency bins where there should be nothing.

> **Concrete example:** A pure 440 Hz sine wave sampled for exactly an integer number of cycles will produce a single clean FFT spike. Sampled for a non-integer number of cycles, the same sine wave produces a smeared peak with energy bleeding across dozens of neighboring bins. The signal has not changed. Only the framing has.

### The Fix: Taper the Edges

Multiplying the signal chunk by a window function that tapers smoothly to zero at both edges eliminates the discontinuity. The cost is reduced frequency resolution: the effective bandwidth of each bin increases, so closely spaced frequencies are harder to distinguish.

| Window | Freq. Resolution | Leakage | Best For |
|---|---|---|---|
| Rectangular | Best | Worst — high sidelobes | Sinusoids at exactly integer bin frequencies |
| Hann | Good | Low — −31 dB sidelobes | General purpose. Default choice for audio and speech ML |
| Hamming | Good | Very low — −41 dB | Similar to Hann, slightly better sidelobe suppression |
| Blackman | Reduced | Excellent — −58 dB | When leakage suppression matters more than frequency precision |
| Flat-top | Poor | Very good | Accurate amplitude measurement |

### Hann Window Formula

```
w[n] = 0.5 · (1 − cos(2πn/N)),   n = 0, 1, ..., N−1
```

- At `n=0` and `n=N−1`: `w[n]=0`. At `n=N/2`: `w[n]=1`. Rises and falls smoothly.
- Apply by pointwise multiplication before FFT: `x_windowed[n] = x[n] · w[n]`.
- The window reduces effective signal amplitude. For power estimation, apply a correction factor: divide PSD by `sum(w[n]²)`.

### Overlap

Windowing discards information near the edges of each frame (where the taper suppresses signal). The standard fix is to **overlap** consecutive frames, typically by 50% (hop = N/2) or 75% (hop = N/4). Each sample appears in multiple frames, so no information is permanently lost.

| Parameter | Meaning |
|---|---|
| `window_size = N` | Length of each frame in samples |
| `hop_length = H` | Number of samples between frame starts |
| `overlap = N − H` | Number of shared samples between frames |
| `overlap %` | `(N−H)/N` |

Smaller hop = more overlap = more frames = higher temporal resolution = higher compute cost. Typical: 50% overlap (H=N/2) for general purpose; 75% (H=N/4) for high temporal resolution tasks.

---

## Concept 4 of 4 — The Short-Time Fourier Transform

### Why We Need It

The DFT of an entire signal gives you global frequency content: what frequencies are present across the whole recording. It tells you nothing about *when* those frequencies appear. For ML features, time matters: a bird call, a machine fault, a spoken phoneme all have frequency content that changes over time.

The STFT applies a windowed FFT to short, overlapping segments of the signal. Each segment produces one column of the spectrogram. The result is a 2D time–frequency representation.

### The Algorithm

For each frame t:
1. Extract samples `x[t·H : t·H + N]`
2. Apply window: `x_win = x_frame · w`
3. Compute FFT: `S[t] = FFT(x_win)`
4. Keep bins 0 to N/2 (unique bins for real input)

Output `S[t, k]` is a 2D matrix of complex values with shape `(num_frames, N/2 + 1)`.

### The Time-Frequency Tradeoff

The window size N is the single most important STFT parameter:

| Window Size | Frequency Resolution | Time Resolution | Good For |
|---|---|---|---|
| Large (e.g. N=4096) | High — bins are narrow | Low — each frame covers more time | Pitch analysis, tonal music, steady-state signals |
| Small (e.g. N=256) | Low — bins are wide | High — each frame covers a short slice | Transient detection, speech onset, anomaly timing |

> **The Heisenberg uncertainty principle of signal processing:** Time resolution and frequency resolution are inversely proportional. You cannot have both simultaneously. This is not a limitation of the algorithm — it is a mathematical property of how information is structured in time-varying signals.

### Reading a Spectrogram

The spectrogram is a heatmap: horizontal = time (frames), vertical = frequency (bins), color intensity = magnitude or power.

- **Horizontal band** = a sustained tone at a constant frequency
- **Vertical stripe** = a broadband transient (click, impact) at a specific time
- **Diagonal line** = a frequency sweep (chirp, Doppler shift)
- **Multiple horizontal bands** = harmonic content at integer multiples of a fundamental frequency
- **Near-zero everywhere** = silence

> **Build note:** Before writing any ML code, visualise spectrograms of your actual training data. The single most common source of wasted model training time is features extracted from data you have never visually inspected.

---

## Build Assignment 1 — Implement the FFT

> **Goal:** Implement Cooley-Tukey FFT recursively, then iteratively in-place. Verify against your Phase 1 DFT and numpy. Benchmark the speedup.

### Part A: Recursive FFT

1. Write a recursive `fft(x)` function. Base case: if `len(x)==1`, return x.
2. Split into even and odd: `evens = x[0::2]`, `odds = x[1::2]`.
3. Recurse: `E = fft(evens)`, `O = fft(odds)`.
4. Compute twiddle factors: `W[k] = e^(-2πik/N)` for k in `0..N/2-1`.
5. Combine: `X[k] = E[k] + W[k]*O[k]`, `X[k+N/2] = E[k] - W[k]*O[k]`.
6. Verify: output must match your Phase 1 DFT within 1e−10 on the same input.

### Part B: Iterative In-Place FFT

```python
def fft_iterative(x: list[complex]) -> list[complex]:
    N = len(x)
    assert N & (N - 1) == 0, 'N must be a power of 2'

    # Step 1: bit-reversal permutation
    j = 0
    for i in range(1, N):
        bit = N >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            x[i], x[j] = x[j], x[i]

    # Step 2: butterfly stages
    length = 2
    while length <= N:
        angle = -2 * math.pi / length
        W = complex(math.cos(angle), math.sin(angle))
        for i in range(0, N, length):
            w = complex(1, 0)
            for k in range(length // 2):
                u = x[i + k]
                v = x[i + k + length // 2] * w
                x[i + k]               = u + v
                x[i + k + length // 2] = u - v
                w *= W
        length <<= 1

    return x
```

### Part C: Benchmark

1. Benchmark both implementations at N = 256, 512, 1024, 2048, 4096.
2. Also benchmark your Phase 1 DFT at the same sizes.
3. Log or plot: runtime vs N for all three. Observe O(N²) vs O(N log N) curves diverging.
4. At what N does the iterative FFT become 10x faster than your DFT? 100x?

> **Expected result:** At N=4096, your iterative FFT should run approximately 1000x faster than your DFT. The recursive FFT will be fast but slower than iterative due to function call overhead and cache misses.

---

## Build Assignment 2 — STFT & Spectrogram

> **Goal:** Build a complete STFT pipeline on top of your FFT. Produce and visualise a power spectrogram from a real audio signal.

### Implementation

```python
import math
import numpy as np  # only for audio I/O and verification

def hann_window(N: int) -> list[float]:
    """Hann window of length N."""
    return [0.5 * (1 - math.cos(2 * math.pi * n / N)) for n in range(N)]

def stft(signal: list[float],
         window_size: int,
         hop_length: int) -> list[list[complex]]:
    """
    Returns S[frame][bin] as complex values.
    Only returns bins 0..window_size//2 (unique bins for real input).
    """
    window = hann_window(window_size)
    num_frames = 1 + (len(signal) - window_size) // hop_length
    n_bins = window_size // 2 + 1
    S = []
    for t in range(num_frames):
        start = t * hop_length
        frame = signal[start : start + window_size]
        windowed = [frame[n] * window[n] for n in range(window_size)]
        spectrum = fft_iterative([complex(s) for s in windowed])
        S.append(spectrum[:n_bins])
    return S

def power_spectrogram(S: list[list[complex]]) -> list[list[float]]:
    """Convert complex STFT to power (magnitude squared)."""
    return [[abs(s)**2 for s in frame] for frame in S]
```

### Verification & Visualisation Steps

1. Load a real audio file (e.g., a 2-second speech or music clip at 22050 Hz).
2. Run your STFT with `window_size=1024`, `hop_length=512` (50% overlap).
3. Compute power spectrogram. Convert to dB scale: `P_db[t][k] = 10 * log10(P[t][k] + 1e-10)`.
4. Visualise with `matplotlib.imshow`. Set `origin='lower'` so low frequencies appear at the bottom.
5. Verify shape: `num_frames` should equal `1 + (len(signal) - 1024) // 512`. Bins should be 513.
6. Cross-check against `librosa.stft` with identical parameters. Magnitude values should match.
7. Test on a chirp signal (frequency sweeping 200→2000 Hz): your spectrogram should show a clear diagonal.

### Experiment: Feel the Tradeoffs

Run your STFT three times on the same signal with different window sizes:

- `window_size=256, hop=128` — High time resolution, blurry frequency detail. Transients are sharp.
- `window_size=1024, hop=512` — Balanced. Good default for most audio ML tasks.
- `window_size=4096, hop=1024` — High frequency resolution. Tonal structure is clear, but transients smear across many frames.

> **What to look for:** Find a signal with both tonal content (a sustained note) and a transient (a click or consonant). No single window size will show both clearly. This is the uncertainty principle in action, not a bug in your code.

---

## Phase 2 Checkpoints

### Checkpoint 1 — FFT Algorithm
- Why does splitting the DFT into even and odd samples reduce the total computation?
- What is the twiddle factor and why does its periodicity matter?
- What is the butterfly operation and what does it compute?
- Why does the iterative FFT require a bit-reversal permutation before the main loop?

### Checkpoint 2 — Power Spectral Density
- What information is lost when you compute PSD from a complex FFT output?
- For which ML tasks does losing phase information hurt? For which tasks is it fine?
- If numpy.fft returns unnormalised output, how do bin magnitudes scale with N?

### Checkpoint 3 — Windowing
- Explain spectral leakage: what causes it and why does it matter for ML features?
- You are building a pipeline to detect narrow-band interference tones. Which window would you choose and why?
- Your pipeline uses 50% overlap. A signal is 44100 samples long and `window_size=1024`. How many frames are produced?

### Checkpoint 4 — STFT & Spectrograms
- You have a signal with events that last approximately 5ms. At 22050 Hz, what maximum window size preserves time resolution sufficient to detect them?
- What does a horizontal band in a spectrogram represent? A vertical stripe?
- Why do most spectrogram visualisations use a dB (log) scale rather than linear power?

---

## Resources

| Resource | Type | Why It Matters |
|---|---|---|
| Understanding DSP — Lyons | Book | Ch. 3–6 cover FFT, windowing, and spectral analysis at exactly the right depth. |
| Cooley & Tukey (1965) — original FFT paper | Paper (free) | Short and readable. Worth reading once to see the original derivation. |
| Reducible — FFT visualised (YouTube) | Video (free) | Best animated walkthrough of the butterfly diagram and bit-reversal. |
| FFTW documentation | Docs (free) | Read the algorithm section to see how a production FFT handles real-valued input optimisations. |
| librosa STFT source | Code (GitHub) | Read after building your own. Observe how they handle edge padding and normalisation. |

---

## What Comes Next — Phase 3 Preview

Phase 3 takes your power spectrogram and transforms it into the features that ML models actually consume. The first step is the **Mel filterbank**: a set of triangular bandpass filters, spaced logarithmically on the Mel scale, that compress the spectrogram into a perceptually-motivated representation. Applied to your STFT output, this is just matrix multiplication — but building the filter matrix from scratch requires understanding the Mel frequency formula, triangular filter construction, and the energy normalisation that makes filters behave consistently at different scales.

From there, log-scaling and the Discrete Cosine Transform produce **MFCCs**: the most widely used audio feature in production ML systems. Every step maps directly to what you have built in Phases 1 and 2.

> **Readiness signal:** You are ready for Phase 3 when your STFT produces correct spectrograms verified against librosa, and you can explain the window-size tradeoff from first principles.
