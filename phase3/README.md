# Phase 3 — ML-Specific Frequency Features
### Spectral Analysis Learning Path | Deep Dive

**3 weeks · 5 core concepts · 3 build assignments · 1 comparative experiment · 5 checkpoints**

---

## Why This Phase Exists

In Phases 1 and 2 you built the machinery: DFT, FFT, windowing, STFT, power spectrogram. That machinery produces a correct but raw representation of a signal's frequency content. It is not yet useful for ML models, for two reasons.

**First,** the raw spectrogram has too many bins. At N=1024 and 22050 Hz sample rate, you get 513 frequency bins per frame. Many of these bins are redundant, noisy, or irrelevant to the task. A model trained on raw spectrogram bins will overfit to low-level frequency structure rather than learning the higher-level patterns that matter.

**Second,** the raw spectrogram is not perceptually calibrated. Human hearing — and by extension, most real-world audio signals — is logarithmic in both frequency and amplitude. A spectrogram with linearly-spaced bins treats the difference between 100 Hz and 200 Hz the same as the difference between 10000 Hz and 10100 Hz. Perceptually, the former is a full octave; the latter is nearly imperceptible.

This phase builds the transformations that close both gaps. Every feature is a deliberate, lossy compression. The engineering question is always: which information to keep, and which to throw away.

> **Phase 2 prerequisite:** You should have a working STFT that produces verified spectrograms. Phase 3 takes the power spectrogram as input to every feature pipeline.

---

## The Full Feature Pipeline

Every feature in this phase sits at a specific stage in the same pipeline. Understanding where each feature lives prevents the most common architecture mistake: applying transformations in the wrong order.

```
Raw Signal → STFT → Power Spectrogram → Mel Filterbank → Log Scale → DCT → MFCCs
                         ↓
                   Chroma Features (branch off power spectrogram)
                         ↓
                   Spectral Statistics (from magnitude spectrum)
```

Chroma features branch off the power spectrogram before Mel filtering. Spectral statistics are computed from the magnitude spectrum before log scaling. Wavelets replace the STFT entirely for non-stationary signals.

---

## Concept 1 of 5 — The Mel Scale & Mel Filterbank
*Perceptually-motivated frequency compression*

### Why the Mel Scale

The Mel scale is a mapping from physical frequency (Hz) to perceptual pitch (mel). It was derived empirically: researchers presented listeners with pairs of tones and asked them to adjust one until it sounded "half as high" as the other. The resulting scale is approximately linear below 1000 Hz and logarithmic above it.

```
Hz to Mel:  m = 2595 · log₁₀(1 + f/700)
Mel to Hz:  f = 700 · (10^(m/2595) − 1)
```

At 1000 Hz: m ≈ 1000 mel. At 8000 Hz: m ≈ 2840 mel — not 8x, only 2.8x. This compression is why most useful audio information for ML is concentrated in the lower Mel bins.

> **Note:** Different libraries use slightly different constants (HTK vs Slaney). Know which convention your codebase uses.

### The Mel Filterbank

A Mel filterbank is a set of M triangular bandpass filters, evenly spaced on the Mel scale, applied to the power spectrogram. Each filter's output is the weighted sum of power in its frequency range. The result is a `(num_frames, M)` matrix.

**Construction steps:**

1. Choose M (number of filters, typically 26–80), `f_min`, `f_max`, and N (FFT size).
2. Convert `f_min` and `f_max` to Mel. Generate M+2 equally-spaced points on the Mel scale between them.
3. Convert all M+2 points back to Hz. Then convert each Hz value to the nearest FFT bin index.
4. For each filter m, define a triangular shape: rises linearly from `bin[m]` to `bin[m+1]`, falls linearly from `bin[m+1]` to `bin[m+2]`. Zero everywhere else.
5. Stack filters into a matrix H of shape `(M, N/2+1)`. Apply: `mel_spec = P @ H.T`, shape `(num_frames, M)`.

### Filter Normalisation

Without normalisation, wider filters (at high frequencies) accumulate more energy than narrow filters, creating an artificial energy imbalance.

```
H[m] /= (f_high[m] − f_low[m])
```

Dividing by the filter bandwidth makes all filters respond equally to broadband noise. Without this, high-frequency features will dominate simply because their filters are wider, not because more energy is present. librosa applies this normalisation by default.

> **Common bug:** Building filterbank bins by converting Hz centre frequencies to bin indices using `round()` vs `floor()` vs `ceil()` produces slightly different filter shapes. librosa uses `floor()`. When verifying, use identical conversion logic or you will see off-by-one mismatches that are very hard to diagnose.

---

## Concept 2 of 5 — MFCCs
*Mel-frequency cepstral coefficients: compact, decorrelated, production-ready*

### The Cepstrum Idea

The cepstrum is the "spectrum of a log-spectrum." The word is a deliberate inversion of "spectrum." It was invented to separate two types of information that are multiplied together in a speech signal: the **source** (vocal cord vibration, with harmonic structure) and the **filter** (vocal tract shape, which modulates the harmonics).

In the log domain, multiplication becomes addition. The source and filter contributions can then be separated by looking at different **quefrency** (an inversion of "frequency") ranges. Low quefrency coefficients capture the slowly-varying spectral envelope (the filter). High quefrency captures the fine harmonic structure (the source). MFCCs keep only the low quefrency components.

### The MFCC Pipeline

```
Power Spectrogram → Mel Filterbank → Log(mel_spec) → DCT-II → MFCCs
```

**Step 1: Mel filterbank** — Compress the power spectrogram to M Mel bands. Output: `(num_frames, M)`. Discards fine frequency structure and focuses energy into perceptually meaningful bands.

**Step 2: Log scaling** — Take `log` of the Mel filterbank energies. Compresses the dynamic range. Matches how human hearing perceives loudness.

> **Numerical safety:** Always add a small floor before log: `log(mel_spec + 1e-10)`. Without this, silent frames produce `log(0) = -inf`, which propagates through the model as NaN. This is the most common silent bug in MFCC pipelines.

**Step 3: DCT-II** — The Discrete Cosine Transform of the log-Mel energies produces the MFCC coefficients.

```
c[n] = Σ x[m] · cos(πn(m+0.5)/M),   m = 0..M−1
```

- Produces M coefficients. Typically keep only the first 13–20 (`c[0]` through `c[12]`).
- `c[0]` is proportional to the total log energy of the frame. Often replaced with log frame energy or discarded.
- Higher coefficients capture finer spectral detail but are noisier. The cutoff at 13 is a heuristic from 1970s speech research that has proven robust.
- DCT decorrelates the Mel band energies: the resulting MFCC coefficients are approximately uncorrelated, which is why SVMs and GMMs work well on them.

### Delta and Delta-Delta Features

A static MFCC vector ignores how the spectrum is changing over time. Delta features (first-order difference) and delta-delta features (second-order difference) encode the trajectory.

```
Δc[t] = Σ n·c[t+n] / Σ n²,   n = −N..N
```

N is typically 2 (a 5-frame window). Standard feature vector: `[c₀..c₁₂, Δc₀..Δc₁₂, ΔΔc₀..ΔΔc₁₂]` = **39 features per frame**.

In deep learning pipelines, deltas are often replaced by feeding a stack of adjacent frames to the model, which learns its own temporal derivatives.

---

## Concept 3 of 5 — Chroma Features
*Pitch-class profiles for music and harmonic analysis*

### What Chroma Captures

Chroma features map the frequency spectrum to 12 pitch classes (C, C#, D, D#, E, F, F#, G, G#, A, A#, B) by summing energy across all octaves. The result is a 12-dimensional vector representing harmonic content, independent of octave and timbre.

Useful for: chord recognition, key detection, cover song identification, genre classification.

> **When to use chroma:** If your task involves music and you care about harmony or melody but not instrument identity, chroma is a strong baseline. For speech, machinery, or environmental sound — those signals lack the harmonic structure that makes chroma informative.

### Construction

1. For each FFT bin k, compute its frequency `f = k · (sample_rate / N)`.
2. Convert to MIDI pitch: `p = 12 · log₂(f / 440) + 69`.
3. Assign to pitch class: `pitch_class = round(p) mod 12`.
4. Accumulate power from each bin into its pitch class bucket.
5. Normalise: divide by total power or L2-norm to make features amplitude-invariant.

Output shape: `(num_frames, 12)`. Index 0 = C, Index 1 = C#, ..., Index 11 = B.

High value at indices 0 (C), 4 (E), and 7 (G) indicates a C major chord. The feature is octave-invariant by design: a C3 and a C5 both contribute to index 0.

---

## Concept 4 of 5 — Spectral Statistics
*Lightweight features for non-deep-learning pipelines*

### Why These Matter

Spectral statistics are single-number summaries computed per frame from the magnitude spectrum. They are fast, interpretable, and often surprisingly effective for SVMs, random forests, or gradient boosting. When you do not have the data or compute for a deep learning model, these are your baseline.

They also serve as sanity checks: if your spectrogram looks wrong, the centroid and rolloff will tell you immediately.

### The Core Statistics

**Spectral Centroid**
```
C = Σ(f[k] · |X[k]|) / Σ|X[k]|
```
The weighted mean frequency, or centre of mass of the spectrum. High centroid = bright/harsh sound. Low centroid = dark/bass-heavy. Useful for: timbre classification, instrument identification, speech vs music discrimination.

**Spectral Bandwidth**
```
BW = sqrt( Σ(|f[k]−C|² · |X[k]|) / Σ|X[k]| )
```
Weighted standard deviation of frequency around the centroid. Narrow = tonal/pure (sine wave, flute). Wide = noisy/broadband (snare drum, friction).

**Spectral Rolloff**
```
Find f_r such that: Σ(k ≤ f_r) |X[k]| = 0.85 · Σ|X[k]|
```
The frequency below which 85% of total spectral energy is concentrated. Distinguishes voiced speech (low rolloff) from unvoiced (high rolloff). Less sensitive to outlier bins than centroid.

**Spectral Flux**
```
F[t] = Σ(|X[t,k]| − |X[t−1,k]|)²
```
Sum of squared frame-to-frame differences in magnitude spectrum. High flux = rapidly changing (transients, onsets, consonants). Low flux = stable (sustained tone, silence). Core feature in onset detection.

**Spectral Flatness**
```
SF = geometric_mean(|X[k]|) / arithmetic_mean(|X[k]|)
```
Ratio of geometric mean to arithmetic mean. Range: 0 (pure tone) to 1 (white noise). Also called Wiener entropy. High flatness = noisy. Low flatness = tonal.

### When to Use Spectral Statistics vs MFCCs

| Feature | Output Shape | Info Discarded | Best Use Case |
|---|---|---|---|
| Spectral stats | 5–10 per frame | Most frequency structure | Lightweight baseline; interpretable; fast |
| MFCCs | 13–39 per frame | Phase, fine freq. structure, absolute pitch | General-purpose audio classification |
| Mel spectrogram | (frames, M) | Phase, absolute energy range | Deep learning input; CNNs |
| Chroma | (frames, 12) | Timbre, octave, absolute pitch | Music: chord, key, harmony tasks |

---

## Concept 5 of 5 — The Wavelet Transform
*Adaptive time-frequency resolution for non-stationary signals*

### The Problem with STFT

The STFT applies the same window size everywhere. For signals where important events occur at very different timescales — a short click and a long sustained tone — you are forced to choose one window size and live with the tradeoff everywhere.

The wavelet transform uses short windows at high frequencies (fast events) and long windows at low frequencies (slow events). This is the natural structure of machinery faults, speech, and biomedical data.

### How Wavelets Work

Instead of comparing the signal against sinusoids (as the Fourier Transform does), the wavelet transform compares the signal against scaled and shifted copies of a single prototype function called the **mother wavelet**.

```
W(s,τ) = Σ x[t] · ψ*((t−τ)/s)
```

Where `s` = scale (inverse frequency) and `τ` = translation (time shift).

- At **small s** (high frequency): the wavelet is compressed, window is short. Good time resolution.
- At **large s** (low frequency): the wavelet is stretched, window is long. Good frequency resolution.

The output `W(s,τ)` is a 2D scalogram: scale on one axis, time on the other, coefficient magnitude as the value.

### Discrete Wavelet Transform (DWT)

The DWT uses dyadic scaling (scales at powers of 2) and is computed efficiently using a **filter bank**: a cascade of highpass and lowpass filters, each followed by downsampling by 2.

```
Signal
├── Lowpass Filter → Approximation coefficients (slow trend)
│       └── recurse...
└── Highpass Filter → Detail coefficients D1 (rapid changes)
```

Each level halves the time resolution and doubles the frequency resolution. Common mother wavelets: Haar (simplest), Daubechies (smooth, good for audio), Morlet (complex, close to Fourier).

### When to Use Wavelets vs STFT

**Use STFT when:**
- Signal is approximately stationary within your frame size
- You need a spectrogram as input to a CNN or other deep learning model
- You are working with audio and Mel features — the STFT–Mel pipeline is the industry standard
- Speed matters: STFT with FFT is O(N log N); CWT is O(N²) unless approximated

**Use wavelets when:**
- Signal has features at very different timescales (machinery fault detection, ECG analysis)
- You need good time resolution at high frequencies and good frequency resolution at low frequencies simultaneously
- You are building anomaly detectors on sensor data where transients are the signal
- You are working in a domain with established wavelet literature (biomedical, geophysics, finance)

---

## Build Assignment 1 — Mel Filterbank from Scratch

> **Goal:** Implement the Mel filterbank matrix. Verify against librosa. Apply to your Phase 2 STFT output.

```python
import math

def hz_to_mel(f: float) -> float:
    return 2595 * math.log10(1 + f / 700)

def mel_to_hz(m: float) -> float:
    return 700 * (10 ** (m / 2595) - 1)

def mel_filterbank(n_filters: int,
                   n_fft: int,
                   sample_rate: int,
                   f_min: float = 0.0,
                   f_max: float = None) -> list[list[float]]:
    """
    Returns filter matrix H of shape (n_filters, n_fft // 2 + 1).
    H[m][k] is the weight for FFT bin k in filter m.
    """
    if f_max is None:
        f_max = sample_rate / 2

    n_bins = n_fft // 2 + 1

    # Step 1: M+2 equally-spaced points on the Mel scale
    mel_min = hz_to_mel(f_min)
    mel_max = hz_to_mel(f_max)
    mel_points = [mel_min + i * (mel_max - mel_min) / (n_filters + 1)
                  for i in range(n_filters + 2)]

    # Step 2: Convert back to Hz, then to FFT bin indices
    hz_points  = [mel_to_hz(m) for m in mel_points]
    bin_points = [int(math.floor((n_fft + 1) * f / sample_rate))
                  for f in hz_points]

    # Step 3: Build triangular filters
    H = [[0.0] * n_bins for _ in range(n_filters)]
    for m in range(n_filters):
        left   = bin_points[m]
        center = bin_points[m + 1]
        right  = bin_points[m + 2]
        for k in range(left, center + 1):
            if center != left:
                H[m][k] = (k - left) / (center - left)
        for k in range(center, right + 1):
            if right != center:
                H[m][k] = (right - k) / (right - center)
        # Area normalisation
        area = sum(H[m])
        if area > 0:
            H[m] = [v / area for v in H[m]]
    return H

def apply_filterbank(P, H):
    return [[sum(P[t][k] * H[m][k] for k in range(len(H[m])))
             for m in range(len(H))]
            for t in range(len(P))]
```

**Verification steps:**
1. Run with `n_filters=26, n_fft=1024, sample_rate=22050, f_min=0, f_max=8000`.
2. Plot H as a heatmap. Each row should be a triangle. Low-frequency filters narrow; high-frequency filters wider (before normalisation).
3. Apply to a power spectrogram. Output shape must be `(num_frames, 26)`.
4. Compare against `librosa.filters.mel` with identical parameters. Filter weights should match within 1e-6.

---

## Build Assignment 2 — MFCCs from Scratch

> **Goal:** Implement the full MFCC pipeline on top of your Mel filterbank. Compute deltas. Verify against librosa.

```python
import math

def dct_ii(x: list[float], n_coeffs: int) -> list[float]:
    """
    DCT-II of input x. Returns first n_coeffs coefficients.
    Uses the unitary normalisation to match librosa.
    """
    M = len(x)
    out = []
    for n in range(n_coeffs):
        coeff = sum(x[m] * math.cos(math.pi * n * (m + 0.5) / M)
                    for m in range(M))
        # Orthonormal scaling
        if n == 0:
            coeff *= math.sqrt(1 / (4 * M))
        else:
            coeff *= math.sqrt(1 / (2 * M))
        out.append(coeff)
    return out

def mfcc(power_spectrogram,
         filterbank,
         n_mfcc: int = 13) -> list[list[float]]:
    """
    Full MFCC pipeline.
    power_spectrogram: (num_frames, n_bins)
    filterbank:        (n_filters, n_bins)
    Returns:           (num_frames, n_mfcc)
    """
    mel     = apply_filterbank(power_spectrogram, filterbank)
    log_mel = [[math.log(max(v, 1e-10)) for v in frame] for frame in mel]
    return [dct_ii(frame, n_mfcc) for frame in log_mel]

def delta(features, width: int = 2) -> list[list[float]]:
    """Compute delta features using regression over 2*width+1 frames."""
    T = len(features)
    denom  = 2 * sum(n**2 for n in range(1, width + 1))
    padded = [features[0]] * width + features + [features[-1]] * width
    return [
        [sum(n * (padded[t + width + n][c] - padded[t + width - n][c])
             for n in range(1, width + 1)) / denom
         for c in range(len(features[0]))]
        for t in range(T)
    ]
```

**Steps:**
1. Compute MFCCs on a 2-second audio clip. Verify against `librosa.feature.mfcc` with identical parameters.
2. Compute delta and delta-delta. Concatenate: final feature = `[mfcc, delta, delta-delta]`, shape `(num_frames, 39)`.
3. Visualise: plot the 13 MFCC coefficients as a heatmap over time. Compare to the Mel spectrogram.

---

## Build Assignment 3 — Comparative ML Experiment

> **Goal:** Train and evaluate classifiers using your hand-built features vs librosa features. Understand any performance gap.

**Dataset:** Use UrbanSound8K or ESC-50. Both are well-labelled environmental sound datasets available for free.

**Experiment design:**

1. Extract features using your implementation: 39-dim MFCC+delta+delta-delta per frame. Aggregate per clip by taking the mean across frames.
2. Extract features using librosa with identical parameters. Aggregate the same way.
3. Train an SVM (RBF kernel) on each feature set. Use 5-fold cross-validation. Report mean accuracy and standard deviation.
4. Train a shallow MLP (2 hidden layers, 256 units each) on each feature set. Same evaluation protocol.
5. Compare: accuracy gap between your features and librosa's. If >1%, find the source. Common causes: normalisation mismatch, DCT scaling convention, floor value in log step, bin index rounding.

> **What a good result looks like:** Your features and librosa's should produce accuracy within 0.5% of each other on the same model. If the gap is larger, it is a bug in your implementation, not a fundamental limitation.

**Extension — Spectral Statistics Baseline:**
Implement the 5 spectral statistics (centroid, bandwidth, rolloff, flux, flatness). Aggregate per clip. Train the same SVM. Compare accuracy against MFCCs. This gives you a concrete, empirical answer to: how much does the complexity of MFCCs buy you over simple spectral summaries on this task?

---

## Phase 3 Checkpoints

### Checkpoint 1 — Mel Scale & Filterbank
- Why is the Mel scale approximately logarithmic above 1000 Hz?
- A Mel filterbank with 26 filters and N=1024 FFT bins produces output of what shape per frame?
- What does filter area normalisation fix, and what happens to your features if you skip it?
- Why are high-frequency Mel filters wider (in Hz) than low-frequency ones?

### Checkpoint 2 — MFCCs
- Explain the cepstrum in one sentence: what is it and what information does it separate?
- Why do you apply log before DCT rather than after?
- Why keep only the first 13 DCT coefficients rather than all M?
- What do delta features add that static MFCCs do not capture?

### Checkpoint 3 — Chroma Features
- A recording has a C major chord (C, E, G). Which chroma bins will show high values?
- Why are chroma features not useful for speech classification tasks?
- What property makes chroma features useful for cover song identification?

### Checkpoint 4 — Spectral Statistics
- A spectrogram frame has most of its energy at low frequencies with a few high-frequency spikes. What would the centroid and rolloff tell you? Which is more robust to the spikes?
- What does near-zero spectral flux indicate about a signal over several consecutive frames?
- When would you prefer spectral statistics over MFCCs as your primary feature?

### Checkpoint 5 — Wavelets
- What is the fundamental limitation of STFT that wavelets address?
- Why does the DWT use dyadic (power-of-2) scaling?
- You are building an anomaly detector for machinery audio where faults manifest as brief high-frequency clicks. Would you use STFT or wavelets? Why?

---

## Resources

| Resource | Type | Why It Matters |
|---|---|---|
| Speech & Language Processing — Jurafsky Ch.9 | Book (free online) | Definitive ML-oriented treatment of MFCCs, filterbanks, and audio features. |
| Spectral Audio Signal Processing — J.O. Smith | Book (free, ccrma.stanford.edu) | Deep reference for Mel scale, chroma, and advanced spectral representations. |
| librosa source code — GitHub | Code (free) | Read after building your own. Specifically: feature.py and filters.py. |
| UrbanSound8K dataset | Dataset (free) | 10 classes, 8732 labelled clips, predefined cross-validation folds. |
| ESC-50 dataset | Dataset (free) | 50 classes, 2000 clips. Harder than UrbanSound8K; good stretch target. |
| A Wavelet Tour of Signal Processing — Mallat | Book | The definitive wavelet reference. Ch. 1–4 cover the theory at moderate-math depth. |

---

## What Comes Next — Phase 4 Capstone

Phase 4 is a single end-to-end project: an audio anomaly detector built entirely on your own feature extraction stack. No librosa in the feature pipeline. The ML model (autoencoder or isolation forest) is trained only on normal samples; high reconstruction error or high anomaly score at inference signals a fault.

The project forces decisions that no tutorial surfaces: how to handle variable-length clips, what window size to use for the specific signal type, how to normalise across recordings with different gain levels, and what to do about the long tail of near-silence frames.

The stretch goal is re-implementing the feature extraction layer in Go or Zig — forcing you to make explicit every assumption that Python and numpy hide: memory layout for FFT buffers, floating-point accumulation order, and the representation of complex numbers without a built-in type.

> **Readiness signal:** You are ready for the capstone when your MFCCs match librosa within tolerance, your comparative experiment shows <1% accuracy gap, and you can explain what information each stage of the pipeline discards and why that is intentional.
