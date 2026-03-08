# Phase 1 — Mathematical Foundations
### Spectral Analysis Learning Path | Deep Dive

**2–3 weeks · 4 core concepts · 1 build assignment · 3 checkpoints**

---

## Why This Phase Exists

Every algorithm in spectral analysis — FFT, STFT, Mel filterbanks, MFCCs — is a direct application of the Discrete Fourier Transform. The DFT itself is built entirely from complex exponentials. If you skip this foundation and go straight to library calls, you will eventually hit a bug you cannot explain: a feature vector that looks wrong, a spectrogram that seems mirrored, an MFCC that is sensitive to things it should not be. This phase eliminates that class of confusion.

The goal is not mathematical mastery. The goal is to build the geometric intuition and working vocabulary that make every subsequent phase readable rather than opaque. You should finish this phase able to look at the DFT summation formula and explain in plain English what each term is doing.

> **Prerequisite check:** Comfortable with basic algebra, trigonometry (sin/cos), and Python or Go. No calculus required for Phase 1.

---

## Concept 1 of 4 — Complex Numbers

### What They Are

A complex number has two components: a real part and an imaginary part. Written as `a + bi`, where `i = √−1`. What matters for spectral analysis is not the algebra of imaginary numbers — it is the geometry.

Every complex number corresponds to a point in the 2D complex plane: the real part is the x-coordinate, the imaginary part is the y-coordinate. That point can also be described in polar form: a distance from the origin (magnitude) and an angle from the positive x-axis (phase).

### The Geometric View

| Form | Formula | Meaning |
|---|---|---|
| **Rectangular** | `a + bi` | Position as x/y coordinates. `a` = real part, `b` = imaginary part. Add by adding components separately. |
| **Polar** | `r · e^(iθ)` | Position as distance and direction. `r = √(a² + b²)` is the magnitude. `θ = atan2(b, a)` is the phase angle. |

**Why two representations?**
Addition is easy in rectangular form. Multiplication is easy in polar form. The DFT uses multiplication of complex exponentials constantly, so polar form is the natural language for understanding what it is doing. Rectangular form is what you actually compute with in code.

> **Common confusion:** The imaginary part is not "imaginary" in the sense of fake or unphysical. It is the y-component of a 2D vector. The naming is a historical accident.

---

## Concept 2 of 4 — Euler's Formula

### The Formula

```
e^(iθ) = cos(θ) + i·sin(θ)
```

Read this as: the complex exponential `e^(iθ)` is the point on the unit circle at angle θ. As θ increases from 0 to 2π, the point traces one full counterclockwise rotation around the unit circle. The real part `cos(θ)` is the x-coordinate. The imaginary part `sin(θ)` is the y-coordinate.

### Why It Matters for Spectral Analysis

The DFT compares your signal against a set of complex sinusoids. Each complex sinusoid is written as `e^(-2πikn/N)`. Unpacked:

| Term | Meaning |
|---|---|
| `k` | Frequency bin index |
| `n` | Sample index |
| `N` | Total number of samples |
| The whole expression | A point rotating clockwise on the unit circle. At each sample n, the angle is `-2πkn/N`. The rate of rotation is k cycles per N samples — i.e., frequency k. |

### The Rotation Intuition

When you compute one DFT output bin k, you are asking: if I rotate each input sample by the corresponding angle of a sinusoid at frequency k, and sum all those rotated vectors, does the result point strongly in any direction?

- If your signal **contains** frequency k → the rotated vectors all point in roughly the same direction → the sum is **large**.
- If your signal **does not contain** frequency k → the rotated vectors point in random directions and mostly cancel → the sum is **near zero**.

The magnitude of the sum is the strength of frequency k in your signal. The angle of the sum is the phase offset.

> **Key insight:** The DFT is essentially a correlation: it measures how similar your signal is to each basis sinusoid. High correlation = frequency present. Near-zero correlation = frequency absent.

---

## Concept 3 of 4 — The Discrete Fourier Transform

### The Formula

```
X[k] = Σ x[n] · e^(-2πikn/N),   n = 0 to N−1
```

For each output bin k: sum over all input samples n, multiplying each sample `x[n]` by the complex sinusoid at frequency k evaluated at time n. Output `X[k]` is a complex number. Its magnitude is the amplitude of frequency k. Its phase is the timing offset of frequency k.

### What Each Term Does

| Term | Role |
|---|---|
| `x[n]` | The nth sample of your input signal. A real number (e.g., audio amplitude at time n). |
| `e^(-2πikn/N)` | The complex sinusoid for bin k at sample n. The "ruler" you are comparing against. |
| `x[n] · e^(-2πikn/N)` | Projects sample n onto the complex sinusoid. How much does sample n contribute to frequency k? |
| `Σ` | Aggregates all N contributions. Large magnitude → frequency present. Near-zero → frequency absent. |

### Reading the Output Bins

The DFT produces N complex output bins `X[0]` through `X[N−1]`.

| Bin | Meaning |
|---|---|
| Bin k | Frequency `k · (sample_rate / N)` Hz. Example: N=1024, 44100 Hz. Bin 10 = `10 · (44100/1024) ≈ 430 Hz`. |
| Bin 0 | DC component — the mean value of the signal. Usually discarded in ML pipelines. |
| Bins N/2 to N−1 | Mirror of first half (negative frequencies). For real-valued input, only bins 0 to N/2 carry unique information. This is why librosa returns only half the bins by default. |

### Computational Complexity

The naive DFT is O(N²): for each of N output bins, you sum over N input samples. At N=44100, that is approximately 2 billion operations per second of audio. This is why the FFT exists — it computes the same result in O(N log N).

> **Build note:** Implementing O(N²) DFT first is intentional. The inefficiency is the point: you will feel the cost directly, which makes O(N log N) feel like a revelation rather than an abstraction.

---

## Concept 4a of 4 — The Sampling Theorem (Nyquist)

### The Rule

```
f_max = sample_rate / 2
```

To faithfully represent a frequency f, you must sample at least 2f times per second. Example: CD audio at 44100 Hz can represent frequencies up to 22050 Hz — just above the upper limit of human hearing.

### What Happens When You Violate It

If your signal contains a frequency above the Nyquist limit, it **aliases**: it folds back into the representable range and appears as a lower frequency that was not actually there.

- Downsampling audio without a low-pass filter first will alias high frequencies into your feature range.
- Sensor data sampled at 100 Hz cannot represent frequencies above 50 Hz, regardless of what the signal contains.
- Aliased features cause a model to react to frequencies it cannot actually measure, creating unpredictable behavior.

> **Production hazard:** Most audio ML bugs that cause models to behave differently at inference than at training can be traced to inconsistent sample rates and missing anti-aliasing filters. Know your sample rate at every stage of your pipeline.

---

## Concept 4b of 4 — The Convolution Theorem

### The Theorem

```
F(f * g) = F(f) · F(g)
```

The Fourier transform of a convolution equals the pointwise product of the individual Fourier transforms. Equivalently: convolution in time = multiplication in frequency, and multiplication in time = convolution in frequency.

### Why It Matters for ML

Convolution is how we apply filters to signals. A filter that detects a pattern in a raw signal requires sliding a kernel over every position — O(N·M). In the frequency domain, the same filter is just a pointwise multiplication — O(N log N).

More importantly:

- A **Mel filterbank** is a set of convolution filters. Computing it in the frequency domain (multiplying DFT output by filter shapes) is both faster and more interpretable.
- A **convolutional neural network** operating on a spectrogram is learning frequency-domain filters implicitly. The convolution theorem explains why this works so well.
- **Matched filtering** (pattern detection) is a direct application: compute the FFT of both the signal and the template, multiply, inverse FFT. The peak in the result is the match location.

> **Connection to Phase 3:** When you build Mel filterbanks in Phase 3, you are applying the convolution theorem manually: your triangular filters are multiplied against the power spectrum. Understanding this connection is what separates feature engineering from feature copying.

---

## Build Assignment

> **Goal:** Implement a naive O(N²) DFT from scratch. No external libraries for the core implementation. Verify against numpy.fft or Go's equivalent.

### Step-by-Step

1. Define a `Complex` type with real and imaginary fields. Implement `Add` and `Multiply` operations. Verify: `(1+2i) × (3+4i) = -5+10i`.
2. Implement Euler's formula as a function: `euler(theta)` returns a Complex with `real=cos(theta)`, `imag=sin(theta)`.
3. Implement DFT: for each bin k from 0 to N−1, iterate over all samples n, compute `x[n] · e^(-2πikn/N)`, accumulate the sum.
4. Compute magnitude (`sqrt(re²+im²)`) and phase (`atan2(im, re)`) for each output bin.
5. Verify: generate a pure 440 Hz sine wave sampled at 44100 Hz for N=1024 samples. Run your DFT. The bin with peak magnitude should be bin k where `k ≈ 440 · N / sample_rate ≈ 10`.
6. Verify against `numpy.fft.fft`: magnitudes should match within 1e−10.
7. Benchmark: time your DFT at N=256, 512, 1024. Observe how runtime scales.

### Reference Implementation Skeleton (Python)

```python
import math

def euler(theta: float) -> tuple[float, float]:
    """Returns (real, imag) for e^(i*theta)."""
    return math.cos(theta), math.sin(theta)

def complex_mul(a: tuple, b: tuple) -> tuple[float, float]:
    """Multiply two complex numbers (re, im)."""
    re = a[0]*b[0] - a[1]*b[1]
    im = a[0]*b[1] + a[1]*b[0]
    return re, im

def dft(x: list[float]) -> list[tuple[float, float]]:
    N = len(x)
    X = []
    for k in range(N):
        re_sum, im_sum = 0.0, 0.0
        for n in range(N):
            angle = -2 * math.pi * k * n / N
            re_w, im_w = euler(angle)
            re_sum += x[n] * re_w
            im_sum += x[n] * im_w
        X.append((re_sum, im_sum))
    return X

def magnitude(c: tuple[float, float]) -> float:
    return math.sqrt(c[0]**2 + c[1]**2)
```

> **Do not optimise yet:** Resist the urge to use numpy inside the DFT loop. The point is to feel the O(N²) cost directly. You will replace this with FFT in Phase 2.

---

## Phase 1 Checkpoints

Before moving to Phase 2, you should be able to answer each of these without looking anything up.

### Checkpoint 1 — Complex Numbers
- What are the two ways to represent a complex number, and when is each form more convenient?
- What does multiplying two complex numbers do geometrically?
- What is the magnitude and phase of the complex number `3 + 4i`?

### Checkpoint 2 — Euler's Formula
- What does `e^(iθ)` represent geometrically?
- Why does the DFT use `e^(-2πikn/N)` specifically? What does the negative sign do?
- What happens to the point `e^(iθ)` as θ increases from 0 to 2π?

### Checkpoint 3 — DFT & Bins
- Given N=2048 samples at 22050 Hz, what frequency does bin 50 represent?
- Why does the DFT of a real-valued signal produce a mirrored second half?
- What does it mean for the magnitude of a DFT bin to be near zero?

### Checkpoint 4 — Nyquist & Convolution
- You have sensor data sampled at 200 Hz. What is the highest frequency you can reliably detect?
- What happens to a 120 Hz signal if you downsample to 200 Hz without filtering first?
- Explain in one sentence why convolution in the time domain equals multiplication in the frequency domain.

---

## What Comes Next — Phase 2 Preview

Phase 2 takes everything you have built here and makes it fast and practical. The Cooley-Tukey FFT is a divide-and-conquer algorithm that exploits redundancy in the DFT computation: many of the complex exponentials evaluated in different bins are identical up to a sign flip, so they can be shared across recursive subproblems. The result is O(N log N) instead of O(N²).

Once you have the FFT, you will build the Short-Time Fourier Transform (STFT) on top of it: a sliding window FFT that produces a spectrogram. That spectrogram is the direct input to every ML feature you will build in Phase 3.

> **Readiness signal:** You are ready for Phase 2 when your DFT implementation passes all verification checks and you can explain what a frequency bin represents without hesitation.
