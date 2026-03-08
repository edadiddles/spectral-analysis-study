# Spectral Analysis Learning Path
### For ML / Frequency-Domain Features | Moderate Math | Build-First

---

## Overview

This document outlines a structured four-phase learning path for spectral analysis, with a focus on ML and frequency-domain feature engineering. Each phase builds directly on the last: you cannot understand the FFT without the DFT; you cannot responsibly extract Mel features without understanding what STFT bins represent. The path is designed for engineers who want to build from scratch, understand the reasoning behind each design decision, and arrive at a project that proves end-to-end competence.

| | |
|---|---|
| **Total Duration** | 10–13 weeks at roughly 8–10 hours/week |
| **Primary Language** | Python recommended for Phases 1–3 (fast feedback), Go or Zig for Phase 4 stretch goal |
| **Key Mental Model** | FFT does not tell you what frequencies are *present* — it tells you what combination of pure sinusoids would *reconstruct* the signal. Keep this in mind when interpreting every feature you build. |

---

## Phase 1 — Mathematical Foundations
**2–3 weeks | Foundation**

### Why This Comes First

Everything in spectral analysis reduces to the Fourier Transform. Without understanding *why* it works, you will cargo-cult library APIs and be unable to debug subtle issues like spectral leakage, aliasing, or bin misinterpretation. Phase 1 gives you the mathematical vocabulary every subsequent phase depends on.

### Core Concepts

**Complex Numbers & Euler's Formula**
The equation `e^(iθ) = cos(θ) + i·sin(θ)` is the engine of everything in spectral analysis. The goal is to understand it geometrically — as rotation on the unit circle in the complex plane — not just algebraically. When you multiply two complex numbers, you are composing rotations. This geometric intuition is what makes the DFT summation readable rather than opaque.

**The Discrete Fourier Transform (DFT)**
Before touching FFT, understand the DFT summation formula directly. Each output bin k is a dot product of the input signal against a complex sinusoid of frequency k/N. The magnitude of that dot product tells you how strongly that frequency is present; the phase tells you its timing offset. Knowing this, every FFT output bin has an explicit physical meaning.

**Sampling Theorem (Nyquist)**
Your sample rate sets a hard ceiling on detectable frequency: the maximum is half the sample rate (the Nyquist frequency). Frequencies above this alias — they fold back into the representable range and are indistinguishable from lower frequencies. This is a source of real bugs in ML pipelines, especially when downsampling audio or sensor data before feature extraction.

**Convolution Theorem**
Multiplication in the frequency domain is equivalent to convolution in the time domain, and vice versa. This is why frequency features are powerful for pattern detection: a filter that is complex to describe as a sliding window over raw samples is trivially expressed as a mask over FFT bins. This theorem also explains why convolutional neural networks work so well on spectrograms.

### Resources

| Resource | Type | Why It Matters |
|---|---|---|
| 3Blue1Brown — Fourier Transform | Video (free) | Best geometric intuition available. Watch before reading any equations. |
| The Scientist & Engineer's Guide to DSP — Smith | Book (free online) | Hits the moderate-math sweet spot. Ch. 8–12 cover Phase 1 directly. |
| Paul's Online Math Notes — Complex Numbers | Reference (free) | Concise algebraic and geometric coverage if you need a refresher. |

### Build Assignment

Implement a naive **O(N²) DFT from scratch**. No libraries. Input: array of real samples. Output: array of complex frequency bins.

1. Define a Complex struct/class with real and imaginary parts. Implement addition and multiplication.
2. Implement the DFT summation: for each output bin k, sum over all input samples n, multiplying each sample by `e^(-2πikn/N)`.
3. Compute magnitude (`sqrt(re² + im²)`) and phase (`atan2(im, re)`) for each bin.
4. Verify your output against `numpy.fft.fft` on the same input. Magnitudes should match within floating-point tolerance.
5. Test on known signals: a pure 440 Hz sine wave sampled at 44100 Hz should produce a spike at bin `440·N/44100`.

> **Why build this:** The O(N²) DFT is slow and impractical. Building it anyway makes the Cooley-Tukey FFT in Phase 2 feel like an obvious optimization rather than a black box.

---

## Phase 2 — FFT & Spectral Representations
**2–3 weeks | Core Algorithms**

### Why This Comes Second

FFT is just a fast DFT. Once you have built the slow version, the Cooley-Tukey divide-and-conquer strategy becomes an obvious optimization. This phase also introduces the representations that ML pipelines actually consume: power spectral density and spectrograms.

### Core Concepts

**Cooley-Tukey FFT (Radix-2, Decimation-in-Time)**
The key insight: a DFT of N points can be split into two DFTs of N/2 points — one over even-indexed samples, one over odd-indexed samples — and combined with a small correction called a twiddle factor. Apply this recursively until you reach base cases of size 1. The result is O(N log N) instead of O(N²). Implement it recursively first, then iteratively in-place using the butterfly pattern, which is how production FFT libraries work.

**Power Spectral Density (PSD)**
Square the magnitude of each FFT bin to get power. This is what most ML pipelines consume, because power is always positive and easier to work with statistically than complex amplitudes. PSD also suppresses phase information, which is often irrelevant for classification tasks.

**Windowing Functions**
Applying FFT to a finite chunk of signal implicitly multiplies it by a rectangular window, which introduces spectral leakage — energy from one frequency bleeds into neighboring bins. Windowing functions like Hann, Hamming, and Blackman taper the signal to zero at the edges, reducing leakage at the cost of frequency resolution. Understanding this tradeoff is mandatory for building real feature pipelines.

**Short-Time Fourier Transform (STFT)**
The STFT applies a windowed FFT repeatedly over short, overlapping segments of the signal. The result is a 2D matrix: time on one axis, frequency on the other, with magnitude (or power) as the value. This is a spectrogram. The STFT is the bridge between raw time-domain signal and most ML feature extraction methods in Phase 3.

### Resources

| Resource | Type | Why It Matters |
|---|---|---|
| Understanding Digital Signal Processing — Lyons | Book | Best practical DSP book for engineers. Ch. 3–6 map directly to Phase 2. |
| The Cooley-Tukey FFT Algorithm — original paper | Paper (free) | Short and readable. Worth reading once to see the original derivation. |
| Reducible — FFT visualised (YouTube) | Video (free) | Best animated walkthrough of the butterfly diagram. |

### Build Assignments

1. Implement recursive Cooley-Tukey FFT. Verify it matches your Phase 1 DFT output.
2. Refactor to an iterative, in-place butterfly implementation. Benchmark: at N=4096, your iterative FFT should be significantly faster than your DFT.
3. Implement a Hann window function. Apply it to a signal chunk before passing to your FFT and observe the difference in bin leakage.
4. Implement STFT: parameterize window size, hop length, and window function. Output a 2D array of complex values.
5. Compute power spectrogram (magnitude squared). Visualize with matplotlib.
6. Test: generate a signal that sweeps from 200 Hz to 2000 Hz over 2 seconds. Your spectrogram should show a clear diagonal line.

---

## Phase 3 — ML-Specific Frequency Features
**3 weeks | ML Features**

### Why This Comes Third

Now that you understand what spectrograms *are* at a mathematical level, you can build the higher-level features that ML models actually consume. Every feature in this phase is a transformation applied to your Phase 2 STFT output. Building them from scratch means you will know exactly what information is preserved, discarded, and compressed at each step.

### Core Concepts

**Mel Scale & Mel Filterbanks**
Human hearing perceives pitch logarithmically. The Mel scale maps linear frequency to this perceptual scale. A Mel filterbank applies a set of triangular bandpass filters, spaced on the Mel scale, to the power spectrogram. Each filter's output is the sum of power within its frequency range. The result is a compressed representation that emphasizes perceptually important frequency regions.

**MFCCs (Mel-Frequency Cepstral Coefficients)**
Apply the Discrete Cosine Transform (DCT) to the log of the Mel filterbank energies. The result is a compact set of coefficients that capture the overall shape of the spectral envelope while decorrelating the features. MFCCs are widely used in speech and audio classification and are a foundational feature in many production ML pipelines.

**Chroma Features**
Map frequency bins to the 12 pitch classes (C, C#, D, ... B), summing energy across all octaves. Chroma features are invariant to octave and timbre, making them useful for music analysis tasks like chord recognition and key detection.

**Spectral Statistics**
Simple aggregations over FFT magnitude: spectral centroid (weighted mean frequency), spectral bandwidth (spread around the centroid), spectral rolloff (the frequency below which 85% of energy lies), and spectral flux (frame-to-frame change in spectrum). Effective features for non-deep-learning classifiers.

**Wavelet Transform**
FFT gives global frequency content with no time resolution. STFT provides a fixed time-frequency tradeoff. Wavelets provide adaptive time-frequency resolution: high time resolution at high frequencies and high frequency resolution at low frequencies. Better suited for non-stationary signals like transients and anomalies.

### Resources

| Resource | Type | Why It Matters |
|---|---|---|
| Speech & Language Processing — Jurafsky Ch.9 | Book (free online) | MFCCs and audio features in an ML context. Directly practical. |
| Spectral Audio Signal Processing — J.O. Smith | Book (free, ccrma.stanford.edu) | Deep reference for Mel, chroma, and advanced spectral features. |
| librosa documentation | Docs (free) | Read source code for each feature after building your own version. |

### Build Assignments

1. Implement Mel filterbank from scratch — define triangular filters on the Mel scale, apply to your STFT output.
2. Implement MFCCs from scratch — log → DCT. Verify against `librosa.feature.mfcc`.
3. **Curated problem:** Take a dataset (e.g., UrbanSound8K or ESC-50), extract your hand-built features, and train a simple classifier (SVM or shallow MLP). Compare your features vs librosa's.

---

## Phase 4 — Capstone Project
**3–4 weeks | Capstone**

### Why a Capstone

A project forces decisions that tutorials never surface: how to handle variable-length signals, what window size actually works for your data, how to normalize features across recordings with different loudness profiles, and what to do when your spectrogram is mostly silence.

### Project: Audio Anomaly Detector

| | |
|---|---|
| **Input** | Raw audio stream or file (e.g., machinery audio, urban sound recordings) |
| **Output** | Anomaly score per time window, with flagged segments |
| **Constraint** | Feature extraction layer must be your own implementation — no librosa |

**Pipeline:** raw audio → framing → windowed FFT → Mel filterbank → log scaling → MFCCs → anomaly model → scores

**Recommended models:**
- Autoencoder trained on normal samples only. High reconstruction error signals anomalies.
- Isolation Forest on MFCC features. Fast, interpretable, no GPU required.
- One-class SVM as a baseline for comparison.

**Stretch Goal — Implement in Go or Zig:**
Forces you to think about memory layout for FFT buffers, SIMD alignment, and numerical precision. Connects spectral analysis to the lower-level systems knowledge you are building in parallel.

---

## Parallel Reading (Across All Phases)

| Book | Why |
|---|---|
| *Understanding Digital Signal Processing* — Lyons | Best practical engineering DSP book. Read alongside each phase. |
| *Speech and Language Processing* — Jurafsky | Ch. 9 covers MFCCs and audio features in ML context. |
| *Spectral Audio Signal Processing* — J.O. Smith | Deep reference for advanced topics. Free at ccrma.stanford.edu. |
| *Fourier Analysis* — Stein & Shakarchi | For when you want rigor. Not required, but excellent for Phase 1 depth. |

---

## Key Mental Models to Carry Forward

**FFT Is a Change of Basis**
The Fourier Transform decomposes your signal into a sum of pure sinusoids — a change of basis from time to frequency. No information is lost; it is just reorganized. When you take features from this representation, you are choosing which basis coefficients to keep.

**Every Feature Is a Lossy Compression**
MFCCs discard phase. Mel filterbanks discard fine frequency structure. Spectral centroid discards almost everything except the center of mass. Each feature is a deliberate bet on what information matters for your task. Understanding what each feature *throws away* is as important as understanding what it keeps.

**Windowing Is Always a Tradeoff**
A longer window gives better frequency resolution but worse time resolution. There is no setting that is universally correct. The right choice depends on the temporal structure of your signal.

**Non-Stationarity Is the Real Challenge**
Real signals — speech, machinery, biological sensors — are non-stationary: their frequency content changes over time. STFT is a partial fix. Wavelets are a more principled fix. Recognizing when your signal violates stationarity assumptions is a critical skill for building reliable ML pipelines.
