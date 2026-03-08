# Phase 4 — Capstone: Audio Anomaly Detector
### Spectral Analysis Learning Path | Deep Dive

**3–4 weeks · 1 end-to-end project · 3 model variants · 1 stretch goal (Go/Zig)**

---

## Why This Capstone Exists

Phases 1 through 3 were structured learning: each concept was isolated, verified against a known-good reference, and tested with a controlled build assignment. That approach is the right way to build foundations. But it hides the decisions that real pipelines require.

In a tutorial, the window size is given to you. The normalisation strategy is pre-selected. The dataset is clean, uniformly sampled, and pre-segmented into equal-length clips. None of that is true in production. The capstone removes those scaffolds deliberately.

**Anomaly detection is the right capstone task for three specific reasons:**

- It is **unsupervised**. You cannot shortcut with labels or memorise a training distribution. Your features must capture what normal looks like well enough that a model can identify genuine deviations.
- It forces you to think about what information your features **preserve and discard**. A model that sees only MFCC means per clip will miss transient faults. A model that uses raw spectrograms will overfit to recording conditions. You must choose deliberately.
- It is **directly applicable**. Anomaly detection on audio or sensor data is a common production ML problem: machinery monitoring, server fan fault detection, HVAC diagnostics, speech quality scoring.

> **Hard constraint:** No librosa in the feature extraction pipeline. You may use it for audio file I/O only. Every transformation from raw samples to model input must be your own implementation from Phases 1–3.

---

## Project Specification

### Inputs

| | |
|---|---|
| **Training data (normal only)** | Audio recordings of normal operating conditions. Variable length. Recommended: MIMII dataset (machinery), DCASE challenge data. The model never sees labelled anomalies during training. |
| **Evaluation data (normal + anomalous)** | A held-out set containing both normal and anomalous recordings. Used only for evaluation, never for training or threshold tuning. |

### Outputs

A single real-valued anomaly score per recording. Higher score = more anomalous.

**Evaluation metric:** Area Under the ROC Curve (AUC-ROC). A perfect detector scores 1.0; random chance scores 0.5.

### Recommended Dataset

The **MIMII dataset** (Malfunctioning Industrial Machine Investigation and Inspection) contains recordings of four machine types (fan, pump, slider, valve) under normal and anomalous conditions, at multiple SNR levels. It was designed exactly for this task and has a well-defined evaluation protocol.

> **Alternative:** DCASE 2020 Task 2 uses the same MIMII data with a standardised evaluation protocol. Following the DCASE protocol makes your results directly comparable to published baselines.

---

## System Architecture

```
Raw Audio → Ingestion → Feature Extraction → Anomaly Model → Evaluation
              ↓               ↓                    ↓              ↓
           resample      your FFT stack        anomaly score    AUC-ROC
```

### Stage 1: Ingestion & Preprocessing

Load raw audio. Resample to a consistent sample rate (16000 Hz is standard for MIMII). Normalise amplitude. Decide how to handle variable-length clips.

> **The variable-length problem:** Real recordings are not the same length. You have three options: (1) pad/truncate to a fixed length, (2) extract fixed-length segments and aggregate, or (3) use clip-level statistics that are length-invariant. Each has tradeoffs that affect model sensitivity. Document your choice and why.

**Recommended approach:** Extract multiple fixed-length segments (e.g., 1 second at 50% overlap) from each clip. Score each segment independently. Aggregate to a clip-level score by taking the maximum (most anomalous segment dominates) or mean.

### Stage 2: Feature Extraction

Your full Phase 1–3 stack. The decisions here have the largest impact on final performance:

| Parameter | Typical Range | Effect on Anomaly Detection |
|---|---|---|
| Sample rate | 16000–22050 Hz | Lower rate reduces compute; ensure it covers the frequency range of faults |
| Window size | 512–2048 samples | Smaller windows catch transient faults; larger windows capture tonal anomalies. Start with 1024. |
| Hop length | Window/4 to Window/2 | Smaller hop = more frames = higher time resolution = more compute. 50% overlap is a safe default. |
| Mel filters | 40–128 | More filters = more spectral detail = higher-dimensional features. 64 is a good default. |
| MFCC coefficients | 13–40 | More coefficients capture finer spectral shape. 20–40 often outperforms the classic 13 for anomaly detection. |
| Feature aggregation | mean, std, max | Per-segment mean loses temporal structure. Mean+std doubles dimension but captures variability. Max is sensitive to transients. |

### Stage 3: Anomaly Model

Three model choices in order of recommended implementation. Build all three — the comparison is itself a learning objective.

### Stage 4: Evaluation

AUC-ROC computed on held-out evaluation data. Evaluation protocol must be fixed before you run any experiments. Changing it after seeing results is the most common source of inflated performance claims in anomaly detection research.

> **Target:** AUC-ROC ≥ 0.80 is a reasonable first milestone. Published MIMII baselines using MFCC + autoencoder reach 0.85–0.90 on the easier machine types.

---

## The Three Models

### Model A: Autoencoder (Primary)

Train a shallow autoencoder on normal feature vectors. The autoencoder learns to reconstruct normal patterns. Anomalous inputs produce high reconstruction error. That error is your anomaly score.

**Architecture:**
```
Input: d-dim features
Encoder: d → 64 → 32
Bottleneck: 16
Decoder: 16 → 32 → 64 → d
```

Train with MSE loss on normal data only. The bottleneck forces the model to learn a compressed representation of normal. Score = mean squared reconstruction error over all segments of a clip.

**Key advantage:** The score is interpretable. You can visualise which frequency bands have high reconstruction error to understand what the anomaly looks like.

**Key weakness:** Autoencoders sometimes generalise too well and reconstruct anomalies as well as normal data (the "memorisation" failure mode).

### Model B: Isolation Forest (Baseline)

An ensemble of random decision trees that isolates points by randomly selecting a feature and a split value. Anomalies — which are rare and different — require fewer splits to isolate than normal points. The anomaly score is the inverse of the average path length across trees.

No training data requirements beyond fitting to normal samples. No architecture decisions. Fast to train and score. Use scikit-learn's `IsolationForest`.

> **Note:** This is the one place where using a library is acceptable — the model is not the learning objective of this phase, the feature pipeline is.

### Model C: One-Class SVM (Comparison)

Fits a decision boundary around the normal training data in the feature space. Points outside the boundary are scored as anomalous. The RBF kernel allows non-linear boundaries.

One-class SVM tends to outperform Isolation Forest when the normal distribution is compact and well-separated from anomalies in feature space. It tends to underperform when the normal distribution is multimodal or when features are high-dimensional. Use scikit-learn's `OneClassSVM`.

---

## Week-by-Week Plan

| Week | Focus | Deliverable |
|---|---|---|
| **Week 1** | Pipeline skeleton + ingestion | Working audio loader, resampler, and segmenter. Feature extraction producing correct-shaped output verified by shape assertions. |
| **Week 2** | Feature decisions + Isolation Forest baseline | Parameter sweep over window size and n_mels. Isolation Forest trained and scored. AUC-ROC computed on evaluation set. Baseline performance documented. |
| **Week 3** | Autoencoder + comparison | Autoencoder trained, reconstruction error scored. Compare AUC-ROC across all three models. Visualise reconstruction error by frequency band. |
| **Week 4** | Stretch goal: Go/Zig port | Feature extraction layer reimplemented in Go or Zig. FFT, windowing, STFT, Mel filterbank, log scaling. Output numerically identical to Python implementation within 1e-6. |

---

## Build: Python Feature Pipeline

### Ingestion Module

```python
# audio_io.py
# Only module where librosa or soundfile is permitted.
import soundfile as sf
import math

def load_audio(path: str, target_sr: int = 16000) -> tuple[list[float], int]:
    """Load audio file. Returns (samples, sample_rate)."""
    data, sr = sf.read(path, dtype='float32', always_2d=False)
    # Convert stereo to mono by averaging channels
    if data.ndim == 2:
        data = [sum(data[i]) / data.shape[1] for i in range(len(data))]
    else:
        data = list(data)
    if sr != target_sr:
        data = resample(data, sr, target_sr)
    return data, target_sr

def resample(signal: list[float], src_sr: int, dst_sr: int) -> list[float]:
    """Linear interpolation resampler."""
    ratio = src_sr / dst_sr
    n_out = int(len(signal) / ratio)
    out = []
    for i in range(n_out):
        src_idx = i * ratio
        lo = int(src_idx)
        hi = min(lo + 1, len(signal) - 1)
        frac = src_idx - lo
        out.append(signal[lo] * (1 - frac) + signal[hi] * frac)
    return out

def amplitude_normalise(signal: list[float]) -> list[float]:
    """Normalise to peak amplitude 1.0. Guards against silent clips."""
    peak = max(abs(s) for s in signal)
    if peak < 1e-8:
        return signal
    return [s / peak for s in signal]

def segment(signal: list[float],
            segment_len: int,
            hop: int) -> list[list[float]]:
    """
    Split signal into overlapping fixed-length segments.
    Discards the final partial segment.
    """
    segments = []
    start = 0
    while start + segment_len <= len(signal):
        segments.append(signal[start:start + segment_len])
        start += hop
    return segments
```

### Feature Extraction Module

```python
# features.py
# All transformations implemented from scratch (Phases 1-3).
from your_fft  import fft_iterative, hann_window
from your_stft import stft, power_spectrogram
from your_mfcc import mel_filterbank, apply_filterbank, mfcc, delta
import math

class FeatureConfig:
    sample_rate:  int   = 16000
    window_size:  int   = 1024
    hop_length:   int   = 512
    n_mels:       int   = 64
    n_mfcc:       int   = 20
    f_min:        float = 0.0
    f_max:        float = 8000.0
    delta_width:  int   = 2

def extract_features(segment: list[float],
                     cfg: FeatureConfig) -> list[float]:
    """
    Full pipeline: raw segment → 1D feature vector.
    Returns mean + std of MFCC+delta+delta-delta across frames.
    """
    S = stft(segment, cfg.window_size, cfg.hop_length)
    P = power_spectrogram(S)

    H = mel_filterbank(cfg.n_mels, cfg.window_size,
                       cfg.sample_rate, cfg.f_min, cfg.f_max)

    coeffs    = mfcc(P, H, cfg.n_mfcc)
    d_coeffs  = delta(coeffs, cfg.delta_width)
    dd_coeffs = delta(d_coeffs, cfg.delta_width)

    frames = [coeffs[t] + d_coeffs[t] + dd_coeffs[t]
              for t in range(len(coeffs))]

    if not frames:
        return [0.0] * (cfg.n_mfcc * 3 * 2)

    n_feat = len(frames[0])
    means = [sum(f[i] for f in frames) / len(frames) for i in range(n_feat)]
    stds  = [math.sqrt(sum((f[i]-means[i])**2 for f in frames)/len(frames))
             for i in range(n_feat)]
    return means + stds  # length: n_mfcc * 3 * 2

def extract_clip_features(signal: list[float],
                          cfg: FeatureConfig) -> list[list[float]]:
    """Extract one feature vector per segment of a clip."""
    segs = segment(signal,
                   cfg.sample_rate,       # 1-second segments
                   cfg.sample_rate // 2)  # 50% overlap
    return [extract_features(s, cfg) for s in segs if len(s) == cfg.sample_rate]
```

### Anomaly Scoring Module

```python
# anomaly.py
import math
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

# ── Model A: Autoencoder ──────────────────────────────────────────────────
class Autoencoder:
    """
    Minimal autoencoder trained with vanilla SGD.
    For production, replace with a PyTorch/TF version.
    """
    def __init__(self, input_dim: int, bottleneck: int = 16,
                 lr: float = 1e-3, epochs: int = 100):
        self.lr     = lr
        self.epochs = epochs
        hidden      = 32
        scale = lambda n_in, n_out: math.sqrt(2 / (n_in + n_out))
        import random
        rng = random.Random(42)
        def rand_matrix(r, c, s):
            return [[rng.gauss(0, s) for _ in range(c)] for _ in range(r)]
        self.W1 = rand_matrix(hidden,     input_dim, scale(input_dim, hidden))
        self.W2 = rand_matrix(bottleneck, hidden,    scale(hidden, bottleneck))
        self.W3 = rand_matrix(hidden,     bottleneck,scale(bottleneck, hidden))
        self.W4 = rand_matrix(input_dim,  hidden,    scale(hidden, input_dim))
        self.b1 = [0.0]*hidden;     self.b2 = [0.0]*bottleneck
        self.b3 = [0.0]*hidden;     self.b4 = [0.0]*input_dim

    @staticmethod
    def relu(x):  return [max(0.0, v) for v in x]

    def _matmul_bias(self, W, b, x):
        return [sum(W[i][j]*x[j] for j in range(len(x)))+b[i]
                for i in range(len(W))]

    def forward(self, x):
        h1  = self.relu(self._matmul_bias(self.W1, self.b1, x))
        h2  = self.relu(self._matmul_bias(self.W2, self.b2, h1))
        h3  = self.relu(self._matmul_bias(self.W3, self.b3, h2))
        out = self._matmul_bias(self.W4, self.b4, h3)
        return out, (h1, h2, h3)

    def score(self, x: list[float]) -> float:
        """Reconstruction error = anomaly score."""
        recon, _ = self.forward(x)
        return sum((x[i]-recon[i])**2 for i in range(len(x))) / len(x)

    def fit(self, X: list[list[float]]):
        """Train on normal samples. Implement backprop manually or use autograd."""
        for epoch in range(self.epochs):
            total_loss = 0.0
            for x in X:
                recon, _ = self.forward(x)
                loss = sum((x[i]-recon[i])**2 for i in range(len(x)))/len(x)
                total_loss += loss
                # Backprop: implement gradient updates here
            if epoch % 10 == 0:
                print(f'Epoch {epoch}: loss={total_loss/len(X):.6f}')

# ── Model B: Isolation Forest ─────────────────────────────────────────────
def train_isolation_forest(X_normal: list[list[float]]) -> IsolationForest:
    model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
    model.fit(X_normal)
    return model

def score_if(model, X: list[list[float]]) -> list[float]:
    # decision_function returns negative anomaly score; negate for consistency
    return [-s for s in model.decision_function(X)]

# ── Clip-level aggregation ────────────────────────────────────────────────
def aggregate_scores(segment_scores: list[float],
                     method: str = 'mean') -> float:
    """Aggregate per-segment scores to a single clip score."""
    if not segment_scores:
        return 0.0
    if method == 'mean': return sum(segment_scores) / len(segment_scores)
    if method == 'max':  return max(segment_scores)
    if method == 'p90':  # 90th percentile
        s = sorted(segment_scores)
        return s[int(0.9 * len(s))]
    raise ValueError(f'Unknown aggregation method: {method}')
```

### Evaluation Module

```python
# evaluate.py
import math

def roc_auc(labels: list[int], scores: list[float]) -> float:
    """
    Compute AUC-ROC from binary labels (0=normal, 1=anomalous)
    and continuous anomaly scores. Higher score = more anomalous.
    Uses the trapezoidal rule over all unique thresholds.
    """
    pairs = sorted(zip(scores, labels), key=lambda x: -x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError('Need both positive and negative labels for AUC')

    tp, fp = 0, 0
    prev_tpr, prev_fpr = 0.0, 0.0
    auc = 0.0

    for score, label in pairs:
        if label == 1: tp += 1
        else:          fp += 1
        tpr = tp / n_pos
        fpr = fp / n_neg
        auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2
        prev_tpr, prev_fpr = tpr, fpr

    return auc

def print_results(model_name: str,
                  labels: list[int],
                  scores: list[float]) -> None:
    auc = roc_auc(labels, scores)
    print(f'{model_name}')
    print(f'  Normal clips:    {sum(1 for l in labels if l == 0)}')
    print(f'  Anomalous clips: {sum(1 for l in labels if l == 1)}')
    print(f'  AUC-ROC:         {auc:.4f}')
```

---

## Key Engineering Decisions

These are the decisions that tutorials skip and production pipelines get wrong. Document your choice for each, with reasoning, before writing any model code.

### Decision 1: Segment Length

| Choice | Pros | Cons |
|---|---|---|
| Short (0.5s) | More segments per clip; higher time resolution; catches brief transient faults | May be too short to capture periodic machinery patterns |
| Long (2–5s) | Captures full machinery cycles; more stable feature estimates | Fewer segments = smaller effective training set; long silence regions dilute features |

> **Recommended starting point:** 1 second at 50% overlap (hop = 0.5s). This is the DCASE 2020 Task 2 baseline convention.

### Decision 2: Feature Aggregation Strategy

| Strategy | What It Captures | When It Wins |
|---|---|---|
| Frame mean only | Average spectral shape | Sustained tonal anomalies (e.g., changed pitch) |
| Mean + std | Shape and variability | Good general-purpose default. Doubles feature dimension. |
| Max across segments | Most anomalous moment | Brief transient faults. Sensitive to single bad segments. |
| 90th percentile | Robust transient sensitivity | When max is too noisy but mean misses transients. |

### Decision 3: Normalisation Strategy

Feature normalisation is critical for anomaly detection. The model must learn the distribution of normal features. If features are not normalised consistently between training and inference, the model will score normal inference clips as anomalous simply due to scale differences.

- Compute mean and standard deviation from the **training set only** (normal clips).
- Standardise all features (train and eval) by subtracting training mean and dividing by training std.
- Save the training mean and std. Apply them at inference. **Never recompute on inference data.**

> **Training data leakage:** If you normalise using statistics computed over both training and evaluation data, your evaluation results will be optimistic and will not reflect real deployment performance.

---

## Stretch Goal: Go or Zig Feature Extraction

Re-implementing the feature extraction layer in Go or Zig forces you to confront every assumption that Python and numpy hide. The output of your Go/Zig pipeline must be numerically identical to your Python pipeline within **1e-6** on the same input.

### Go Implementation

```go
// complex.go
package fft

import "math"

type Complex struct {
    Re, Im float64
}

func (a Complex) Add(b Complex) Complex {
    return Complex{a.Re + b.Re, a.Im + b.Im}
}

func (a Complex) Mul(b Complex) Complex {
    return Complex{
        Re: a.Re*b.Re - a.Im*b.Im,
        Im: a.Re*b.Im + a.Im*b.Re,
    }
}

func (a Complex) Abs() float64 {
    return math.Sqrt(a.Re*a.Re + a.Im*a.Im)
}

func Euler(theta float64) Complex {
    return Complex{Re: math.Cos(theta), Im: math.Sin(theta)}
}
```

```go
// fft.go
package fft

import (
    "math"
    "math/bits"
)

// FFT performs an in-place Cooley-Tukey FFT on x.
// len(x) must be a power of 2.
func FFT(x []Complex) {
    n := len(x)
    // Bit-reversal permutation
    for i := 1; i < n; i++ {
        j := int(bits.Reverse(uint(i)) >> (bits.UintSize - bits.Len(uint(n-1))))
        if i < j {
            x[i], x[j] = x[j], x[i]
        }
    }
    // Butterfly stages
    for length := 2; length <= n; length <<= 1 {
        angle := -2 * math.Pi / float64(length)
        wBase := Euler(angle)
        for i := 0; i < n; i += length {
            w    := Complex{Re: 1, Im: 0}
            half := length / 2
            for k := 0; k < half; k++ {
                u := x[i+k]
                v := x[i+k+half].Mul(w)
                x[i+k]      = u.Add(v)
                x[i+k+half] = Complex{Re: u.Re - v.Re, Im: u.Im - v.Im}
                w = w.Mul(wBase)
            }
        }
    }
}
```

> **Performance note:** Pre-allocate the twiddle factor table once per FFT size to avoid repeated trigonometric function calls in the inner loop — this is the most impactful optimisation available without SIMD.

### Zig Implementation

```zig
// fft.zig
const std = @import("std");
const math = std.math;

pub const Complex = struct {
    re: f64,
    im: f64,

    pub fn add(self: Complex, other: Complex) Complex {
        return .{ .re = self.re + other.re, .im = self.im + other.im };
    }

    pub fn mul(self: Complex, other: Complex) Complex {
        return .{
            .re = self.re * other.re - self.im * other.im,
            .im = self.re * other.im + self.im * other.re,
        };
    }

    pub fn abs(self: Complex) f64 {
        return math.sqrt(self.re * self.re + self.im * self.im);
    }

    pub fn euler(theta: f64) Complex {
        return .{ .re = math.cos(theta), .im = math.sin(theta) };
    }
};

/// In-place Cooley-Tukey FFT. buf.len must be a power of 2.
/// Caller owns the buffer and is responsible for allocation.
pub fn fft(buf: []Complex) void {
    const n = buf.len;
    // Bit-reversal
    var j: usize = 0;
    var i: usize = 1;
    while (i < n) : (i += 1) {
        var bit = n >> 1;
        while (j & bit != 0) : (bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            const tmp = buf[i];
            buf[i] = buf[j];
            buf[j] = tmp;
        }
    }
    // Butterfly stages
    var length: usize = 2;
    while (length <= n) : (length <<= 1) {
        const angle = -2.0 * math.pi / @as(f64, @floatFromInt(length));
        const w_base = Complex.euler(angle);
        var start: usize = 0;
        while (start < n) : (start += length) {
            var w = Complex{ .re = 1.0, .im = 0.0 };
            const half = length / 2;
            var k: usize = 0;
            while (k < half) : (k += 1) {
                const u = buf[start + k];
                const v = buf[start + k + half].mul(w);
                buf[start + k]        = u.add(v);
                buf[start + k + half] = .{ .re = u.re - v.re, .im = u.im - v.im };
                w = w.mul(w_base);
            }
        }
    }
}
```

### Numerical Parity Test

```python
# parity_test.py
import subprocess, json, math

def load_go_features(audio_path: str) -> list[float]:
    """Call Go binary, parse JSON output."""
    result = subprocess.run(
        ['./anomaly_detector', '-features', audio_path],
        capture_output=True, text=True
    )
    return json.loads(result.stdout)

def parity_test(audio_path: str, tol: float = 1e-6):
    py_feats = extract_features(load_audio(audio_path)[0], FeatureConfig())
    go_feats = load_go_features(audio_path)

    assert len(py_feats) == len(go_feats), (
        f'Length mismatch: Python={len(py_feats)}, Go={len(go_feats)}'
    )
    max_diff = max(abs(py_feats[i] - go_feats[i]) for i in range(len(py_feats)))
    assert max_diff < tol, (
        f'Max difference {max_diff:.2e} exceeds tolerance {tol:.2e}'
    )
    print(f'Parity test passed. Max diff: {max_diff:.2e}')
```

---

## Debugging Guide

### AUC Near 0.5 (Random Performance)

| Symptom | Likely Cause | Fix |
|---|---|---|
| AUC ≈ 0.5 on all models | Feature normalisation applied incorrectly | Verify: normalise with training stats only. Check mean/std are not zero. |
| AUC ≈ 0.5 on all models | Feature vectors nearly identical for all clips | Print feature variance across training set. If near zero, check log floor and filterbank area normalisation. |
| AUC ≈ 0.5 on autoencoder only | Autoencoder not training (loss not decreasing) | Check learning rate (1e-3 to 1e-4 typical). Verify backprop. Try reducing bottleneck size. |
| AUC high on training, low on eval | Threshold tuned on evaluation set | Fix evaluation protocol. Threshold must be chosen on held-out normal data only. |

### Feature Mismatch vs librosa

| Symptom | Likely Cause | Fix |
|---|---|---|
| MFCC values differ by constant offset | DCT normalisation convention mismatch | librosa uses orthonormal DCT. Verify your dct_ii scaling matches Phase 3 reference. |
| Mel filterbank shape differs | Bin index rounding: floor vs round | Use `floor()` for bin conversion. librosa uses `floor()` internally. |
| Magnitude scale differs by factor of N | FFT normalisation convention | Divide FFT output by N or match the convention your Mel filterbank expects consistently. |
| Off-by-one in bin count | `n_bins = N//2` vs `N//2+1` | Always use `N//2+1` unique bins for real-valued FFT input. |

### Go/Zig Parity Failures

- Check the Hann window formula: the boundary condition (`w[0]` and `w[N-1]` = 0) must match exactly.
- Check floating-point accumulation order. Summing in a different order can produce differences in range 1e-9 to 1e-7 — this is acceptable and not a bug.
- Verify that both pipelines use the same segment boundaries. Off-by-one in the hop calculation produces completely different feature vectors.
- Check that both pipelines apply the same log floor (1e-10 or equivalent) in the same place.

---

## Evaluation Checklist

### Feature Pipeline
- [ ] MFCC output matches librosa within 1e-6 on a reference clip with identical parameters.
- [ ] Feature vectors have non-trivial variance across the training set.
- [ ] Feature normalisation uses training statistics only. Parameters are saved separately.
- [ ] Segmentation produces the expected number of frames for a known-length clip.

### Model Training
- [ ] Training loss decreases monotonically (or near-monotonically) for the autoencoder.
- [ ] Isolation Forest and One-Class SVM are fit on normalised training features.
- [ ] No evaluation data is used during training or threshold selection.

### Evaluation
- [ ] AUC-ROC is computed using your own `roc_auc()` implementation, verified against `sklearn.metrics.roc_auc_score` on a synthetic example.
- [ ] Results are reported separately for each machine type (fan, pump, slider, valve).
- [ ] Score aggregation method (mean/max/p90) is documented and justified.

### Stretch Goal (Go/Zig)
- [ ] Parity test passes on at least 10 reference clips with max diff < 1e-6.
- [ ] Go/Zig binary produces feature output in a documented format (JSON, binary float array, or CSV).
- [ ] Memory allocation is explicit: no unbounded growth during batch processing.

---

## What Completion Looks Like

You are done with the learning path when you can do all of the following from memory and first principles:

1. Explain what a DFT bin represents physically, including its frequency, magnitude, and phase meaning.
2. Derive the FFT butterfly equations from the DFT split-into-even-and-odd step.
3. Explain spectral leakage, why it occurs, and what windowing trades off to reduce it.
4. Describe the full MFCC pipeline from raw samples to coefficients, including what information is discarded at each stage and why.
5. Choose between STFT and wavelets for a given signal type and justify the choice.
6. Design an anomaly detection pipeline for a new audio domain: specify sample rate, window size, feature type, and model choice, with reasoning for each.
7. Debug a feature mismatch between two implementations by identifying which stage produces the divergence.

> **The test that matters:** Take a signal type you have not seen before — ECG data, vibration sensor, server fan audio — and build a working anomaly detector for it using your own feature stack. If you can do that without looking anything up, you have genuinely learned spectral analysis, not just completed the exercises.
