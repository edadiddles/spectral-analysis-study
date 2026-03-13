from complex import Complex
from dft import dft
import matplotlib.pyplot as plt
from numpy import fft
import math

P = 100000

def main():
    N = 1024
    freq = 440
    sample_freq = 44100

    x = [0]*N
    for k in range(N):
        x[k] = math.sin(2*math.pi*freq*k/sample_freq)

    y = dft(x)
    yr = fft.fft(x)
    h = [0]*N
    p = [0]*N
    m = [0]*N
    for k in range(N):
        if math.trunc(yr[k].real*P) != math.trunc(y[k].re*P) or math.trunc(yr[k].imag*P) != math.trunc(y[k].im*P):
            print(f"({k}, {y[k]}, {yr[k]})")
        h[k] = k
        p[k] = Complex.phase(y[k])
        m[k] = Complex.magnitude(y[k])

main()
