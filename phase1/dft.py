from complex import Complex
from euler import euler
import math


def dft(x: list[float]) -> list[Complex]:
    N = len(x)
    X = [Complex(0, 0)]*N
    for k in range(N):
        for n in range(N):
            e = euler(-k*n*2*math.pi/N)
            X_k = Complex(x[n]*e.re, x[n]*e.im)
            X[k] = Complex.add(X[k], X_k)

    return X
