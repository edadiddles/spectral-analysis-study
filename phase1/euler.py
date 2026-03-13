from complex import Complex
import math


def euler(theta: float) -> Complex:
    re = math.cos(theta)
    im = math.sin(theta)

    return Complex(re, im)
