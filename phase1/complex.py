from dataclasses import dataclass
from typing import Self
import math


@dataclass
class Complex:
    re: float
    im: float

    @staticmethod
    def add(x: Self, y: Self) -> Self:
        re = x.re + y.re
        im = x.im + y.im

        return Complex(re, im)

    @staticmethod
    def multiply(x: Self, y: Self) -> Self:
        re = (x.re * y.re) - (x.im * y.im)
        im = (x.re * y.im) + (x.im * y.re)

        return Complex(re, im)

    @staticmethod
    def magnitude(x: Self) -> float:
        return math.sqrt(x.re*x.re + x.im*x.im)

    @staticmethod
    def phase(x: Self) -> float:
        return math.atan2(x.im, x.re)
