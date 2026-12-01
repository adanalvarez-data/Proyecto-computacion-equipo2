
"""Funciones del proyecto integrador: atlas de cónicas rotadas."""

import numpy as np
import sympy as sp

x, y, u, v = sp.symbols("x y u v", real=True)


def coeficientes(expresion):
    """
    Regresa los coeficientes A, B, C, D, E, F de una cónica.

    La ecuación general es:
    A*x**2 + B*x*y + C*y**2 + D*x + E*y + F = 0.
    """
    P = sp.Poly(expresion, x, y)

    monomios = [x**2, x*y, y**2, x, y, 1]

    return [P.coeff_monomial(m) for m in monomios]


def clasificar_conica(A, B, C):
    """
    Clasifica una cónica usando el discriminante B**2 - 4*A*C.

    Regresa 'elipse', 'parábola' o 'hipérbola'.
    """
    A, B, C = map(sp.sympify, (A, B, C))

    if A == 0 and B == 0 and C == 0:
        raise ValueError(
            "La ecuación no tiene términos de segundo grado."
        )

    discriminante = B**2 - 4*A*C

    if discriminante < 0:
        return "elipse"
    elif discriminante == 0:
        return "parábola"
    else:
        return "hipérbola"


def angulo_rotacion(A, B, C):
    """
    Regresa el ángulo theta en radianes que elimina el término xy.
    """
    A, B, C = map(sp.sympify, (A, B, C))

    if B == 0:
        return sp.S.Zero

    if A == C:
        return sp.pi / 4

    return sp.atan2(B, A - C) / 2


def matriz_rotacion(theta):
    """
    Construye la matriz de rotación de NumPy para theta en radianes.
    """
    t = float(theta)

    return np.array([
        [np.cos(t), -np.sin(t)],
        [np.sin(t),  np.cos(t)]
    ])
