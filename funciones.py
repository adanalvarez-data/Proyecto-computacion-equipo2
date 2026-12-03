"""Funciones para el análisis y visualización de cónicas rotadas."""

import numpy as np
import sympy as sp

x, y, u, v = sp.symbols("x y u v", real=True)


def coeficientes(expresion):
    """Devuelve los coeficientes [A, B, C, D, E, F] de Ax^2 + Bxy + Cy^2 + Dx + Ey + F."""
    P = sp.Poly(expresion, x, y)
    monomios = [x**2, x * y, y**2, x, y, 1]
    return [P.coeff_monomial(m) for m in monomios]


def clasificar_conica(A, B, C):
    """Clasifica la cónica según el discriminante B^2 - 4AC."""
    if A == 0 and B == 0 and C == 0:
        raise ValueError("No es una ecuación de segundo grado: A, B y C son cero.")
    discriminante = B**2 - 4 * A * C
    if discriminante < 0:
        return "elipse"
    elif discriminante == 0:
        return "parábola"
    else:
        return "hipérbola"


def angulo_rotacion(A, B, C):
    """Calcula el ángulo theta (en radianes) que elimina el término xy."""
    if B == 0:
        return 0
    if A == C:
        return sp.pi / 4
    return sp.atan(B / (A - C)) / 2


def rotar_ecuacion(ecuacion, theta):
    """Aplica la rotación de ejes (x, y) -> (u, v) por un ángulo theta y simplifica."""
    cambio = {
        x: u * sp.cos(theta) - v * sp.sin(theta),
        y: u * sp.sin(theta) + v * sp.cos(theta),
    }
    return sp.simplify(sp.expand(ecuacion.subs(cambio)))


def matriz_rotacion(theta):
    """Construye la matriz de rotación 2x2 en NumPy para un ángulo theta en radianes."""
    t = float(theta)
    return np.array([
        [np.cos(t), -np.sin(t)],
        [np.sin(t),  np.cos(t)]
    ])