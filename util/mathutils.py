from typing import Tuple
import math

def distance(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    """Эвклидово расстояние между точками в 3D"""
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)

def norm(v: Tuple[float, float, float]) -> float:
    """Длина вектора"""
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def subtract(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Векторное вычитание"""
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

def add(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Векторное сложение"""
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2])

def scale(v: Tuple[float, float, float], s: float) -> Tuple[float, float, float]:
    """Умножение вектора на скаляр"""
    return (v[0]*s, v[1]*s, v[2]*s)
