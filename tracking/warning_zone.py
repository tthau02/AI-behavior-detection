"""Geometry for restricted areas in normalized camera-frame coordinates."""

from __future__ import annotations

import numpy as np

ZonePoint = tuple[float, float]
WarningPolygon = tuple[ZonePoint, ...]
WarningZone = tuple[float, float, float, float] | WarningPolygon
MAX_WARNING_ZONE_POINTS = 12
MIN_POLYGON_AREA_TWICE = 1e-6


def _side(a: ZonePoint, b: ZonePoint, point: ZonePoint) -> float:
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


def _segments_intersect(a: ZonePoint, b: ZonePoint, c: ZonePoint, d: ZonePoint) -> bool:
    return (
        max(min(a[0], b[0]), min(c[0], d[0])) <= min(max(a[0], b[0]), max(c[0], d[0]))
        and max(min(a[1], b[1]), min(c[1], d[1])) <= min(max(a[1], b[1]), max(c[1], d[1]))
        and _side(a, b, c) * _side(a, b, d) <= 0
        and _side(c, d, a) * _side(c, d, b) <= 0
    )


def is_simple_warning_polygon(points: WarningPolygon) -> bool:
    if len(set(points)) != len(points):
        return False
    twice_area = 0.0
    for index, start in enumerate(points):
        end = points[(index + 1) % len(points)]
        twice_area += start[0] * end[1] - end[0] * start[1]
        for other in range(index + 2, len(points)):
            if index == 0 and other == len(points) - 1:
                continue
            if _segments_intersect(start, end, points[other], points[(other + 1) % len(points)]):
                return False
    return abs(twice_area) >= MIN_POLYGON_AREA_TWICE


def warning_zone_contour(zone: WarningZone) -> np.ndarray:
    contour = np.asarray(zone, dtype=np.float32)
    if contour.shape == (4,):
        left, top, right, bottom = contour
        return np.array([(left, top), (right, top), (right, bottom), (left, bottom)], dtype=np.float32)
    return contour
