"""Geometry for the in-browser explorer, drawn as SVG.

The explorer page runs this module in Pyodide. It is plain Python, so the test
suite runs its doctest too.
"""

from __future__ import annotations

from math import radians

import rocheometry
from rocheometry.svg import path_element

#: Half-width and half-height of the view, in units of the separation, about
#: the midpoint of the line of centres. The view is the same for every frame,
#: so the separation keeps its length on screen. It fits fill-out factors up to
#: 0.95 for mass ratios from 0.001 to 1000, at any inclination.
HALF_WIDTH, HALF_HEIGHT = 1.45, 0.93


def frame(
    q: float,
    *,
    fills: tuple[float, float] = (0.8, 0.8),
    fill_out_factor: float | None = None,
    inclination: float = 0.0,
    show_lobes: bool = True,
) -> dict:
    """Return one explorer frame: an SVG picture and its readouts.

    Args:
        q: Mass ratio `mass1 / mass2`.
        fills: Volume-radius fills of components 1 and 2, used when
            `fill_out_factor` is `None`.
        fill_out_factor: Common level of both components as a fill-out factor,
            in place of `fills`.
        inclination: Angle of the section plane in degrees from the orbital
            plane, measured about the line joining the stars.
        show_lobes: Draw the dashed critical Roche lobes.

    Returns:
        A dict with the `svg` markup and a list of `rows` of readouts, one per
        component.

    Examples:
        >>> result = frame(0.5, fills=(0.9, 1.0))
        >>> result["svg"].startswith("<svg")
        True
        >>> [row["regime"] for row in result["rows"]]
        ['detached', 'critical']
        >>> frame(0.5, fill_out_factor=0.5)["rows"][0]["regime"]
        'contact'
        >>> frame(0.5, fill_out_factor=0.5, inclination=60)["svg"].endswith("</svg>")
        True
    """
    binary = rocheometry.BinaryGeometry(q, frame="centre_of_mass")
    components = (binary.component(1), binary.component(2))
    if fill_out_factor is None:
        surfaces = [
            component.surface(volume_radius_fill=fill)
            for component, fill in zip(components, fills, strict=True)
        ]
    else:
        level = components[0].surface(fill_out_factor=fill_out_factor).potential
        surfaces = [component.surface(potential=level) for component in components]
    plane = rocheometry.CentrelinePlane(radians(inclination))

    lobes, shapes, rows = [], [], []
    for component, surface in zip(components, surfaces, strict=True):
        if show_lobes:
            lobes.append(component.lobe().section(plane))
        shapes.append(surface.section(plane))
        rows.append(
            {
                "component": component.component_id,
                "lobe_volume_radius": component.lobe_volume_radius(),
                "volume_radius": surface.volume_radius(),
                "fill": surface.volume_radius_fill(),
                "regime": surface.regime.value,
            }
        )
    markers = {
        "star-1-centre": plane.project(components[0].position),
        "star-2-centre": plane.project(components[1].position),
        "centre-of-mass": plane.project(binary.centre_of_mass),
        "l1": plane.project(binary.l1().position),
    }
    centre = (components[0].position[0] + components[1].position[0]) / 2
    return {"svg": _svg(lobes, shapes, markers, centre), "rows": rows}


def _svg(
    lobes: list[rocheometry.CompoundBezierPath],
    shapes: list[rocheometry.CompoundBezierPath],
    markers: dict[str, tuple[float, float]],
    centre: float,
) -> str:
    """Draw the lobes and component surfaces with y pointing up.

    The view is centred on `centre`, the midpoint of the line of centres.
    The named markers share a transparent group for editing after export.
    """
    box = (centre - HALF_WIDTH, -HALF_HEIGHT, 2 * HALF_WIDTH, 2 * HALF_HEIGHT)
    view_box = " ".join(f"{v:.6g}" for v in box)
    label = "Cross-section of the component surfaces"
    if lobes:
        label += " and Roche lobes"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view_box}" role="img" '
        f'aria-label="{label}">',
        '<g transform="scale(1,-1)">',
    ]
    parts += [_path("lobe", lobe) for lobe in lobes]
    parts += [_path("surface", shape) for shape in shapes]
    parts.append('<g id="reference-points" opacity="0">')
    for name, (x, y) in markers.items():
        parts.append(f'<circle id="{name}" cx="{x:.12g}" cy="{y:.12g}" r="0.01"/>')
    parts.append("</g></g></svg>")
    return "".join(parts)


def _path(class_name: str, path: rocheometry.CompoundBezierPath) -> str:
    """Return an SVG path element for one path, styled by its CSS class."""
    return path_element(path, precision=6, class_name=class_name)
