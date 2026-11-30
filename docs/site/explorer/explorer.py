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
#: 0.95 for mass ratios from 0.05 to 20, at any inclination.
HALF_WIDTH, HALF_HEIGHT = 1.25, 0.72


def frame(
    q: float,
    *,
    fills: tuple[float, float] = (0.8, 0.8),
    fill_out_factor: float | None = None,
    inclination: float | None = None,
) -> dict:
    """Return one explorer frame: an SVG picture and its readouts.

    Args:
        q: Mass ratio `mass1 / mass2`.
        fills: Volume-radius fills of components 1 and 2, used when
            `fill_out_factor` is `None`.
        fill_out_factor: Common level of both components as a fill-out factor,
            in place of `fills`.
        inclination: Inclination in degrees for the view at quadrature, or
            `None` for the orbital plane.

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
    sky = inclination is not None
    plane = (
        rocheometry.CentrelinePlane(radians(inclination))
        if sky
        else rocheometry.ORBITAL_PLANE
    )

    lobes, shapes, rows = [], [], []
    for component, surface in zip(components, surfaces, strict=True):
        lobe = component.lobe()
        contact = surface.regime is rocheometry.LevelRegime.CONTACT
        if sky:
            lobes.append(lobe.silhouette(plane))
            outline = (
                surface.silhouette_envelope(plane)
                if contact
                else surface.silhouette(plane)
            )
            shapes.append((outline, outline))
        else:
            lobes.append(lobe.section(plane))
            # Fill the closed section, but leave the contact cut unstroked.
            area = surface.section(plane)
            shapes.append((area, surface.section_envelope(plane) if contact else area))
        rows.append(
            {
                "component": component.component_id,
                "lobe_volume_radius": component.lobe_volume_radius(),
                "volume_radius": surface.volume_radius(),
                "fill": surface.volume_radius_fill(),
                "regime": surface.regime.value,
            }
        )
    l1 = plane.project(binary.l1().position)
    centre = (components[0].position[0] + components[1].position[0]) / 2
    return {"svg": _svg(lobes, shapes, l1, centre), "rows": rows}


def _svg(
    lobes: list[rocheometry.CompoundBezierPath],
    shapes: list[tuple[rocheometry.CompoundBezierPath, rocheometry.CompoundBezierPath]],
    l1: tuple[float, float],
    centre: float,
) -> str:
    """Draw the lobes, the component surfaces and L1 with y pointing up.

    Each surface is a pair of paths: the area to fill and the outline to stroke.
    The view is centred on `centre`, the midpoint of the line of centres.
    """
    box = (centre - HALF_WIDTH, -HALF_HEIGHT, 2 * HALF_WIDTH, 2 * HALF_HEIGHT)
    view_box = " ".join(f"{v:.6g}" for v in box)
    x, y = l1
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view_box}" role="img" '
        'aria-label="Roche lobes and component surfaces">',
        '<g transform="scale(1,-1)">',
    ]
    parts += [_path("lobe", lobe) for lobe in lobes]
    for area, outline in shapes:
        parts += [_path("surface", area), _path("outline", outline)]
    parts += [
        f'<circle class="l1" cx="{x:.6g}" cy="{y:.6g}" r="{0.008 * box[2]:.4g}"/>',
        "</g></svg>",
    ]
    return "".join(parts)


def _path(class_name: str, path: rocheometry.CompoundBezierPath) -> str:
    """Return an SVG path element for one path, styled by its CSS class."""
    return path_element(path, precision=6, class_name=class_name)
