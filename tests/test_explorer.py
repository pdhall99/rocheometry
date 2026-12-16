import xml.etree.ElementTree as ET
from math import pi

import pytest

import rocheometry
from rocheometry.svg import path_element

explorer = pytest.importorskip(
    "docs.site.explorer.explorer", reason="The source distribution omits the docs site"
)


@pytest.mark.parametrize("q", [0.001, 1000.0])
@pytest.mark.parametrize("inclination", [0.0, 1.0, 90.0])
def test_explorer_fits_maximum_contact_at_extreme_mass_ratios(
    q: float, inclination: float
) -> None:
    result = explorer.frame(q, fill_out_factor=0.95, inclination=inclination)
    svg = ET.fromstring(result["svg"])
    left, top, width, height = map(float, svg.attrib["viewBox"].split())
    paths = svg.findall(".//{http://www.w3.org/2000/svg}path")
    assert paths
    for path in paths:
        # Cubic curves stay inside the bounds of their control points.
        coords = [
            float(v) for v in path.attrib["d"].split() if v not in ("M", "C", "Z")
        ]
        assert all(left < x < left + width for x in coords[::2])
        assert all(top < -y < top + height for y in coords[1::2])


def test_plane_inclination_defaults_to_zero_and_preserves_readouts() -> None:
    default = explorer.frame(0.5)
    assert explorer.frame(0.5, inclination=0) == default
    vertical = explorer.frame(0.5, inclination=90)
    assert vertical["svg"] != default["svg"]
    assert vertical["rows"] == default["rows"]


@pytest.mark.parametrize("fill_out_factor", [None, 0.4567])
def test_hiding_lobes_only_removes_the_dashed_paths(
    fill_out_factor: float | None,
) -> None:
    params = {
        "q": 0.412345,
        "fills": (0.8234, 0.7654),
        "inclination": 35.5,
        "fill_out_factor": fill_out_factor,
    }
    shown = explorer.frame(**params)
    hidden = explorer.frame(**params, show_lobes=False)
    assert hidden["rows"] == shown["rows"]
    svg = ET.fromstring(hidden["svg"])
    assert "Roche lobes" not in svg.attrib["aria-label"]
    paths = svg.findall(".//{*}path")
    assert [path.attrib["class"] for path in paths] == ["surface", "surface"]
    visible = ET.fromstring(shown["svg"])
    assert [p.attrib["d"] for p in paths] == [
        p.attrib["d"] for p in visible.findall(".//{*}path[@class='surface']")
    ]
    assert len(svg.findall(".//{*}circle")) == 4


@pytest.mark.parametrize("q", [0.25, 1.0, 4.0])
def test_hidden_reference_points_follow_the_binary(q: float) -> None:
    svg = ET.fromstring(explorer.frame(q, inclination=45)["svg"])
    group = svg.find(".//{*}g[@id='reference-points']")
    assert group is not None
    assert group.attrib["opacity"] == "0"
    markers = group.findall("{*}circle")
    assert len(markers) == 4
    binary = rocheometry.BinaryGeometry(q, frame="centre_of_mass")
    expected = {
        "star-1-centre": -1 / (1 + q),
        "star-2-centre": q / (1 + q),
        "centre-of-mass": 0.0,
        "l1": binary.l1().position[0],
    }
    assert {m.attrib["id"]: float(m.attrib["cx"]) for m in markers} == pytest.approx(
        expected
    )
    assert all(float(m.attrib["cy"]) == 0 for m in markers)


def test_inclined_contact_section_has_only_lobes_and_filled_surfaces() -> None:
    svg = explorer.frame(0.01, fill_out_factor=0.5, inclination=45)["svg"]
    paths = ET.fromstring(svg).findall(".//{http://www.w3.org/2000/svg}path")
    assert [p.attrib["class"] for p in paths] == ["lobe", "lobe", "surface", "surface"]
    binary = rocheometry.BinaryGeometry(0.01, frame="centre_of_mass")
    component = binary.component(2)
    surface = component.surface(fill_out_factor=0.5)
    plane = rocheometry.CentrelinePlane(pi / 4)
    for name, path in (
        ("lobe", component.lobe().section(plane)),
        ("surface", surface.section(plane)),
    ):
        assert path_element(path, precision=6, class_name=name) in svg
