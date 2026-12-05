import math

from household_navigation.locations import Location
from household_navigation.poi_watch import PoiWatcher


def _locs():
    return {"table": Location("table", 2.0, 0.0, math.pi / 2), "home": Location("home", 0.0, 0.0, 0.0)}


def test_enter_leave_with_hysteresis():
    w = PoiWatcher(_locs(), 0.5, 0.8)
    ev = w.update(0.0, 0.0, 0.0)
    assert [(e.kind, e.name) for e in ev] == [("enter", "home")]
    assert w.update(0.7, 0.0, 0.0) == []  # 0.7 from home: between enter and exit radius
    ev = w.update(1.6, 0.0, 0.0)  # 0.4 from table, 1.6 from home
    assert {(e.kind, e.name) for e in ev} == {("enter", "table"), ("leave", "home")}
    assert w.update(1.35, 0.0, 0.0) == []  # 0.65 from table: still inside (exit 0.8)
    assert [(e.kind, e.name) for e in w.update(1.1, 0.0, 0.0)] == [("leave", "table")]


def test_nearest_bearing_and_heading():
    w = PoiWatcher(_locs())
    w.update(1.9, -1.0, 0.0)
    n = w.nearest
    assert n.name == "table"
    assert abs(n.bearing - math.atan2(1.0, 0.1)) < 1e-9  # table is to the left
    assert abs(n.heading_err - math.pi / 2) < 1e-9


def test_reload_drops_removed():
    w = PoiWatcher(_locs(), 0.5, 0.8)
    w.update(0.0, 0.0, 0.0)
    w.set_locations({"table": _locs()["table"]})
    assert w.inside == set()
