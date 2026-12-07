"""Operator corrects a label from the Contacts table (no USV needed)."""
from reschu.identification import operator_relabel
from reschu.scenario import world_from_config
from reschu.types import Perception
from test_land import _cfg


def _world():
    w = world_from_config(_cfg())
    return w


def test_relabel_only_identified_boats():
    w = _world()
    b = w.boats[0]
    assert not operator_relabel(w, b.id, Perception.ENEMY)        # still unknown
    b.identify(as_class=Perception.FRIENDLY)
    assert not operator_relabel(w, b.id, Perception.FRIENDLY)     # same label
    assert not operator_relabel(w, b.id, Perception.UNKNOWN)      # not a choice
    n = b.id_attempts
    assert operator_relabel(w, b.id, Perception.CIVILIAN)
    assert b.perceived_class is Perception.CIVILIAN
    assert b.id_attempts == n + 1
    assert b.identified_by == "Operator" and b.identified_by_mode == "operator"


def test_relabel_releases_usvs_working_the_boat():
    w = _world()
    b = w.boats[0]; u = w.usvs[0]
    b.identify(as_class=Perception.ENEMY)
    u.assigned_target_id = b.id
    u.circling_since_min = 0.0
    b.manual_handler = u.id
    assert operator_relabel(w, b.id, Perception.CIVILIAN)
    assert u.assigned_target_id is None and u.circling_since_min is None
    assert b.manual_handler is None
