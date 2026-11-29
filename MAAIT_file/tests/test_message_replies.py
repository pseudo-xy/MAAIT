"""USV replies in the message box: no opener, and only what was asked."""
import random

from reschu.scenario import demo_world
from reschu.web.messages import replies_to


def _reply(q):
    w = demo_world()
    u = w.usvs[1]
    return replies_to(q, u.id, w, random.Random(0))[0]["text"]


def test_no_opener_words():
    for q in ["status?", "fuel?", "hello"]:
        t = _reply(q)
        assert not t.startswith(("Copy", "Roger", "Acknowledged", "Understood", "Wilco"))


def test_general_question_gets_full_status():
    t = _reply("what is your status?")
    assert "Fuel" in t and "comms" in t


def test_specific_question_gets_only_that():
    assert _reply("what's your fuel level?").startswith("Fuel ")
    assert "comms" not in _reply("what's your fuel level?").lower()
    assert _reply("how are your comms") == "Comms strong."
    assert _reply("fuel status").startswith("Fuel ")
    assert _reply("where are you?").startswith("At grid ")
