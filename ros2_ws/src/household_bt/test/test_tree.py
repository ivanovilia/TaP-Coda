from household_bt.context import MissionContext, Place
from household_bt.fake_backend import FakeBackend
from household_bt.intents import Task, from_voice_json, parse
from household_bt.skills.fsm import Grip
from household_bt.tree import MissionRunner


def runner(**places):
    b = FakeBackend()
    ctx = MissionContext(b, places={"home": Place(0, 0), **{k: Place(*v) for k, v in places.items()}})
    return MissionRunner(ctx), b, ctx


def spin(r, b, n=100):
    for _ in range(n):
        b.advance()
        r.tick()
        if r.ctx.task is None:
            break


def test_intent_parsing():
    known = {"kitchen", "kitchen_table", "home"}
    t = parse("bring me the red cup from the kitchen table", "FETCH_OBJECT", known)
    assert (t.obj, t.source) == ("red cup", "kitchen_table")
    assert parse("koda go to the kitchen", "FREE_COMMAND", known).target == "kitchen"
    t = from_voice_json('{"text": "fetch a bottle", "intent": "FETCH_OBJECT", "timestamp": 1}')
    assert t.obj == "bottle" and t.source == ""
    assert from_voice_json("not json") is None
    assert parse("dance", "SOMETHING_NEW").intent == "FREE_COMMAND"


def test_go_home():
    r, b, ctx = runner()
    r.submit(Task("GO_HOME"))
    spin(r, b)
    assert b.log == ["navigate:0.0,0.0"]
    assert ctx.history[-1][1] == "SUCCESS"


def test_fetch_full_sequence():
    r, b, ctx = runner(kitchen=(3, 1), operator=(1, -1))
    r.submit(parse("bring me the cup from the kitchen", "FETCH_OBJECT", set(ctx.places)))
    spin(r, b, 300)
    assert b.log == ["navigate:3.0,1.0", "pose:READY", "gripper:open", "policy:pick up the cup", "pose:CARRY",
                     "navigate:1.0,-1.0", "pose:HANDOVER", "gripper:open", "pose:HOME"]
    assert ctx.history[-1][1] == "SUCCESS"
    assert b.said[-1] == "Here you go."


def test_unknown_place_fails_politely():
    r, b, ctx = runner()
    r.submit(Task("NAVIGATE", target="garage"))
    spin(r, b)
    assert ctx.history[-1][1] == "FAILURE"
    assert "garage" in b.said[-1]
    assert b.log == []  # nothing started, nothing announced
    assert not any(s.startswith("Going") for s in b.said)


def test_stop_preempts_and_cancels():
    r, b, ctx = runner(kitchen=(3, 1))
    b.hold_policy = True
    r.submit(Task("FREE_COMMAND", text="tidy the table"))
    for _ in range(5):
        b.advance()
        r.tick()
    assert b.log == ["policy:tidy the table"]
    r.submit(Task("STOP"))
    b.advance()
    r.tick()
    assert b.cancelled and b.cancelled[0].kind == "policy"
    assert b.base_stops >= 1 and ctx.task is None
    assert ctx.history[-1][1] == "STOPPED"


def test_new_task_preempts_old():
    r, b, ctx = runner(kitchen=(3, 1))
    b.hold_policy = True
    r.submit(Task("FREE_COMMAND", text="tidy"))
    b.advance(); r.tick()
    r.submit(Task("GO_HOME"))
    spin(r, b)
    assert b.cancelled[0].kind == "policy"
    assert [h[1] for h in ctx.history] == ["PREEMPTED", "SUCCESS"]


def test_estop_holds_and_drops_task():
    r, b, ctx = runner()
    r.submit(Task("MOVE_FORWARD"))
    b.advance(); r.tick()
    ctx.estop = True
    b.advance(); r.tick()
    assert ctx.task is None and b.cancelled and b.cancelled[0].kind == "drive"
    ctx.estop = False
    b.advance(); r.tick()
    assert r.active_node() == "Idle"


def test_pick_failure_escalates_to_task_failure():
    r, b, ctx = runner()
    b.fail_next["policy"] = 5
    r.submit(Task("FETCH_OBJECT", obj="cup"))
    spin(r, b, 500)
    assert ctx.history[-1][1] == "FAILURE"
    assert "attempts failed" in ctx.history[-1][2]
    assert b.log.count("policy:pick up the cup") == 3


def test_guess_intent_for_typed_commands():
    from household_bt.intents import guess_intent
    command = "go to the kitchen"
    assert guess_intent(command) == "NAVIGATE"
    assert parse(command, guess_intent(command), {"kitchen"}).target == "kitchen"
    assert guess_intent("bring me a cup") == "FETCH_OBJECT"
    assert guess_intent("stop now") == "STOP"
    assert guess_intent("put the towel in the basket") == "FREE_COMMAND"


def test_poi_aliases_reach_the_tree(tmp_path):
    import math
    from household_navigation import locations
    f = tmp_path / "loc.yaml"
    locations.save(f, {"sorting_table": locations.Location("sorting_table", 2.0, -1.0, math.pi / 2, type="table",
                                                           aliases=["sort table", "the blue table"])})
    places = MissionContext.places_from_locations(locations.load(f))
    assert {"sorting_table", "sort_table", "blue_table"} <= set(places)
    t = parse("go to the blue table", "FREE_COMMAND", set(places))
    assert t.target == "blue_table"
    b = FakeBackend()
    r = MissionRunner(MissionContext(b, places=places))
    r.submit(t)
    spin(r, b)
    assert b.log == ["navigate:2.0,-1.0"]
