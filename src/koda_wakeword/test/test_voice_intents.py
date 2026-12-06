from koda_wakeword.koda_tts import infer_emotion
from koda_wakeword.test_wakeword import (
    RobotMockState,
    parse_robot_intent_detailed,
    strip_wakeword_prefix,
)


def test_wakeword_strip():
    assert strip_wakeword_prefix("coda stop") == "stop"
    assert strip_wakeword_prefix("hey coda clean the table") == "clean the table"
    assert strip_wakeword_prefix("coda, give it here") == "give it here"
    assert strip_wakeword_prefix("koda go home") == "go home"


def test_stop_command():
    state = RobotMockState(status="moving to kitchen table")
    res = parse_robot_intent_detailed("stop", state)
    assert res.intent == "STOP"
    assert res.reply == "Stopping."
    assert infer_emotion(res.reply) == "stop"
    assert state.status == "idle"


def test_pause_and_resume():
    state = RobotMockState(status="clearing table")
    res_pause = parse_robot_intent_detailed("pause", state)
    assert res_pause.intent == "PAUSE"
    assert res_pause.reply == "Waiting."
    assert infer_emotion(res_pause.reply) == "stop"
    assert state.status == "waiting"
    assert state.interrupted_status == "clearing table"

    res_resume = parse_robot_intent_detailed("continue", state)
    assert res_resume.intent == "RESUME"
    assert res_resume.reply == "Continuing."
    assert infer_emotion(res_resume.reply) == "ok"
    assert state.status == "clearing table"


def test_clean_table():
    state = RobotMockState()
    for phrase in ["clean the table", "clear the kitchen table", "clean table", "tidy the table"]:
        res = parse_robot_intent_detailed(phrase, state)
        assert res.intent == "CLEAN_TABLE"
        assert res.reply == "Okay, clearing the table."
        assert infer_emotion(res.reply) == "ok"
        assert state.status == "clearing table"


def test_handover():
    state = RobotMockState(has_object=True)
    res1 = parse_robot_intent_detailed("give it", state)
    assert res1.intent == "HANDOVER"
    assert res1.reply == "Here you go."
    assert infer_emotion(res1.reply) == "ok"
    assert state.has_object is False

    res2 = parse_robot_intent_detailed("give it here", state)
    assert res2.intent == "HANDOVER"
    assert res2.reply == "Nothing here."
    assert infer_emotion(res2.reply) == "error"


def test_navigate():
    state = RobotMockState()
    for phrase, expected_place, expected_reply in [
        ("go to kitchen table", "kitchen_table", "Moving to kitchen table."),
        ("go to the sink", "sink", "Moving to sink."),
        ("go to trash bin", "trash_bin", "Moving to trash bin."),
        ("go to table", "table", "Moving to table."),
    ]:
        res = parse_robot_intent_detailed(phrase, state)
        assert res.intent == "NAVIGATE"
        assert res.params["place"] == expected_place
        assert res.reply == expected_reply
        assert infer_emotion(res.reply) == "move"

    res_home = parse_robot_intent_detailed("go home", state)
    assert res_home.intent == "NAVIGATE"
    assert res_home.reply == "Going home."
    assert infer_emotion(res_home.reply) == "move"

    res_unknown = parse_robot_intent_detailed("go to garage", state)
    assert res_unknown.intent == "NAVIGATE"
    assert res_unknown.reply == "Unknown place."
    assert infer_emotion(res_unknown.reply) == "error"


def test_status_query():
    state_idle = RobotMockState(status="idle")
    res_idle = parse_robot_intent_detailed("what are you doing", state_idle)
    assert res_idle.intent == "STATUS_QUERY"
    assert res_idle.reply == "Ready."
    assert infer_emotion(res_idle.reply) == "status"

    state_wait = RobotMockState(status="waiting")
    res_wait = parse_robot_intent_detailed("report status", state_wait)
    assert res_wait.intent == "STATUS_QUERY"
    assert res_wait.reply == "Currently waiting."
    assert infer_emotion(res_wait.reply) == "status"


def test_wave_hand_cue():
    state = RobotMockState()
    res = parse_robot_intent_detailed("wave hand", state)
    assert res.intent == "WAVE_HAND"
    assert res.reply == "Hello!"
    assert infer_emotion(res.reply) == "laugh"
    assert infer_emotion("All done!") == "ok"
