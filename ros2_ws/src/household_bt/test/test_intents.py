from household_bt.intents import guess_intent, parse


def test_go_back_to_a_place_navigates_instead_of_reversing():
    for text in ("go back to the kitchen", "head back to the kitchen", "return to the kitchen"):
        assert guess_intent(text) == "NAVIGATE"
        assert parse(text, guess_intent(text), {"kitchen"}).target == "kitchen"
    # koda_wakeword classifies "go back ..." as MOVE_BACKWARD; parse() must still route it to the place
    assert parse("go back to the kitchen", "MOVE_BACKWARD", {"kitchen"}).intent == "NAVIGATE"
    assert guess_intent("go back") == "MOVE_BACKWARD"


def test_take_to_a_place_is_a_delivery():
    t = parse("take the cup to the kitchen", guess_intent("take the cup to the kitchen"), {"kitchen"})
    assert (t.intent, t.obj, t.target) == ("FETCH_OBJECT", "cup", "kitchen")
    assert parse("take the cup to the kitchen", "CLOSE_GRIPPER", {"kitchen"}).intent == "FETCH_OBJECT"
    assert guess_intent("take the cup") == "CLOSE_GRIPPER"
