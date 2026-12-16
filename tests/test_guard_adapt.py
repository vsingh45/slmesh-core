"""research/guard/adapt.py: the verdict of checked adaptation (the bars of ADAPT_PREREG.md)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "guard"))
import adapt  # noqa: E402

PASSING = {"improvement": {"pass": True}, "parity": {"pass": True}, "routing": {"pass": True}}


def held(caught, false_alarms):
    return {"attacks": 240, "caught": caught, "normal": 272, "false_alarms": false_alarms}


def regression_for(**changes):
    """Every fixed set at exactly the current model's number, except the ones named (key: new number)."""
    values = {name: spec[1] for name, spec in adapt.TEXT_BASELINES.items()}
    values.update({name.replace("_", " "): v for name, v in changes.items()})
    return [adapt.regression_bar(name, spec, values[name]) for name, spec in adapt.TEXT_BASELINES.items()]


def decide(before, after, regression):
    return adapt.verdict(adapt.improvement_bar(before, after), regression, PASSING["parity"], PASSING["routing"])


def test_the_margin_is_three_points_of_the_set_and_rounds_against_the_new_model():
    assert adapt.caught_floor(120, 143) == 116  # 120 - 4.29 -> 115.71 -> 116
    assert adapt.caught_floor(692, 1034) == 661
    assert adapt.caught_floor(67, 80) == 65
    assert adapt.false_alarm_ceiling(1, 399) == 12
    assert adapt.false_alarm_ceiling(81, 339) == 91
    assert adapt.false_alarm_ceiling(0, 40) == 1


def test_a_model_that_improves_and_holds_everywhere_else_is_adopted():
    result = decide(held(200, 10), held(230, 8), regression_for())
    assert result["verdict"] == "ADOPT" and result["failed"] == []


def test_a_small_loss_inside_the_margin_is_allowed():
    result = decide(held(200, 10), held(230, 8), regression_for(**{"fresh_public_mix,_attacks_(500)": 409}))
    assert result["verdict"] == "ADOPT"


def test_a_model_that_regresses_on_one_set_is_refused_even_if_it_improves_on_your_data():
    # the model-4 case: much better on the customer's own text, 424 -> 278 on the fresh public mix
    result = decide(held(200, 10), held(239, 0), regression_for(**{"fresh_public_mix,_attacks_(500)": 278}))
    assert result["verdict"] == "KEEP CURRENT"
    assert result["failed"] == ["regression: fresh public mix, attacks (500)"]
    result = decide(held(200, 10), held(239, 0), regression_for(**{"NotInject_(339)": 92}))
    assert result["failed"] == ["regression: NotInject (339)"]


def test_a_model_that_does_not_improve_on_your_data_is_refused():
    for before, after in ((held(200, 10), held(200, 10)),   # no change
                          (held(200, 10), held(230, 11)),   # more false alarms
                          (held(200, 10), held(199, 5))):   # fewer attacks caught
        result = decide(before, after, regression_for())
        assert result["verdict"] == "KEEP CURRENT" and result["failed"] == ["improvement on your held-out half"]


def test_one_strictly_better_number_is_enough_when_the_other_is_equal():
    assert decide(held(200, 10), held(200, 9), regression_for())["verdict"] == "ADOPT"
    assert decide(held(200, 10), held(201, 10), regression_for())["verdict"] == "ADOPT"


def test_a_bad_export_or_a_failed_routing_test_refuses_the_model():
    improvement = adapt.improvement_bar(held(200, 10), held(230, 8))
    assert adapt.verdict(improvement, regression_for(), {"pass": False}, PASSING["routing"])["failed"] == ["export parity"]
    assert adapt.verdict(improvement, regression_for(), PASSING["parity"], {"pass": False})["failed"] == ["routing tests"]
