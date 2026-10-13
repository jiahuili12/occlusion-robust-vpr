import importlib.util
from pathlib import Path


spec = importlib.util.spec_from_file_location("stage3_driver_test", Path(__file__).resolve().parents[1] / "run_experiment.py")
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def row(weight, clean, score, eligible=True):
    return {"lambda": weight, "clean_recall_percent": clean,
            "macro_corrupted_recall_percent": score, "eligible": eligible}


def test_clean_floor_excludes_high_scoring_ineligible_candidate():
    selected, satisfied = driver.choose_candidate([row(.1, 90, 70), row(1., 80, 90, False)])
    assert selected["lambda"] == .1 and satisfied


def test_equal_scores_use_smaller_lambda():
    selected, satisfied = driver.choose_candidate([row(1., 91, 75), row(.5, 90, 75), row(.1, 90, 75)])
    assert selected["lambda"] == .1 and satisfied


def test_prespecified_fallback_reports_failed_constraint():
    selected, satisfied = driver.choose_candidate([row(.1, 88, 85, False), row(1., 89, 75, False)])
    assert selected["lambda"] == 1. and not satisfied
