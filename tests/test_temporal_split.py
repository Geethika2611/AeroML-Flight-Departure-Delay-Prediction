"""Time-only splitting, the one-day gap and test-set protection."""
import numpy as np
import pandas as pd
import pytest

from src.models.splits import dev_test_masks, make_folds
from src.utils.config import load_config, project_path


def test_config_gap():
    s = load_config()["split"]
    dev_end, test_start = pd.Timestamp(s["dev_end"]), pd.Timestamp(s["test_start"])
    assert (test_start - dev_end).days - 1 >= 1, "at least one complete day between dev and test"
    assert pd.Timestamp(s["gap_days"][0]) == dev_end + pd.Timedelta(days=1)


def test_dev_test_masks_disjoint_and_ordered():
    s = load_config()["split"]
    dates = pd.Series(pd.date_range(s["model_start"], s["test_end"], freq="D"))
    dev, test = dev_test_masks(dates)
    assert not np.any(dev & test)
    assert dates[dev].max() < dates[test].min() - pd.Timedelta(days=1)
    assert not dates[dev | test].isin(pd.to_datetime(s["gap_days"])).any()
    assert dates[dev].max() == pd.Timestamp(s["dev_end"]) and dates[test].min() == pd.Timestamp(s["test_start"])


@pytest.mark.parametrize("kind", ["tuning", "eval"])
def test_folds_forward_chaining(kind):
    folds = make_folds(kind)
    for f in folds:
        assert f.train_end < f.val_start - pd.Timedelta(days=1), "one full gap day before validation"
        assert f.val_end <= pd.Timestamp(load_config()["split"]["dev_end"])
    starts = [f.val_start for f in folds]
    assert starts == sorted(starts)
    assert all(a.train_end < b.train_end for a, b in zip(folds, folds[1:])), "expanding window"


def test_feature_frame_split_counts():
    p = project_path("processed") / "features_T2h.parquet"
    if not p.exists():
        pytest.skip("features not built")
    X = pd.read_parquet(p, columns=["sched_date"])
    dev, test = dev_test_masks(X["sched_date"])
    assert dev.sum() + test.sum() == len(X), "gap day must not be present in the modelling frame"
    assert X.loc[test, "sched_date"].min() == pd.Timestamp(load_config()["split"]["test_start"])


def test_test_frame_is_guarded():
    from src.models import evaluation

    def sneaky():
        return evaluation.load_test_frame("T2h")

    with pytest.raises(PermissionError):
        sneaky()


def test_dev_loader_has_no_test_rows():
    p = project_path("processed") / "features_T2h.parquet"
    if not p.exists():
        pytest.skip("features not built")
    from src.models.evaluation import load_dev_frame

    X = load_dev_frame("T2h")
    assert X["sched_date"].max() <= pd.Timestamp(load_config()["split"]["dev_end"])
