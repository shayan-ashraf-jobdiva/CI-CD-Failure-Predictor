import numpy as np
import pytest

from iew.data.split import assign_splits


def _positions(split, name):
    return np.flatnonzero(split == name)


def test_order_and_purge_gaps():
    n, l0, h = 1000, 400, 10
    split = assign_splits(n, l0, h, 0.6, 0.2)

    ref, tr, va, te = (_positions(split, s) for s in ("reference", "train", "val", "test"))
    assert ref.max() + h < tr.min() + h  # reference precedes train
    assert ref.max() < l0 - h + 1
    # No label of a row can look into the next split.
    assert tr.max() + h < va.min()
    assert va.max() + h < te.min()
    assert te.max() + h < n  # final rows are censored


def test_every_row_has_exactly_one_assignment_and_splits_are_contiguous():
    split = assign_splits(800, 300, 10, 0.5, 0.25)
    for name in ("reference", "train", "val", "test"):
        pos = _positions(split, name)
        assert len(pos) > 0
        assert (np.diff(pos) == 1).all()


def test_no_reference_when_labelled_starts_at_zero():
    split = assign_splits(500, 0, 5, 0.6, 0.2)
    assert len(_positions(split, "reference")) == 0
    assert len(_positions(split, "train")) > 0


@pytest.mark.parametrize("train,val", [(0.0, 0.2), (0.6, 0.0), (0.8, 0.3)])
def test_invalid_fractions(train, val):
    with pytest.raises(ValueError):
        assign_splits(100, 10, 5, train, val)
