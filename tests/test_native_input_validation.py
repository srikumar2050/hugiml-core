import numpy as np
import pytest

from hugiml._classifier_runtime import _core


@pytest.mark.parametrize(
    ("entry", "specific"),
    [
        ("prepare_and_mine_l1", {"B": 3, "X_cat_raw": None}),
        ("prepare_and_mine_l1_adaptive", {"X_cat_raw": None, "candidates": [3], "ratio": 0.9}),
        ("prepare_and_mine_l1_fixed_numeric", {"B": 3}),
        ("select_adaptive_bins", {"n_cls": 2, "candidates": [3], "ratio": 0.9}),
    ],
)
def test_native_l1_validates_adjacent_input_arrays(entry, specific):
    values = np.arange(12, dtype=float).reshape(6, 2)
    labels = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    mask = np.zeros(2, dtype=np.uint8)
    kwargs = {"X_num": values, "y": labels, "col_names": None, **specific}
    if entry != "prepare_and_mine_l1_fixed_numeric":
        kwargs["is_cat"] = mask
    if entry != "select_adaptive_bins":
        kwargs["is_int"] = mask
    invoke = getattr(_core, entry)
    for name in ("y", "is_cat", "is_int"):
        if name in kwargs:
            candidate = kwargs[name]
            for invalid in (candidate[:-1], candidate.reshape(1, -1)):
                with pytest.raises(ValueError, match=rf"{name} (length|must be 1-D)"):
                    invoke(**{**kwargs, name: invalid})
    with pytest.raises(ValueError, match="encoded class range"):
        invoke(**{**kwargs, "y": -labels})
    assert invoke(**kwargs) is not None


def test_native_l1_validates_precoded_mask_and_raw_categorical_columns():
    kwargs = dict(
        X_num=np.arange(12, dtype=float).reshape(6, 2),
        y=np.array([0, 1, 0, 1, 0, 1], dtype=np.int64),
        B=3,
        col_names=None,
        is_cat=np.array([True, False], dtype=np.uint8),
        is_int=np.zeros(2, dtype=np.uint8),
        X_cat_raw=[np.array(["a", "b", "a", "b", "a", "b"]), None],
    )
    with pytest.raises(ValueError, match="is_precoded length"):
        _core.prepare_and_mine_l1(**kwargs, is_precoded=np.zeros(1, dtype=np.uint8))
    with pytest.raises(ValueError, match="X_cat_raw length"):
        _core.prepare_and_mine_l1(**{**kwargs, "X_cat_raw": []})
    for invalid in (np.array(["a", "b"]), np.array([["a"] * 6])):
        with pytest.raises(ValueError, match="X_cat_raw column"):
            _core.prepare_and_mine_l1(**{**kwargs, "X_cat_raw": [invalid, None]})
    assert _core.prepare_and_mine_l1(**kwargs) is not None
