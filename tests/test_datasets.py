from pathlib import Path

import numpy as np
import pytest

from mini_sklearn.datasets import CSVDatasetReader, Dataset, load_csv
from mini_sklearn.exceptions import InvalidParameterError, ShapeMismatchError


def test_load_iris_and_regression(
    iris_dataset: Dataset, regression_dataset: Dataset
) -> None:
    assert iris_dataset.X.shape == (150, 4)
    assert iris_dataset.y.shape == (150,)
    assert set(iris_dataset.y.tolist()) == {"setosa", "versicolor", "virginica"}

    assert regression_dataset.X.shape == (60, 3)
    assert regression_dataset.y.shape == (60,)
    assert regression_dataset.y.dtype == np.float64


def test_csv_context_manager_closes_file(tmp_path: Path) -> None:
    sample = tmp_path / "sample.csv"
    sample.write_text("x1,label\n1.0,a\n2.0,b\n", encoding="utf-8")

    cm = CSVDatasetReader(sample)
    assert not cm.is_open

    with cm as reader:
        assert cm.is_open
        assert len(list(reader)) == 2

    assert not cm.is_open

    with pytest.raises(RuntimeError, match="read error"):
        with cm:
            assert cm.is_open
            raise RuntimeError("read error")

    assert not cm.is_open


def test_load_csv_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(InvalidParameterError):
        load_csv(tmp_path / "missing.csv", target_column="y")

    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(InvalidParameterError):
        load_csv(empty, target_column="y")

    wrong_target = tmp_path / "wrong_target.csv"
    wrong_target.write_text("x1,x2\n1.0,2.0\n", encoding="utf-8")
    with pytest.raises(InvalidParameterError):
        load_csv(wrong_target, target_column="y")

    no_rows = tmp_path / "header_only.csv"
    no_rows.write_text("x1,y\n", encoding="utf-8")
    with pytest.raises(ShapeMismatchError):
        load_csv(no_rows, target_column="y")

    bad_num = tmp_path / "bad_num.csv"
    bad_num.write_text("x1,y\nabc,1\n", encoding="utf-8")
    with pytest.raises(InvalidParameterError):
        load_csv(bad_num, target_column="y")

    ragged = tmp_path / "ragged.csv"
    ragged.write_text("x1,x2,y\n1.0,2.0\n", encoding="utf-8")
    with pytest.raises(ShapeMismatchError):
        load_csv(ragged, target_column="y")
