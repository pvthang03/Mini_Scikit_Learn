"""Dataset loaders and CSV context manager."""

import csv
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO
import numpy as np
from numpy.typing import NDArray
from mini_sklearn.exceptions import InvalidParameterError, ShapeMismatchError

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

@dataclass(frozen = True)
class Dataset:
    """Container holding inputs, targets, and column names.

    Attributes:
        X: Input matrix shape (n_samples, n_features).
        y: Target vector shape (n_samples,).
        feature_names: Input (feature) column names.
        target_name: Name of target column.
    """

    X: NDArray[np.float64]
    y: NDArray[Any]
    feature_names: tuple[str, ...]
    target_name: str

class CSVDatasetReader:
    """Context manager for CSV file.

    Attributes:
        path: Path to CSV file.
        encoding: Text encoding for opening CSV file.
    """
    def __init__(self, path: str | Path, encoding: str = "utf-8") -> None:
        """Store file path and encoding.

        Args:
            path: Path to CSV file.
            encoding: Text encoding for reading CSV file.
        """
        self.path = Path(path)
        self.encoding = encoding
        self._file: TextIO | None = None

    @property
    def is_open(self) -> bool:
        """Return True if the file handle is currently open."""
        return self._file is not None and not self._file.closed

    def __enter__(self) -> csv.DictReader[str]:
        """Open the CSV file, check its header, and return a DictReader.

        Returns:
            A DictReader yielding each row as a dictionary.

        Raises:
            InvalidParameterError: If the file does not exist or has no header.
        """
        if not self.path.is_file():
            raise InvalidParameterError("File not found.")

        file_obj = self.path.open("r", encoding = self.encoding, newline = "")

        reader = csv.DictReader(file_obj)
        if not reader.fieldnames:
            file_obj.close()
            raise InvalidParameterError("File does not have header.")

        self._file = file_obj
        return reader

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None
    ) -> None:
        """Close CSV file handle when leaving the with-block.
        Args:
            exc_type: Exception type if an error occurred, else None.
            exc: Exception instance if an error occurred, else None.
            tb: Traceback if an error occurred, else None.
        """
        if self._file is not None and not self._file.closed:
            self._file.close()

def load_csv(
    path: str | Path,
    target_column: str,
    *,
    numeric_target: bool = False,
) -> Dataset:
    """Read a tabular CSV file into a Dataset.

    Args:
        path: Path to CSV file.
        target_column: Column name used as y; other columns become X.
        numeric_target: If True, parse y as float64, else keep string labels.

    Returns:
        Dataset loaded from CSV file.

    Raises:
        InvalidParameterError: If file/column is missing or numbers are invalid.
        ShapeMismatchError: If there are no features, no rows, nor ragged rows.
    """
    with CSVDatasetReader(path) as reader:
        columns = list(reader.fieldnames or [])

        if target_column not in columns:
            raise InvalidParameterError("Target column not found.")

        feature_names = tuple(c for c in columns if c != target_column)
        if not feature_names:
            raise ShapeMismatchError("CSV must have at least one feature column")

        rows_x: list[list[float]] = []
        rows_y: list[Any] = []

        for line_no, row in enumerate(reader, start = 2):
            if None in row or any(val is None for val in row.values()):
                raise ShapeMismatchError(f"Malformed row at line {line_no}")
            
            try:
                rows_x.append([float(row[col]) for col in feature_names])
                raw_y = row[target_column].strip()
                rows_y.append(float(raw_y) if numeric_target else raw_y)
            except ValueError as err:
                raise InvalidParameterError(
                    f"Invalid numeric value at line {line_no}"
                ) from err

    if not rows_x:
        raise ShapeMismatchError("CSV file has no data rows")
    
    X = np.asarray(rows_x, dtype = np.float64)
    if not np.isfinite(X).all():
        raise InvalidParameterError("Features must not contain NaN or inf")
    
    y: NDArray[Any] = (
        np.asarray(rows_y, dtype = np.float64)
        if numeric_target
        else np.asarray(rows_y, dtype = str)
    )

    if numeric_target and not np.isfinite(y).all():
        raise InvalidParameterError("Targets must not contain NaN or inf")
    return Dataset(X = X, y = y, feature_names = feature_names, target_name = target_column)

def load_iris(path: str | Path | None = None) -> Dataset:
    """Load Iris dataset.

    Args:
        path: Optional path to iris.csv. Defaults to data/iris.csv.

    Returns:
        Iris Dataset.
    """
    csv_path = _DATA_DIR / "iris.csv" if path is None else Path(path)
    return load_csv(csv_path, "species", numeric_target = False)

def load_regression_sample(path: str | Path | None = None) -> Dataset:
    """Load regression sample dataset.

    Args:
        path: Optional path to regression_sample.csv. Defaults to
            data/regression_sample.csv.

    Returns:
        Regression Dataset.
    """
    csv_path = _DATA_DIR / "regression_sample.csv" if path is None else Path(path)
    return load_csv(csv_path, "target", numeric_target = True)
