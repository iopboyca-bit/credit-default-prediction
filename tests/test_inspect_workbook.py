from __future__ import annotations

import contextlib
import hashlib
import io
import sys
import unittest
from pathlib import Path

import xlrd
from xlrd.book import Book

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import inspect_workbook
except ModuleNotFoundError as exc:
    if exc.name != "inspect_workbook":
        raise
    inspect_workbook = None


class FakeSheet:
    nrows = 4

    def row_values(self, row_index):
        if row_index == 1:
            return ["ID", "default payment next month", "LIMIT_BAL"]
        if row_index == 2:
            return [1001, 0, 50000]
        if row_index == 3:
            return [1002, 1, ""]
        raise AssertionError(f"Unexpected synthetic worksheet row: {row_index}")

    def col_values(self, column_index, start_rowx=0):
        if start_rowx != 2:
            raise AssertionError("Expected the two workbook header rows to be skipped")
        if column_index == 0:
            return [1001, 1002]
        if column_index == 1:
            return [0, 1]
        raise AssertionError(f"Unexpected synthetic worksheet column: {column_index}")


class FakeBook:
    def __init__(self):
        self.sheet = FakeSheet()
        self.entered = False
        self.exited = False
        self.released = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.exited = True
        self.release_resources()
        return False

    def release_resources(self):
        self.released = True

    def sheet_names(self):
        return ["Data"]

    def sheet_by_index(self, index):
        if index != 0:
            raise AssertionError(f"Unexpected synthetic worksheet index: {index}")
        return self.sheet


class InspectWorkbookTests(unittest.TestCase):
    def test_installed_xlrd_book_supports_context_manager(self):
        self.assertEqual(xlrd.__version__, "2.0.2")
        self.assertTrue(callable(getattr(Book, "__enter__", None)))
        self.assertTrue(callable(getattr(Book, "__exit__", None)))

    @unittest.skipIf(
        inspect_workbook is None,
        "inspect_workbook.py is intentionally outside the minimal Git allowlist; "
        "this integration test runs only in the full local workspace.",
    )
    def test_inspect_book_uses_only_synthetic_workbook_values(self):
        book = FakeBook()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            inspect_workbook.inspect_book(book)
        result = output.getvalue()
        self.assertIn("Customer rows: 2 | Distinct IDs: 2", result)
        self.assertIn("Outcome counts: Counter({0: 1, 1: 1})", result)
        self.assertIn("Empty data cells: 1", result)

    @unittest.skipIf(
        inspect_workbook is None,
        "inspect_workbook.py is intentionally outside the minimal Git allowlist; "
        "this integration test runs only in the full local workspace.",
    )
    def test_main_uses_context_manager_without_reading_real_workbook(self):
        from unittest.mock import patch

        book = FakeBook()
        output = io.StringIO()
        with (
            patch("pathlib.Path.read_bytes", return_value=b"synthetic-workbook"),
            patch.object(inspect_workbook.xlrd, "open_workbook", return_value=book) as opener,
            contextlib.redirect_stdout(output),
        ):
            inspect_workbook.main()

        opener.assert_called_once_with(inspect_workbook.WORKBOOK_PATH, on_demand=True)
        self.assertTrue(book.entered)
        self.assertTrue(book.exited)
        self.assertTrue(book.released)
        self.assertIn(hashlib.sha256(b"synthetic-workbook").hexdigest(), output.getvalue())


if __name__ == "__main__":
    unittest.main()
