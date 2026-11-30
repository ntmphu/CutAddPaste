"""Unittest entrypoint to regenerate the WADI Kaggle ablation notebook."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_ablation_notebook as B  # noqa: E402


class RegenerateNotebook(unittest.TestCase):
    def test_write_notebook(self):
        path = B.write_notebook(B.REPO_ROOT)
        self.assertEqual(path.read_bytes(), B.notebook_bytes(B.build_notebook_dict(B.REPO_ROOT)))
        print("\nwrote", path)


if __name__ == "__main__":
    unittest.main()
