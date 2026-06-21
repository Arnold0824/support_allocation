import unittest
from pathlib import Path


class PublicSmokeTest(unittest.TestCase):
    def test_public_modules_import(self):
        import src.data  # noqa: F401
        import src.features  # noqa: F401
        import src.metrics  # noqa: F401
        import src.models  # noqa: F401
        import src.simulation  # noqa: F401

    def test_data_access_notes_present(self):
        root = Path(__file__).resolve().parents[1]
        data_note = root / "DATA_ACCESS.md"
        self.assertTrue(data_note.exists())
        text = data_note.read_text(encoding="utf-8")
        self.assertIn("OULAD", text)
        self.assertIn("UCI", text)


if __name__ == "__main__":
    unittest.main()
