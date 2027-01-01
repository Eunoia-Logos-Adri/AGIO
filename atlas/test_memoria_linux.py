import tempfile
import unittest
from pathlib import Path

from memoria_linux import _parse_kib_fields, snapshot


class ProcfsParsingTests(unittest.TestCase):
    def test_parses_kib_fields_as_bytes(self):
        parsed = _parse_kib_fields(
            "RssAnon:\t12 kB\nVmHWM:\t20 kB\n",
            ("RssAnon", "VmHWM"),
            "status",
        )
        self.assertEqual(
            parsed, {"RssAnon_bytes": 12 * 1024, "VmHWM_bytes": 20 * 1024}
        )

    def test_missing_fields_fail_instead_of_appearing_as_zero(self):
        with self.assertRaisesRegex(ValueError, "missing fields: VmHWM"):
            _parse_kib_fields("RssAnon:\t0 kB\n", ("RssAnon", "VmHWM"), "status")

    def test_malformed_units_fail(self):
        with self.assertRaisesRegex(ValueError, "malformed RssAnon"):
            _parse_kib_fields("RssAnon:\t12 MB\n", ("RssAnon",), "status")

    def test_snapshot_reads_target_process_and_host_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "123").mkdir()
            status_fields = "\n".join(f"{name}:\t1 kB" for name in (
                "RssAnon", "RssFile", "RssShmem", "VmRSS", "VmHWM", "VmSwap"
            ))
            (root / "123" / "status").write_text(status_fields, encoding="ascii")
            (root / "meminfo").write_text("MemAvailable:\t99 kB\n", encoding="ascii")

            result = snapshot(123, root)

        self.assertEqual(result["pid"], 123)
        self.assertEqual(result["process"]["VmHWM_bytes"], 1024)
        self.assertEqual(result["host"]["MemAvailable_bytes"], 99 * 1024)

    def test_invalid_pid_fails(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            snapshot(0)


if __name__ == "__main__":
    unittest.main()
