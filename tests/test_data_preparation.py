"""File discovery stays read-only; preparation runs only when requested."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = PROJECT_ROOT / "src" / "core"
for directory in (CORE_DIR, PROJECT_ROOT / "src" / "batch"):
    sys.path.insert(0, str(directory))

import batch_runner
from batch_params import RESOLUTION_10keV
from data_import import discover_data_files, energy_from_filename, sample_from_filename
from MELT_preparer import prepare_batch_data


def write_spectrum(path, counts):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("spectrum\n" + "".join(f"{count}\n" for count in counts), encoding="utf-8")


def file_snapshot(folder):
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*") if path.is_file()
    }


class DataPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.temporary_directory.cleanup)
        self.folder = Path(self.temporary_directory.name)

    def test_discovery_preserves_raw_files_and_finds_nested_spectra(self):
        write_spectrum(self.folder / "2_SAMPLE_10keV_seed2.dat", [1, 2])
        write_spectrum(self.folder / "nested" / "1_SAMPLE_10.00keV_seed1.dat", [3, 4])
        write_spectrum(self.folder / "unknown.dat", [5, 6])
        write_spectrum(self.folder / "batch_data" / "SAMPLE_10keV.dat", [100])
        write_spectrum(self.folder / "nested" / "batch_data" / "SAMPLE_10keV.dat", [200])
        before = file_snapshot(self.folder)

        filenames, resolutions = discover_data_files(str(self.folder))

        self.assertEqual(filenames, [
            "2_SAMPLE_10keV_seed2.dat",
            "nested/1_SAMPLE_10.00keV_seed1.dat",
            "unknown.dat",
        ])
        self.assertEqual(resolutions, {
            "2_SAMPLE_10keV_seed2.dat": "RESOLUTION_10keV",
            "nested/1_SAMPLE_10.00keV_seed1.dat": "RESOLUTION_10keV",
            "unknown.dat": "",
        })
        self.assertEqual(file_snapshot(self.folder), before)

    def test_discovery_does_not_create_batch_data(self):
        write_spectrum(self.folder / "1_SAMPLE_10keV_seed1.dat", [1, 2])
        discover_data_files(str(self.folder))
        self.assertFalse((self.folder / "batch_data").exists())

    def test_prepared_folder_can_be_selected_directly(self):
        prepared_folder = self.folder / "batch_data"
        write_spectrum(prepared_folder / "SAMPLE_10keV.dat", [3, 7])

        self.assertEqual(discover_data_files(str(prepared_folder)), (
            ["SAMPLE_10keV.dat"], {"SAMPLE_10keV.dat": "RESOLUTION_10keV"},
        ))

    def test_filename_metadata_supports_raw_prepared_and_nested_names(self):
        for filename in (
            "1_SAMPLE_10.00keV_seed1.dat",
            "SAMPLE_10keV.dat",
            "nested/1_SAMPLE_10.0keV_seed1.dat",
            "nested/SAMPLE_10keV.dat",
        ):
            with self.subTest(filename=filename):
                self.assertEqual(energy_from_filename(filename), "10keV")
                self.assertEqual(sample_from_filename(filename), "SAMPLE")
        self.assertEqual(sample_from_filename("nested/unknown.dat"), "unknown")

    def test_explicit_preparation_sums_with_background_and_ignores_outputs(self):
        write_spectrum(self.folder / "1_SAMPLE_10.00keV_seed1.dat", [1, 2, 3])
        write_spectrum(self.folder / "nested" / "2_SAMPLE_10.00keV_seed2.dat", [10, 20])
        write_spectrum(self.folder / "nested" / "batch_data" / "SAMPLE_10keV.dat", [500])
        raw_before = file_snapshot(self.folder)

        filenames, resolutions = prepare_batch_data(str(self.folder), add_bg="const")

        self.assertEqual(filenames, ["SAMPLE_10.00keV.dat"])
        self.assertEqual(resolutions, {"SAMPLE_10.00keV.dat": "RESOLUTION_10.00keV"})
        output = self.folder / "batch_data" / "SAMPLE_10.00keV.dat"
        self.assertEqual(output.read_text(encoding="utf-8").splitlines(), [
            "spectrum", "12", "23", "4",
        ])
        first_output = output.read_bytes()
        prepare_batch_data(str(self.folder), add_bg="const")
        self.assertEqual(output.read_bytes(), first_output)
        for name, original in raw_before.items():
            self.assertEqual((self.folder / name).read_bytes(), original)

    def test_explicit_preparation_supports_uniform_background(self):
        write_spectrum(self.folder / "1_SAMPLE_10keV_seed1.dat", [2, 4])

        with mock.patch("MELT_preparer.random.uniform", return_value=1.0):
            prepare_batch_data(str(self.folder), add_bg="uniform")

        output = self.folder / "batch_data" / "SAMPLE_10keV.dat"
        self.assertEqual(output.read_text(encoding="utf-8").splitlines(), ["spectrum", "3", "5"])

    def test_preparer_cli_accepts_folder_and_background(self):
        write_spectrum(self.folder / "1_SAMPLE_10keV_seed1.dat", [2, 4])

        process = subprocess.run(
            [sys.executable, str(CORE_DIR / "MELT_preparer.py"), str(self.folder), "--add-bg", "const"],
            capture_output=True, text=True, timeout=30,
        )

        self.assertEqual(process.returncode, 0, process.stderr)
        output = self.folder / "batch_data" / "SAMPLE_10keV.dat"
        self.assertEqual(output.read_text(encoding="utf-8").splitlines(), ["spectrum", "3", "5"])

    def test_preparer_cli_requires_an_explicit_folder(self):
        process = subprocess.run(
            [sys.executable, str(CORE_DIR / "MELT_preparer.py")],
            cwd=self.folder, capture_output=True, text=True, timeout=30,
        )

        self.assertNotEqual(process.returncode, 0)
        self.assertFalse((self.folder / "batch_data").exists())

    def test_algorithm_import_does_not_import_preparer_or_create_outputs(self):
        write_spectrum(self.folder / "1_SAMPLE_10keV_seed1.dat", [1, 2])
        before = file_snapshot(self.folder)
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(CORE_DIR)!r}); "
            "import melt, data_import; "
            "assert 'MELT_preparer' not in sys.modules"
        )

        process = subprocess.run(
            [sys.executable, "-c", code], cwd=self.folder,
            capture_output=True, text=True, timeout=30,
        )

        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(file_snapshot(self.folder), before)
        self.assertFalse((self.folder / "batch_data").exists())

    def test_batch_runner_reads_selected_file_without_changing_working_directory(self):
        for relative_name in ("1_SAMPLE_10keV_seed1.dat", "nested/SAMPLE_10keV.dat"):
            with self.subTest(relative_name=relative_name):
                selected_file = self.folder / relative_name
                write_spectrum(selected_file, [3, 7])
                before = file_snapshot(self.folder)
                original_cwd = Path.cwd()
                observed = {}

                class FakeMELT:
                    def __init__(self, config):
                        self.config = config
                        self.tau = np.array([100.0, 200.0])
                        observed["filename"] = config.name_file

                    def load_data(self, simulation_parameters):
                        observed["cwd"] = Path.cwd()
                        observed["simulation"] = simulation_parameters
                        self.Ds = np.loadtxt(self.config.name_file, skiprows=1)

                    def runMELT(self):
                        self.f2 = np.array([2.0, 6.0])
                        self.f_max_ent = np.array([3.0, 3.0])

                runner = batch_runner.BatchRunner(
                    main_dir=str(self.folder),
                    file_resolution_map={relative_name: RESOLUTION_10keV},
                    output_dir=str(self.folder / "results"),
                )
                with mock.patch.object(batch_runner, "pyMELT", FakeMELT), mock.patch.object(
                    batch_runner.os, "chdir", side_effect=AssertionError("MELT must not change cwd"),
                ):
                    result = runner.run({"name_file": relative_name})

                self.assertTrue(Path(observed["filename"]).is_absolute())
                self.assertEqual(Path(observed["filename"]), selected_file.resolve())
                self.assertEqual(observed["cwd"], original_cwd)
                self.assertIsNone(observed["simulation"])
                np.testing.assert_allclose(result[1], [0.25, 0.75])
                np.testing.assert_allclose(result[2], [0.5, 0.5])
                self.assertEqual(result[3], 10)
                self.assertEqual(Path.cwd(), original_cwd)
                self.assertEqual(file_snapshot(self.folder), before)
                self.assertFalse((self.folder / "batch_data").exists())


if __name__ == "__main__":
    unittest.main()
