"""Regression coverage for opening spectra without implicit preparation."""

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from flask import Flask

# pymelt_gui itself puts src/core and src/batch on sys.path when imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pymelt_gui.adapters.plotly_builders import build_params_effect
from pymelt_gui.jobs import batch_job
from pymelt_gui.routes import api_batch, api_export, api_files
from data_classes import MELTConfig


def _write_spectrum(path, counts=(3, 5, 8)):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("PALS spectrum\n" + "".join(f"{n}\n" for n in counts), encoding="utf-8")


def _config(name):
    return MELTConfig(
        name_file=name, stop_data=100, start_bg=90, stop_bg=100,
        psperchannel=3.0, binning=1, resolutionFunction=None,
        tau_start=None, tau_end=None,
    )


class GuiDataFilesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.folder = self.root / "spectra"
        self.folder.mkdir()
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.app = Flask(__name__)
        self.app.register_blueprint(api_files.bp)
        self.app.register_blueprint(api_batch.bp)
        self.app.extensions["pymelt_job_queue"] = MagicMock()
        self.client = self.app.test_client()
        for target, name, kwargs in (
            (api_files, "CACHE_ROOT", {"new": self.cache}),
            (api_batch, "CACHE_ROOT", {"new": self.cache}),
            (api_files, "get_maxent_failures", {"return_value": set()}),
            (api_files, "record_file_fingerprint", {}),
        ):
            patcher = patch.object(target, name, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_opening_raw_folder_preserves_files_and_repeat_names(self):
        names = [
            "001_Sample_10.00keV_repeat1.dat",
            "002_Sample_10.00keV_repeat2.dat",
            "nested/001_Sample_10.00keV_repeat1.dat",
            "plain.dat",
        ]
        for n, name in enumerate(names):
            _write_spectrum(self.folder / name, (n, n + 1))
        before = {p.relative_to(self.folder).as_posix(): p.read_bytes()
                  for p in self.folder.rglob("*") if p.is_file()}

        # Discovery must work even if the optional preparer cannot be imported.
        with patch.dict("sys.modules", {"MELT_preparer": None}):
            response = self.client.post("/api/files", json={"folder": str(self.folder)})

        self.assertEqual(response.status_code, 200)
        files = {f["name"]: f for f in response.get_json()["files"]}
        self.assertEqual(set(files), set(names))
        self.assertEqual(files[names[0]]["energy"], "10keV")
        self.assertEqual(files[names[0]]["resolution_key"], "RESOLUTION_10keV")
        self.assertEqual(files["plain.dat"]["resolution_key"], "")
        self.assertFalse((self.folder / "batch_data").exists())
        after = {p.relative_to(self.folder).as_posix(): p.read_bytes()
                 for p in self.folder.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_prepared_folder_is_selected_explicitly(self):
        _write_spectrum(self.folder / "001_Sample_10keV.dat")
        prepared = self.folder / "batch_data"
        _write_spectrum(prepared / "Sample_10keV.dat", (100, 200))

        raw = self.client.post("/api/files", json={"folder": str(self.folder)})
        summed = self.client.post("/api/files", json={"folder": str(prepared)})

        self.assertEqual([f["name"] for f in raw.get_json()["files"]],
                         ["001_Sample_10keV.dat"])
        self.assertEqual([f["name"] for f in summed.get_json()["files"]],
                         ["Sample_10keV.dat"])
        self.assertFalse((prepared / "batch_data").exists())

    def test_preview_reads_original_or_nested_file(self):
        for name in ("Sample_10keV.dat", "repeat/Sample_10keV.dat"):
            with self.subTest(name=name):
                _write_spectrum(self.folder / name, (13, 21, 34))
                response = self.client.get("/api/spectrum", query_string={
                    "folder": str(self.folder), "file": name,
                })
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.get_json()["counts"], [13, 21, 34])

    def test_preview_rejects_paths_outside_selected_folder(self):
        outside = self.root / "outside.dat"
        _write_spectrum(outside)
        for name in ("../outside.dat", str(outside)):
            with self.subTest(name=name):
                response = self.client.get("/api/spectrum", query_string={
                    "folder": str(self.folder), "file": name,
                })
                self.assertEqual(response.status_code, 400)

    def test_job_loads_selected_file_directly_without_changing_cwd(self):
        for folder, name in (
            (self.folder, "repeat/Sample_10keV.dat"),
            (self.folder / "batch_data", "Sample_10keV.dat"),
        ):
            with self.subTest(folder=folder):
                spectrum = folder / name
                _write_spectrum(spectrum, (7, 11))
                config = _config(name)
                instance = MagicMock()
                seen = {}

                def construct(actual_config, **kwargs):
                    seen["config"] = actual_config
                    seen["cwd"] = os.getcwd()
                    self.assertEqual(Path(actual_config.name_file).read_text(encoding="utf-8"),
                                     spectrum.read_text(encoding="utf-8"))
                    return instance

                initial_cwd = os.getcwd()
                with patch.object(batch_job, "pyMELT", side_effect=construct):
                    result = batch_job._run_pymelt_for_combo(
                        MagicMock(), threading.Event(), config, str(folder),
                    )

                self.assertIs(result, instance)
                self.assertEqual(Path(seen["config"].name_file), spectrum.resolve())
                self.assertEqual(config.name_file, name)
                self.assertEqual(seen["cwd"], initial_cwd)
                self.assertEqual(os.getcwd(), initial_cwd)
                instance.load_data.assert_called_once_with(None)
                instance.runMELT.assert_called_once_with()

    def test_cached_endpoints_fingerprint_selected_file(self):
        name = "nested/Sample_10keV.dat"
        _write_spectrum(self.folder / name)
        params = {"name_file": name}
        (self.cache / f"{batch_job._param_hash(params)}.npz").touch()

        for endpoint in ("/api/batch/check", "/api/batch/run"):
            with (
                self.subTest(endpoint=endpoint),
                patch.object(api_batch, "melt_config_from_payload",
                             return_value=(_config(name), params, str(self.folder))),
                patch.object(api_batch, "file_fingerprint_status", return_value="match") as fingerprint,
            ):
                self.app.extensions["pymelt_job_queue"].submit.return_value = "test-job"
                response = self.client.post(endpoint, json={})
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.get_json()["cached"])
                fingerprint.assert_called_once_with(name, self.folder / name)

    def test_export_preserves_distinct_raw_sample_labels_and_styles(self):
        # The same run number must not collapse different specimens into one.
        entries = [
            {"params": {"name_file": "day1/001_Sample_A_10.00keV_seed1.dat"}},
            {"params": {"name_file": "day1/001_Sample_B_10.00keV_seed1.dat"}},
            {"params": {"name_file": "day2/002_Sample_A_10.00keV_seed2.dat"}},
        ]
        options = {"styles": {
            "Sample_A": {"color": "#123456"},
            "Sample_B": {"color": "#abcdef"},
        }}
        with patch.object(api_export, "plot_and_print_lifetime_components") as plot:
            api_export._build_figure("distribution", entries, options)

        self.assertEqual(plot.call_args.kwargs["target_samples"], ["Sample_A", "Sample_B"])
        self.assertEqual(plot.call_args.kwargs["custom_colors"], ["#123456", "#abcdef"])
        self.assertEqual(plot.call_args.kwargs["entries"], entries[:2])

    def test_parameter_plot_matches_raw_and_prepared_sample_names(self):
        entries = [
            {"params": {"name_file": "day1/001_Sample_A_10.00keV_seed1.dat", "cutoff": 1e-6},
             "tau": [100, 200], "lt": [0.2, 0.8]},
            {"params": {"name_file": "Sample_A_10keV.dat", "cutoff": 1e-5},
             "tau": [100, 200], "lt": [0.4, 0.6]},
            {"params": {"name_file": "day1/001_Sample_B_10.00keV_seed1.dat", "cutoff": 1e-6},
             "tau": [100, 200], "lt": [0.9, 0.1]},
        ]
        figure = build_params_effect(entries, sample="Sample_A", parameter="cutoff")
        self.assertEqual([trace["y"] for trace in figure["data"]],
                         [[0.2, 0.8], [0.4, 0.6]])


if __name__ == "__main__":
    unittest.main()
