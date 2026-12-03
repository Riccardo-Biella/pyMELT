import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pymelt_gui.adapters.comparison_variants import discover_comparison_variants


def _row(cache_hash, name, **params):
    return {
        "file": f"{cache_hash}.npz",
        "params": {"name_file": name, **params},
    }


class ComparisonVariantTests(unittest.TestCase):
    def test_discovers_complete_and_incomplete_variants(self):
        rows = [
            _row("a1", "A_10keV.dat", Ntau=250, cutoff=1e-6),
            _row("b1", "B_10keV.dat", Ntau=250, cutoff=1e-6),
            _row("a2", "A_10keV.dat", Ntau=250, cutoff=1e-5),
            _row("b2", "B_10keV.dat", Ntau=250, cutoff=1e-5),
            _row("a3", "A_10keV.dat", Ntau=500, cutoff=1e-6),
        ]

        result = discover_comparison_variants(
            rows,
            ["A_10keV.dat", "B_10keV.dat"],
            failed_hashes={"b2"},
        )

        self.assertEqual(result["varying_parameters"], ["Ntau", "cutoff"])
        self.assertEqual(len(result["variants"]), 3)
        complete = [variant for variant in result["variants"] if variant["complete"]]
        incomplete = [variant for variant in result["variants"] if not variant["complete"]]
        self.assertEqual(len(complete), 2)
        self.assertEqual(len(incomplete), 1)
        self.assertEqual(incomplete[0]["missing_samples"], ["B_10keV.dat"])
        self.assertTrue(any(
            variant["failed_samples"] == ["B_10keV.dat"]
            for variant in complete
        ))

    def test_duplicate_hashes_for_one_sample_are_ambiguous(self):
        params = {"Ntau": 250, "cutoff": 1e-6}
        rows = [
            _row("a1", "A_10keV.dat", **params),
            _row("a2", "A_10keV.dat", **params),
            _row("b1", "B_10keV.dat", **params),
        ]

        variant = discover_comparison_variants(
            rows, ["A_10keV.dat", "B_10keV.dat"]
        )["variants"][0]

        self.assertFalse(variant["complete"])
        self.assertEqual(variant["ambiguous_samples"], ["A_10keV.dat"])
        self.assertEqual(variant["entries"], {"B_10keV.dat": "b1"})

    def test_variants_endpoint_ignores_manifest_rows_without_cache_files(self):
        import pymelt_gui.routes.api_plot as api_plot
        from pymelt_gui.app import create_app

        rows = [
            _row("a1", "A_10keV.dat", Ntau=250, cutoff=1e-6),
            _row("b1", "B_10keV.dat", Ntau=250, cutoff=1e-6),
            _row("missing", "A_10keV.dat", Ntau=500, cutoff=1e-5),
        ]
        # Keep the temporary cache inside the repository so the test also runs
        # in workspace-sandboxed environments on Windows.
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
            (root / "a1.npz").touch()
            (root / "b1.npz").touch()

            with (
                patch.object(api_plot, "CACHE_ROOT", root),
                patch.object(api_plot, "get_maxent_failures", return_value=set()),
            ):
                response = create_app().test_client().post(
                    "/api/plot/variants",
                    json={"files": ["A_10keV.dat", "B_10keV.dat"]},
                )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(len(payload["variants"]), 1)
        self.assertTrue(payload["variants"][0]["complete"])
        self.assertEqual(payload["variants"][0]["entries"], {
            "A_10keV.dat": "a1",
            "B_10keV.dat": "b1",
        })


if __name__ == "__main__":
    unittest.main()
