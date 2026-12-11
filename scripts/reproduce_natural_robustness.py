"""Run unchanged natural-audit code into a NEW, local-only output directory.

No age-model inference is provided. Analyze requires the original research
runtime/artifacts for provenance checks. Present uses saved development outputs.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "artifacts/natural_robustness_audit_v1/exploratory_extension_20261205/analysis_exploratory_20261206"
SAFE_OUTPUT_ROOT = ROOT / "artifacts/natural_robustness_reproductions"
# Approved 2026-12-06 saved outputs, not new model/calibration parameters.
APPROVED_DATA_HASHES = {
    "results.json": "5f0cf7cfd8497c01002c2625cdfc6a577a1282125291f3454e163b8670130d30",
    "joined_records.json": "2c2d764c20da650e6ae047669e8e984f48ee35f189ecc126c482b872f6096396",
    "analysis_input_lock.json": "2dfbe22d5bc3f84e88c813ada7c9f9d90c197b6673c2e0d47fb7785a829b138d",
    "frozen_annotations.json": "4bd6420deb9e277165bbc782661c52739582ee729d3ba15f0171b3fd4f61e528",
}
sys.path.insert(0, str(ROOT / "scripts"))


def output_path(value):
    path = (ROOT / value).resolve()
    safe = SAFE_OUTPUT_ROOT.resolve()
    if path == safe or not path.is_relative_to(safe):
        raise ValueError("Output must be a new subdirectory of artifacts/natural_robustness_reproductions")
    if path.exists():
        raise FileExistsError("Output already exists; preserve it and select a new run directory")
    return path


def saved_inputs(value):
    path = (ROOT / value).resolve()
    if path != SAVED.resolve() and not path.is_relative_to(SAFE_OUTPUT_ROOT.resolve()):
        raise ValueError("Only the saved natural audit or its isolated reproductions may be used")
    names = ["results.json", "joined_records.json", "analysis_input_lock.json", "frozen_annotations.json"]
    hashes = {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in names}
    if hashes != APPROVED_DATA_HASHES:
        raise ValueError("Saved files differ from the approved scientific outputs")
    result = json.loads((path / "results.json").read_text(encoding="utf-8-sig"))
    lock = json.loads((path / "analysis_input_lock.json").read_text(encoding="utf-8-sig"))
    if (result.get("joined_images") != 120 or result.get("new_age_predictions") != 0
            or lock.get("study") != "extended_exploratory_development_audit"
            or lock.get("minimum_successes_each_group") != 15
            or result.get("input_lock_sha256") != hashes["analysis_input_lock.json"]
            or lock.get("labels_sha256") != hashes["frozen_annotations.json"]):
        raise ValueError("Saved natural-audit provenance or scope differs")
    return path, hashes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["analyze", "present"], required=True)
    parser.add_argument("--input-dir", default=str(SAVED))
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    destination = output_path(args.output_dir)
    if args.stage == "analyze":
        if args.input_dir != str(SAVED):
            parser.error("--input-dir applies only to present; analyze uses the original frozen inputs")
        module = importlib.import_module("analyze_natural_robustness_extension")
        previous = module.OUT
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            module.OUT = destination
            module.main()
            saved_inputs(str(destination))
        finally:
            module.OUT = previous
    else:
        source, before = saved_inputs(args.input_dir)
        plot = importlib.import_module("plot_natural_robustness_extension")
        report = importlib.import_module("report_natural_robustness_extension")
        previous = (plot.OUT, plot.DEST, report.ROOT, report.a.OUT)
        (destination / "reports").mkdir(parents=True)
        # The unchanged plotter writes figure_manifest.json beside its inputs.
        # Give it private copies so the original scientific directory is read-only.
        copies = destination / "inputs"
        copies.mkdir()
        for name in before:
            shutil.copyfile(source / name, copies / name)
        try:
            plot.OUT = copies
            plot.DEST = destination / "reports/figures/natural_robustness_20261206"
            plot.main()
            report.ROOT = destination
            report.a.OUT = copies
            report.main()
            if saved_inputs(str(source))[1] != before:
                raise ValueError("Saved inputs changed during presentation reproduction")
        finally:
            plot.OUT, plot.DEST, report.ROOT, report.a.OUT = previous
    print("Isolated reproduction complete:", destination)


if __name__ == "__main__":
    main()
