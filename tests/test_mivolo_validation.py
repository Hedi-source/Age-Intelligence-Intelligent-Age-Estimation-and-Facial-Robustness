"""Synthetic tests of selection safeguards, pairing and failure accounting."""
import copy
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "scripts"))
from mivolo_validation_support import compare, validate_rows
from evaluate_mivolo_validation import check_record


def rows():
    reference=[{"filename":f"{i}.jpg", "subject_id":f"s{i}", "age":40.,
                "status":"prediction_ready", "expected_age":50.} for i in range(3)]
    candidate=[{**r,"point_age":45.} for r in reference]
    return reference,candidate


class ValidationTests(unittest.TestCase):
    def test_clear_improvement_passes_only_clean_gate(self):
        a,b=rows();r=compare(a,b,3)
        self.assertEqual(r["reference_identity_macro_mae"],10)
        self.assertEqual(r["candidate_identity_macro_mae"],5)
        self.assertEqual(r["paired_identity_bootstrap_95pct_ci"],[-5.,-5.])
        self.assertEqual(r["decision"],"passes_clean_gate_requires_review_and_robustness")
        self.assertFalse(r["model_replacement_authorized"])

    def test_identity_macro_gives_equal_weight_to_people(self):
        a,b=rows();a[0]["expected_age"]=60.;b[0]["point_age"]=60.
        a+= [copy.deepcopy(a[0]) for _ in range(9)]
        b+= [copy.deepcopy(b[0]) for _ in range(9)]
        for i in range(3,len(a)):a[i]["filename"]=b[i]["filename"]=f"extra{i}.jpg"
        r=compare(a,b,3)
        self.assertAlmostEqual(r["reference_identity_macro_mae"],40/3)
        self.assertNotAlmostEqual(r["reference_identity_macro_mae"],r["reference_image_mae"])

    def test_selective_failure_cannot_make_candidate_pass(self):
        a,b=rows();b[0].update(status="prediction_failed",point_age=None)
        r=compare(a,b,3)
        self.assertEqual(r["paired_images"],2)
        self.assertFalse(r["acceptance_checks"]["prediction_statuses_identical"])
        self.assertFalse(r["acceptance_checks"]["all_115_identities_paired"])
        self.assertEqual(r["availability"]["candidate"]["prediction_failed"],1)

    def test_no_successful_prediction_is_reported_without_crashing(self):
        a,b=rows()
        for r in b:r.update(status="prediction_failed",point_age=None)
        self.assertEqual(compare(a,b,3)["decision"],"ineligible_no_paired_predictions")

    def test_tiny_gain_and_regression_do_not_pass(self):
        for age in [49.9,51.]:
            a,b=rows()
            for r in b:r["point_age"]=age
            self.assertNotEqual(compare(a,b,3)["decision"],"passes_clean_gate_requires_review_and_robustness")

    def test_pairing_mismatch_and_nonfinite_success_raise(self):
        a,b=rows();b.reverse()
        with self.assertRaises(ValueError):compare(a,b,3)
        a,b=rows();b[0]["point_age"]=float('nan')
        with self.assertRaises(ValueError):compare(a,b,3)

    def test_duplicates_and_unsafe_paths_rejected(self):
        a,_=rows();validate_rows(a,3,3)
        a[0]["filename"]="../other.jpg"
        with self.assertRaises(ValueError):validate_rows(a,3,3)
        a,_=rows();a[0]["filename"]=a[1]["filename"]
        with self.assertRaises(ValueError):validate_rows(a,3,3)

    def test_checkpoint_identity_mismatch_rejected(self):
        a,_=rows();row={**a[0],"source_sha256":"hash"}
        record={**row,"point_age":45.}
        check_record(record,row)
        record["subject_id"]="wrong"
        with self.assertRaises(ValueError):check_record(record,row)

    def test_supported_band_regression_blocks_overall_improvement(self):
        a,b=[],[]
        for i in range(60):
            age=40. if i < 30 else 70.
            for j in range(2):
                row={"filename":f"{i}_{j}.jpg","subject_id":f"s{i}","age":age,
                     "status":"prediction_ready","expected_age":60. if i < 30 else 71.}
                a.append(row);b.append({**row,"point_age":41. if i < 30 else 73.})
        r=compare(a,b,60)
        self.assertTrue(r["acceptance_checks"]["gain_at_least_0p25_and_ci_upper_below_zero"])
        self.assertFalse(r["acceptance_checks"]["supported_band_increase_at_most_one"])


if __name__ == "__main__":unittest.main()
