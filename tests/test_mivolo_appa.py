"""Synthetic APPA target separation, pairing, failures and band safeguards."""
from pathlib import Path
import sys
import unittest
from copy import deepcopy
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from mivolo_appa_support import align,compare


def tables():
    rows=[{'file_name':f'{i}.jpg','real_age':40.,'apparent_age_avg':50.,'original_sha256':str(i)} for i in range(3)]
    refs=[{'filename':r['file_name'],'age':40.,'status':'prediction_ready','expected_age':50.} for r in rows]
    official=[dict(r) for r in rows];aligned=align(rows,refs,official,3)
    predictions=[{k:r[k] for k in ('filename','real_age','apparent_age','source_sha256')}|{'status':'prediction_ready','point_age':45.} for r in aligned]
    return aligned,predictions


class AppaTests(unittest.TestCase):
    def test_supported_age_band_regression_blocks_overall_improvement(self):
        a,b=tables();rows=[];predictions=[]
        for i in range(100):
            row=deepcopy(a[0]);pred=deepcopy(b[0]);name=f'{i}.jpg'
            row['filename']=pred['filename']=name
            if i<50:
                row['reference']['expected_age']=40.;pred['point_age']=42.
            else:
                row['real_age']=pred['real_age']=70.
                row['reference']['expected_age']=90.;pred['point_age']=70.
            rows.append(row);predictions.append(pred)
        result=compare(rows,predictions)
        self.assertTrue(result['checks']['real_age_gain_at_least_0p25'])
        self.assertFalse(result['checks']['supported_real_age_band_regression_at_most_one'])

    def test_real_age_primary_even_when_apparent_age_worsens(self):
        a,b=tables();r=compare(a,b)
        self.assertEqual(r['primary_real_age']['difference'],-5.)
        self.assertEqual(r['secondary_apparent_age']['difference'],5.)
        self.assertEqual(r['decision'],'supports_candidate_on_appa_validation_requires_review')
        self.assertFalse(r['identity_metrics_available']);self.assertFalse(r['model_replacement_authorized'])

    def test_apparent_improvement_cannot_rescue_real_age_regression(self):
        a,b=tables()
        for r in a:r['apparent_age']=60.;r['reference']['expected_age']=45.
        for p in b:p.update(apparent_age=60.,point_age=55.)
        r=compare(a,b);self.assertLess(r['secondary_apparent_age']['difference'],0)
        self.assertFalse(r['checks']['real_age_gain_at_least_0p25'])

    def test_failures_are_counted_and_block_acceptance(self):
        a,b=tables();b[0].update(status='prediction_failed',point_age=None)
        r=compare(a,b);self.assertEqual(r['paired_images'],2)
        self.assertFalse(r['checks']['prediction_statuses_identical'])
        for p in b:p.update(status='prediction_failed',point_age=None)
        self.assertEqual(compare(a,b)['decision'],'ineligible_no_paired_predictions')

    def test_misaligned_labels_and_nan_success_rejected(self):
        a,b=tables();b.reverse()
        with self.assertRaises(ValueError):compare(a,b)
        a,b=tables();b[0]['point_age']=float('nan')
        with self.assertRaises(ValueError):compare(a,b)

    def test_duplicate_paths_and_swapped_official_targets_rejected(self):
        rows=[{'file_name':'../bad.jpg','real_age':40.,'apparent_age_avg':50.,'original_sha256':'x'}]
        refs=[{'filename':'../bad.jpg','age':40.,'status':'prediction_ready','expected_age':45.}]
        with self.assertRaises(ValueError):align(rows,refs,rows,1)
        rows[0]['file_name']='ok.jpg';refs[0]['filename']='ok.jpg';official=[{**rows[0],'real_age':50.}]
        with self.assertRaises(ValueError):align(rows,refs,official,1)


if __name__=='__main__':unittest.main()
