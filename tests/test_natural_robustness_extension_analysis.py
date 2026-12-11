"""Synthetic checks; no project images, age outputs or final-test data loaded."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import analyze_natural_robustness_extension as a


def fixtures():
    rows=[]
    for i in range(30):
        labels={k:v[-1] for k,v in a.original.FIELDS.items()}
        labels.update(manual_face_presence='yes',target_ambiguity='no_obvious_ambiguity',
                      glasses='visible' if i<15 else 'no',roll='visible' if i<15 else 'no')
        rows.append(dict(sample_id=f'N{i+1:03d}',status='prediction_ready',face_count=1,
            real_age=20.,point_age=23. if i<15 else 21.,absolute_error=3. if i<15 else 1.,
            labels=labels,geometry=dict(box=[25.,25.,50.,50.],width=100,height=100)))
    return rows


class ExtensionTests(unittest.TestCase):
    def test_exact_support_and_roll(self):
        result=a.phase_analysis(fixtures())
        for key in ['glasses','roll']:
            self.assertTrue(result['contrasts'][key]['supported'])
            self.assertEqual(result['contrasts'][key]['mae_difference_years'],2.)

    def test_unknown_not_coerced_and_metrics_withheld(self):
        rows=fixtures();rows[0]['labels']['glasses']='uncertain'
        result=a.phase_analysis(rows)['contrasts']['glasses']
        self.assertEqual(result['eligible_unknown'],1)
        self.assertFalse(result['supported'])
        self.assertIsNone(result['condition_group']['mae'])
        self.assertIsNone(result['reference_group']['median_absolute_error'])

    def test_failure_retained_in_denominator(self):
        rows=fixtures();rows[0].update(status='no_face_detected',face_count=0,point_age=None,absolute_error=None)
        rows[0]['geometry']['box']=None
        result=a.phase_analysis(rows)
        self.assertEqual(result['all_inputs']['inputs'],30)
        self.assertEqual(result['all_inputs']['successful'],29)
        self.assertEqual(result['all_inputs']['no_face'],1)
        self.assertEqual(result['primary_eligible']['inputs'],29)

    def test_multi_and_target_ambiguity_excluded_but_kept(self):
        rows=fixtures();rows[0]['face_count']=3;rows[1]['labels']['target_ambiguity']='uncertain'
        result=a.phase_analysis(rows)
        self.assertEqual(result['exclusion_count'],2)
        self.assertEqual(result['all_inputs']['multiple_faces'],1)
        self.assertIsNone(result['multiple_face_summary']['mae'])

    def test_geometry_strict_cutoffs_and_center_boundaries(self):
        r=fixtures()[0];r['geometry'].update(width=100,height=100,box=[5.,5.,40.,40.])
        self.assertEqual(a.condition_value(r,'off_center'),'no')  # center exactly0.25
        r['geometry']['box']=[0.,0.,20.,50.]  # exactly0.1 area
        self.assertEqual(a.condition_value(r,'small_area'),'no')
        r['geometry']['box']=[0.,0.,64.,64.]
        self.assertEqual(a.condition_value(r,'small_pixels'),'no')

    def test_cooccurrence_known_denominators(self):
        rows=fixtures();rows[0]['labels']['roll']='uncertain'
        result=a.phase_analysis(rows)['cooccurrence']['glasses']['roll']
        self.assertEqual(result,dict(both_positive=14,both_known_denominator=29))


if __name__=='__main__':unittest.main()
