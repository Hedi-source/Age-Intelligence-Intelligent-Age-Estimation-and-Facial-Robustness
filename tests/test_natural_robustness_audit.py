"""Synthetic-only checks of selection, blinding inputs and support rules."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import natural_robustness_audit as audit


class NaturalAuditTests(unittest.TestCase):
    def test_selection_is_order_and_outcome_independent(self):
        rows=[dict(file_name=f'{i:04d}.jpg',real_age=i%100,error=i%17) for i in range(1500)]
        chosen=[r['file_name'] for r in audit.select(rows)]
        changed=[dict(r,real_age=99-r['real_age'],error=999) for r in reversed(rows)]
        self.assertEqual(chosen,[r['file_name'] for r in audit.select(changed)])
        self.assertEqual(len(set(chosen)),120)
        with self.assertRaises(ValueError):audit.select(rows[:-1])

    def test_annotation_binding_complete_labels_and_blinding(self):
        label={k:v[0] for k,v in audit.FIELDS.items()};label['sample_id']='toy'
        obj=dict(selection_sha256='a',role='primary',reviewer='r1',blinding_confirmed=True,annotations=[label])
        self.assertEqual(set(audit.validate_annotations(obj,['toy'],'a')),{'toy'})
        for field,value in [('blinding_confirmed',False),('selection_sha256','bad'),('role','secondary')]:
            bad=copy.deepcopy(obj);bad[field]=value
            with self.assertRaises(ValueError):audit.validate_annotations(bad,['toy'],'a')
        with self.assertRaises(ValueError):audit.validate_annotations(obj,['toy','other'],'a')
        bad=copy.deepcopy(obj);bad['annotations'][0]['glasses']=''
        with self.assertRaises(ValueError):audit.validate_annotations(bad,['toy'],'a')

    def fixtures(self,n=30):
        rows=[];labels={};geometry={}
        for i in range(n):
            sid=str(i)
            rows.append(dict(sample_id=sid,status='prediction_ready',point_age=22.,real_age=20.,face_count=1))
            labels[sid]={k:v[-1] for k,v in audit.FIELDS.items()}
            labels[sid].update(manual_face_presence='yes',target_ambiguity='no_obvious_ambiguity',glasses='visible' if i<15 else 'no')
            geometry[sid]=dict(box=[25.,25.,50.,50.],width=100,height=100)
        return rows,labels,geometry

    def test_minimum_support_and_unknown_not_reassigned(self):
        rows,labels,g=self.fixtures()
        result=audit.comparisons(rows,labels,g)['conditions']['glasses']
        self.assertTrue(result['supported']);self.assertEqual(result['mean_error_difference_years'],0.)
        labels['0']['glasses']='uncertain'
        result=audit.comparisons(rows,labels,g)['conditions']['glasses']
        self.assertFalse(result['supported']);self.assertIsNone(result['condition_group']['mae'])
        self.assertEqual(result['eligible_uncertain'],1)

    def test_ambiguity_failure_and_geometry_boundaries(self):
        rows,labels,g=self.fixtures()
        rows[0]['face_count']=2;labels['1']['target_ambiguity']='uncertain'
        rows[2].update(status='no_face_detected',face_count=0,point_age=None);g['2']['box']=None
        result=audit.comparisons(rows,labels,g)
        self.assertEqual(result['all120']['no_face'],1)
        self.assertEqual(result['excluded_from_contrasts'],3)
        self.assertEqual(result['multiple_face_cases']['inputs'],1)
        self.assertEqual(result['conditions']['off_center']['all120_label_counts']['no'],29)
        self.assertEqual(result['conditions']['small_pixels']['all120_label_counts']['yes'],29)


if __name__=='__main__':unittest.main()
