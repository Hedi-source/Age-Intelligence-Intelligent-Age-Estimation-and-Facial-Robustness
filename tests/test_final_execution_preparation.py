"""Authorization/readiness/resume checks on temporary synthetic data only."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'src'))
import evaluate_final_mivolo as final
import authorize_final_mivolo as auth


class ExecutionPreparationTests(unittest.TestCase):
    def test_grant_requires_confirmation_and_exact_fingerprint(self):
        for confirmed,expected in [(False,'a'*64),(True,'b'*64)]:
            with self.assertRaises(PermissionError):auth.authorization_payload('primary','a'*64,expected,confirmed)
        value=auth.authorization_payload('primary','a'*64,'a'*64,True)
        self.assertEqual(value['allowed_cohorts'],['primary'])
        self.assertTrue(value['approved_by_user'])

    def test_supplementary_scope_separate_and_old_lock_not_rebound(self):
        value=auth.authorization_payload('primary','a'*64,'a'*64,True)
        with self.assertRaises(PermissionError):auth.authorization_payload('supplementary','a'*64,'a'*64,True)
        both=auth.authorization_payload('supplementary','a'*64,'a'*64,True,value)
        self.assertEqual(both['allowed_cohorts'],['primary','supplementary'])
        self.assertEqual(value['allowed_cohorts'],['primary'])
        with self.assertRaises(PermissionError):auth.authorization_payload('primary','b'*64,'b'*64,True,value)

    def test_primary_authorization_cannot_enter_supplementary_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);lock=root/'lock.json';lock.write_text('{}')
            grant=root/'auth.json';grant.write_text(json.dumps(auth.authorization_payload('primary',final.sha(lock),final.sha(lock),True)))
            with patch.object(final,'OUT',root),patch.object(final,'AUTH',grant),patch.object(final,'preparation_contract',return_value={}):
                final.require_authorization(True,'primary')
                with patch.object(final,'load_cohort') as loader,patch.object(final,'MivoloPredictor') as model:
                    with self.assertRaisesRegex(PermissionError,'cohort'):final.run('supplementary',root,True)
                    loader.assert_not_called();model.assert_not_called()

    def test_readonly_readiness_never_creates_authorization(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'lock.json').write_text('{}');grant=root/'no_authorization.json'
            with patch.object(auth,'ROOT',root),patch.object(auth,'OUT',root),patch.object(auth,'AUTH',grant),patch.object(auth,'preparation_contract',return_value={}):
                result=auth.readiness()
            self.assertFalse(grant.exists());self.assertFalse(result['authorization_file_exists'])
            self.assertFalse(result['final_file_contents_or_images_opened'])

    def test_resume_reuses_completed_record_and_rejects_mixed_provenance(self):
        # ONLY generated two-pixel-pattern photos, temporary identities/ages and a fake model.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);images=root/'synthetic';images.mkdir();out=root/'output';out.mkdir()
            (out/'lock.json').write_text('{}');rows=[];counter={'forwards':0}
            for i in range(2):
                name=f'synthetic_{i}.png';path=images/name
                Image.new('RGB',(16,16),(50+i,80,100)).save(path)
                rows.append(dict(filename=name,subject_id=f'toy{i}',sha256=final.sha(path),age=20.))
            class FakePredictor:
                def predict_rgb(self,rgb):
                    counter['forwards']+=1
                    return dict(age_years=21.,status='prediction_ready',face_count=1)
            with patch.object(final,'OUT',out),patch.object(final,'require_authorization'),patch.object(final,'load_cohort',return_value=rows),patch.object(final,'MivoloPredictor',FakePredictor):
                with patch.object(final.time,'perf_counter',side_effect=[0.,1.,901.]):
                    with self.assertRaisesRegex(RuntimeError,'chunk limit'):final.run('primary',images,True)
                first=out/'records'/(rows[0]['sha256']+'.json');original=first.read_bytes()
                self.assertEqual(counter['forwards'],1);self.assertFalse((out/'primary_results.json').exists())
                final.run('primary',images,True)
                self.assertEqual(counter['forwards'],2);self.assertEqual(first.read_bytes(),original)
                self.assertTrue(json.loads((out/'primary_results.json').read_text())['complete'])
                bad=json.loads(first.read_text());bad['preparation_sha256']='bad';first.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError,'provenance'):final.run('primary',images,True)
                self.assertEqual(counter['forwards'],2)


if __name__=='__main__':unittest.main()
