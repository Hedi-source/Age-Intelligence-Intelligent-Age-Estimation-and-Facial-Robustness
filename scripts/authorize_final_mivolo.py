"""Read-only readiness by default; grant is ONLY for a later explicit user approval."""
import argparse
import json
from pathlib import Path
import shutil
from evaluate_final_mivolo import ROOT,OUT,AUTH,preparation_contract,sha


def authorization_payload(cohort,lock_sha,expected_sha,user_confirmed,existing=None):
    if not user_confirmed or expected_sha!=lock_sha:raise PermissionError('Explicit confirmation and exact approved lock fingerprint required')
    if cohort not in {'primary','supplementary'}:raise ValueError('Unknown cohort')
    allowed=[]
    if existing is not None:
        if existing.get('preparation_lock_sha256')!=lock_sha or existing.get('approved_by_user') is not True:
            raise PermissionError('Existing authorization differs; preserve it for review')
        allowed=existing.get('allowed_cohorts',[])
        if not isinstance(allowed,list) or any(v not in {'primary','supplementary'} for v in allowed):raise ValueError('Malformed scope')
    if cohort=='supplementary' and 'primary' not in allowed:raise PermissionError('Primary approval must precede supplementary approval')
    return dict(approved_by_user=True,preparation_lock_sha256=lock_sha,
        allowed_cohorts=[c for c in ['primary','supplementary'] if c in set(allowed+[cohort])],
        purpose='Frozen evaluation only; no tuning, model replacement or PR merge')


def readiness():
    lock=OUT/'lock.json'
    if not lock.is_file():raise RuntimeError('Prepare the frozen evaluation contract first')
    if json.loads(lock.read_text())!=preparation_contract():raise RuntimeError('Preparation lock/source/runtime mismatch')
    image_root=(ROOT/'datasets/AgeDB/AgeDB/images')
    return dict(preparation_contract_verified=True,preparation_lock_sha256=sha(lock),
        authorization_file_exists=AUTH.exists(),image_root_directory_exists=image_root.is_dir(),
        primary_manifest_file_exists=(ROOT/'work/agedb_calibration/locked_test_selection.csv').is_file(),
        supplementary_manifest_file_exists=(ROOT/'work/agedb_calibration/locked_test_all_images.csv').is_file(),
        free_workspace_gib=shutil.disk_usage(ROOT).free/1024**3,
        final_file_contents_or_images_opened=False,
        per_image_existence_and_hash_checks='deferred_until_explicitly_authorized_execution')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Read-only; does not authorize or execute')
    parser.add_argument('--grant',choices=['primary','supplementary'])
    parser.add_argument('--user-confirmed',action='store_true')
    parser.add_argument('--expected-lock-sha256')
    args=parser.parse_args()
    if args.check and args.grant:parser.error('Choose read-only check OR grant')
    if not args.grant:
        print(json.dumps(readiness(),indent=2));return
    # No dataset loader/model construction occurs even when a grant is later approved.
    status=readiness()
    existing=json.loads(AUTH.read_text()) if AUTH.exists() else None
    value=authorization_payload(args.grant,status['preparation_lock_sha256'],args.expected_lock_sha256,args.user_confirmed,existing)
    temp=AUTH.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8',newline='\n') as file:file.write(json.dumps(value,indent=2)+'\n')
    temp.replace(AUTH)
    print('Authorization recorded for '+','.join(value['allowed_cohorts'])+'. No final data was opened and no evaluation was started.')


if __name__=='__main__':main()
