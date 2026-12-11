"""Prepare/smoke/run the frozen nine-corruption MiVOLO comparison; no promotion."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"));sys.path.insert(0,str(ROOT/"src"))
from evaluate_agedb_robustness import CONDITIONS, LOCALIZED_OCCLUSION, perturb_image
from evaluate_mivolo_validation import write_json
from mivolo_validation_support import MiVOLOAdapter
from mivolo_robustness_support import PROTOCOL, contract, inputs, summarize
from prepare_mivolo_pilot import digest

OUT=ROOT/"artifacts/mivolo_robustness_v1"


def check_record(record,row,condition):
    if any(record[k]!=row[k] for k in ("filename","subject_id","age","source_sha256")) or record["condition"]!=condition:
        raise ValueError("Cached record identity/condition/hash differs")
    if record["status"] not in {"prediction_ready","prediction_failed","no_face_detected","not_eligible_baseline_face_not_found"}:raise ValueError("Invalid status")
    if record["status"]=="prediction_ready":
        import math
        if not math.isfinite(float(record["point_age"])):raise ValueError("Nonfinite cached prediction")


def execute(smoke,image_root):
    import numpy as np
    import psutil
    from PIL import Image,ImageOps
    from age_intelligence.inference.face_detection import YuNetFaceDetector,crop_face_square
    study,selected,reference,clean=inputs()
    frozen=contract()
    lock=OUT/"protocol_lock.json"
    if not lock.exists() or json.loads(lock.read_text())!=frozen:raise ValueError("Prepare lock mismatch; do not run or resume")
    image_root=(image_root or Path(study["agedb_image_root"])).resolve()
    model=MiVOLOAdapter()
    detector=YuNetFaceDetector(ROOT/"artifacts/models/face_detection_yunet_2023mar.onnx",score_threshold=.6)
    model.predict(np.zeros((128,128,3),dtype=np.uint8))
    output={condition:{} for condition in CONDITIONS}
    budget=OUT/("smoke_budget.json" if smoke else "execution_budget.json")
    prior=json.loads(budget.read_text())["active_seconds"] if budget.exists() and not smoke else 0.
    started=time.perf_counter();completed=0;parity=0
    try:
        for index,row in enumerate(selected[:2] if smoke else selected):
            path=(image_root/row["filename"]).resolve()
            if not path.is_relative_to(image_root) or digest(path)!=row["source_sha256"]:raise ValueError("Image bytes/path changed")
            with Image.open(path) as image:rgb=np.asarray(ImageOps.exif_transpose(image).convert("RGB"),dtype=np.uint8)
            base_faces=detector.detect(rgb);base_box=base_faces[0] if base_faces else None
            for condition in CONDITIONS:
                if prior+time.perf_counter()-started>PROTOCOL["seconds_budget"] or psutil.Process().memory_info().rss>6*1024**3:raise RuntimeError("Resource cap reached; keep partial records")
                cache=OUT/("smoke_records" if smoke else "records")/f"{index:03d}_{condition}.json"
                if cache.exists() and not smoke:
                    result=json.loads(cache.read_text());check_record(result,row,condition)
                else:
                    result={k:row[k] for k in ("filename","subject_id","age","source_sha256")}
                    result.update(condition=condition,status="prediction_failed",point_age=None,error=None,face_count=None)
                    before=time.perf_counter()
                    try:
                        if condition in LOCALIZED_OCCLUSION and base_box is None:
                            result["status"]="not_eligible_baseline_face_not_found"
                        else:
                            transformed=perturb_image(rgb,condition,base_box,detector._cv2)
                            faces=base_faces if condition=="original" else detector.detect(transformed)
                            result["face_count"]=len(faces)
                            if not faces:result["status"]="no_face_detected"
                            else:
                                result.update(point_age=model.predict(crop_face_square(transformed,faces[0],0.)),status="prediction_ready")
                    except Exception as exc:result.update(error=type(exc).__name__+": "+str(exc))
                    result["image_seconds"]=time.perf_counter()-before
                    write_json(cache,result)
                if condition=="original":
                    prior_clean=clean[row["filename"]]
                    if result["status"]!=prior_clean["status"]:raise ValueError("Clean status differs from completed validation")
                    if result["status"]=="prediction_ready" and abs(result["point_age"]-float(prior_clean["point_age"]))>=1e-4:raise ValueError("Clean candidate value differs from completed validation")
                    parity+=1
                if smoke and result["status"]!=reference[condition][row["filename"]]["status"]:raise ValueError("Smoke detector status differs from frozen reference")
                output[condition][row["filename"]]=result;completed+=1
            if not smoke:print(f"Completed identity {index+1}/115 ({completed}/1150 condition records)",flush=True)
    finally:write_json(budget,{"active_seconds":prior+time.perf_counter()-started,"completed_records_this_attempt":completed})
    if contract()!=frozen:raise ValueError("Execution contract changed")
    if smoke:
        report={"technical_smoke_passed":True,"identities":2,"conditions":10,"records":completed,
                "clean_validation_parity_checks":parity,"full_robustness_executed":False,"calibration_or_test_accessed":False}
        write_json(OUT/"smoke.json",report)
    else:
        report=summarize(reference,output)
        memory=psutil.Process().memory_info()
        report.update(protocol=PROTOCOL,execution=json.loads(budget.read_text()),clean_validation_parity_checks=parity,
          peak_working_set_gib=getattr(memory,"peak_wset",memory.rss)/1024**3,
          median_condition_seconds=float(np.median([r["image_seconds"] for table in output.values() for r in table.values()])),
          limitation="Synthetic validation only; private/public pretraining overlap unresolved; no natural 3D-pose/mask claim",
          final_test_accessed=False,calibration_data_accessed=False,intervals_produced=False)
        write_json(OUT/"comparison.json",report)
    print(json.dumps(report,indent=2,allow_nan=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["prepare","smoke","run"],required=True)
    parser.add_argument("--image-root",type=Path)
    args=parser.parse_args()
    if args.stage=="prepare":
        _,selected,_,_=inputs();value=contract();path=OUT/"protocol_lock.json"
        if path.exists() and json.loads(path.read_text())!=value:raise ValueError("Existing lock differs; do not overwrite")
        write_json(path,value);print(f"Prepared {len(selected)} fixed identities x 10 conditions. No inference.")
    else:execute(args.stage=="smoke",args.image_root)


if __name__=="__main__":main()
