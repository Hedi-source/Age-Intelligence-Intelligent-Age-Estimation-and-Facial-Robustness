"""APPA-REAL official validation only: fixed inputs and image-level metrics."""
import csv
import importlib.metadata
import json
from collections import Counter
from pathlib import Path
import numpy as np
from prepare_mivolo_pilot import BASE, EXPECTED_V2_SHA256, digest
from mivolo_validation_support import ROOT, band

MANIFEST=ROOT/"work/appa_real/validation_only_manifest.csv"
REFERENCE=ROOT/"artifacts/appa_real_validation_full_image/original_full_image.csv"
PINS={"manifest":"112ae1b815b0e01cb8a51d6341360da1d4374ee4b5931cef6f3ce25dd2ea3857",
      "reference":"efd4b849c8c3726cdab9d91fb92004492c2c6a500be09056343ad3c30280ccc1",
      "official_labels":"f510b51ae2c963c9b10a78d6344519585dfec95f6f560feaddd73e61749ced21"}
PROTOCOL={"version":"mivolo-appa-validation-v1","images":1500,"primary":"real_age_paired_image_mae",
 "secondary":"apparent_age_paired_image_mae_never_used_for_decision","bootstrap_seed":2026,"bootstrap_draws":5000,
 "minimum_real_age_gain":.25,"maximum_band_regression":1.,"band_minimum_images":50,
 "statuses_must_match":True,"age_clipping":False,"seconds_budget":5400,"rss_gib":6,
 "identity_disjoint_claim":False,"independent_evaluation":False,"model_promotion":False,"calibration":False}


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as file:return list(csv.DictReader(file))


def align(rows,reference,official,count=1500):
    if len(rows)!=count or len(reference)!=count or len(official)!=count:raise ValueError("Unexpected validation count")
    for table,key in [(rows,"file_name"),(reference,"filename"),(official,"file_name")]:
        names=[r[key] for r in table]
        if len(set(names))!=count or any(Path(n).is_absolute() or Path(n).name!=n or ".." in Path(n).parts for n in names):raise ValueError("Duplicate/unsafe validation filename")
    refs={r["filename"]:r for r in reference};labels={r["file_name"]:r for r in official}
    if set(refs)!=set(labels) or set(refs)!={r["file_name"] for r in rows}:raise ValueError("Different validation images")
    result=[]
    for row in rows:
        ref=refs[row["file_name"]];label=labels[row["file_name"]]
        real=float(row["real_age"]);apparent=float(row["apparent_age_avg"])
        if not np.isfinite([real,apparent]).all() or not 0<=real<=120 or not 0<=apparent<=120:raise ValueError("Invalid age")
        if real!=float(label["real_age"]) or real!=float(ref["age"]) or apparent!=float(label["apparent_age_avg"]):raise ValueError("Real/apparent label mismatch")
        if ref["status"] not in {"prediction_ready","no_face_detected"}:raise ValueError("Unexpected reference status")
        if ref["status"]=="prediction_ready" and not np.isfinite(float(ref["expected_age"])):raise ValueError("Nonfinite reference")
        result.append({"filename":row["file_name"],"real_age":real,"apparent_age":apparent,"source_sha256":row["original_sha256"],"reference":ref})
    return result


def inputs(root):
    root=root.resolve()
    if digest(MANIFEST)!=PINS["manifest"] or digest(REFERENCE)!=PINS["reference"] or digest(root/"gt_avg_valid.csv")!=PINS["official_labels"]:raise ValueError("Frozen validation files changed")
    return align(read_csv(MANIFEST),read_csv(REFERENCE),read_csv(root/"gt_avg_valid.csv"))


def contract():
    from run_mivolo_pilot import verify_downloads
    verify_downloads()
    if digest(BASE/"weights/v2/model.safetensors")!=EXPECTED_V2_SHA256:raise ValueError("Wrong MiVOLO weights")
    metadata=ROOT/"artifacts/appa_real_validation_full_image/appa_real_validation_robustness.json"
    saved=json.loads(metadata.read_text());deployment=json.loads((ROOT/"config/reference_deployment.json").read_text())
    if saved["model_sha256"]!=deployment["model_sha256"] or saved["detector_model_sha256"]!=deployment["detector_model_sha256"]:raise ValueError("Reference provenance mismatch")
    if saved["crop_margin_ratio"]!=0 or saved["detector_score_threshold"]!=.6:raise ValueError("Different reference preprocessing")
    if digest(ROOT/"artifacts/seed_comparison/coral_seed_43/best_model.keras")!=deployment["model_sha256"] or digest(ROOT/"artifacts/models/face_detection_yunet_2023mar.onnx")!=deployment["detector_model_sha256"]:raise ValueError("Reference model/detector changed")
    files=["scripts/evaluate_mivolo_appa.py","scripts/mivolo_appa_support.py","scripts/mivolo_validation_support.py",
           "scripts/prepare_mivolo_pilot.py","scripts/run_mivolo_pilot.py","src/age_intelligence/inference/face_detection.py"]
    return {"protocol":PROTOCOL,"inputs":PINS,"sources":{p:digest(ROOT/p) for p in files},"reference_metadata_sha256":digest(metadata),
     "downloads_sha256":digest(BASE/"downloads.json"),"environment":{p:importlib.metadata.version(p) for p in ["torch","torchvision","timm","numpy","Pillow","opencv-python-headless","safetensors"]}}


def compare(rows,predictions):
    if len(rows)!=len(predictions):raise ValueError("Missing prediction records")
    paired=[];mismatch=0
    for row,pred in zip(rows,predictions):
        if any(row[k]!=pred[k] for k in ("filename","real_age","apparent_age","source_sha256")):raise ValueError("Prediction/target mismatch")
        if pred["status"] not in {"prediction_ready","no_face_detected","prediction_failed"}:raise ValueError("Invalid candidate status")
        if pred["status"]=="prediction_ready" and not np.isfinite(float(pred["point_age"])):raise ValueError("Nonfinite candidate age")
        mismatch+=pred["status"]!=row["reference"]["status"]
        if pred["status"]==row["reference"]["status"]=="prediction_ready":paired.append((row,pred))
    result={"inputs":len(rows),"paired_images":len(paired),"status_mismatches":mismatch,
      "reference_status_counts":dict(Counter(r["reference"]["status"] for r in rows)),
      "candidate_status_counts":dict(Counter(r["status"] for r in predictions)),
      "reference_success_rate":sum(r["reference"]["status"]=="prediction_ready" for r in rows)/len(rows),
      "candidate_success_rate":sum(r["status"]=="prediction_ready" for r in predictions)/len(rows),
      "identity_metrics_available":False,"independent_evaluation":False,"model_replacement_authorized":False}
    if not paired:return {**result,"decision":"ineligible_no_paired_predictions"}
    metrics={}
    for target in ["real_age","apparent_age"]:
        errors=np.asarray([(abs(float(r["reference"]["expected_age"])-r[target]),abs(p["point_age"]-r[target])) for r,p in paired])
        delta=errors[:,1]-errors[:,0];rng=np.random.default_rng(PROTOCOL["bootstrap_seed"])
        draws=rng.integers(0,len(delta),size=(PROTOCOL["bootstrap_draws"],len(delta)))
        metrics[target]={"reference_image_mae":float(errors[:,0].mean()),"candidate_image_mae":float(errors[:,1].mean()),
         "difference":float(delta.mean()),"paired_image_bootstrap_ci":np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist()}
    groups={}
    for name in ["0-12","13-19","20-39","40-59","60+"]:
        eligible=[(r,p) for r,p in zip(rows,predictions) if band(r["real_age"])==name]
        pairs=[(r,p) for r,p in paired if band(r["real_age"])==name]
        group={"inputs":len(eligible),"paired_images":len(pairs),"reference_successes":sum(r["reference"]["status"]=="prediction_ready" for r,p in eligible),
               "candidate_successes":sum(p["status"]=="prediction_ready" for r,p in eligible),"guard_supported":len(pairs)>=PROTOCOL["band_minimum_images"]}
        if pairs:
            e=np.asarray([(abs(float(r["reference"]["expected_age"])-r["real_age"]),abs(p["point_age"]-r["real_age"])) for r,p in pairs])
            group.update(reference_real_age_mae=float(e[:,0].mean()),candidate_real_age_mae=float(e[:,1].mean()),difference=float((e[:,1]-e[:,0]).mean()))
        groups[name]=group
    primary=metrics["real_age"]
    checks={"prediction_statuses_identical":mismatch==0,"real_age_gain_at_least_0p25":primary["difference"]<=-PROTOCOL["minimum_real_age_gain"],
       "descriptive_image_ci_upper_below_zero":primary["paired_image_bootstrap_ci"][1]<0,
       "supported_real_age_band_regression_at_most_one":all(g["difference"]<=PROTOCOL["maximum_band_regression"] for g in groups.values() if g["guard_supported"])}
    return {**result,"primary_real_age":metrics["real_age"],"secondary_apparent_age":metrics["apparent_age"],"by_real_age_band":groups,
     "checks":checks,"decision":"supports_candidate_on_appa_validation_requires_review" if all(checks.values()) else "does_not_pass_predeclared_appa_support_gate",
     "bootstrap_limitation":"image-level descriptive interval; unknown repeated identities may violate independence"}
