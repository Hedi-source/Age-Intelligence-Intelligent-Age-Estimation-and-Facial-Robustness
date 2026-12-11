"""Frozen robustness inputs, failure-aware paired summaries and guards."""
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
from evaluate_agedb_robustness import CONDITIONS, choose_validation_images
from evaluate_mivolo_validation import ROOT, fixed_data
from prepare_mivolo_pilot import digest

OLD = ROOT / "artifacts/agedb_robustness"
PINNED = {
 "original":"2aa7a25c76522def87e453d20cd485d5c63c4b2b34c7558032c6a5e605762c2f",
 "dark_gamma_1p8":"e29d8e0a50e375ed6170dccab45f72a47e61de861ccac4420f5ef922c6dcd510",
 "bright_gamma_0p55":"bec63e173d2bac1f58eafed2a8ff14cf585c87c6182e101030e9bbae29f1460b",
 "low_resolution_64px":"f59bc34c60d67443415b47bafe592b0d32241beed1ea9f1735f21da2bc68368a",
 "low_resolution_32px":"1e7ea571bee952f74b5ee97cc397a6965b1033133abbc7e425548587d139cc94",
 "gaussian_blur_sigma2":"3cd5cc283c4ad4b2d1361b9f6d01098c617f2c424303741a38effed120060c12",
 "eye_band_occlusion":"13076e66f4cfa6a7976915a0c86be82ac6eaa68ad06ec476514b98e369d08e4d",
 "lower_face_occlusion":"17c63044d7f355d7fe6a1068ee5d3918ab9e4a0b2dca2f0b4fbb28e277cba315",
 "roll_plus15deg":"0fdf46c768a33037863af3f1a36f7ee6981592e8d3df069af84c90b63854da23",
 "roll_minus15deg":"e2757114c1d8f8cd92cfc126ebb777e5bbba33fde1d03e8ad7d3a33838de74d3",
}
PROTOCOL = {"version":"mivolo-robustness-v1", "identities":115, "conditions":list(CONDITIONS),
 "mean_corrupted_mae_regression_max":1., "individual_condition_regression_max":2.,
 "status_equality_required":True, "bootstrap_seed":2026, "bootstrap_draws":5000,
 "seconds_budget":3600, "rss_gib":6, "model_promotion":False, "calibration":False}


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def inputs():
    study,all_rows,full_reference=fixed_data()
    selected,sha=choose_validation_images(ROOT/"artifacts/seed_comparison/coral_seed_43/agedb_validation_predictions.csv")
    if sha != "c5286079b57d10181d0d95603f677a7dd8b1bb80ca5f4ddf958f9c1a5934f16e":raise ValueError("Selection source changed")
    selection=OLD/"selection_manifest.csv"
    if digest(selection)!="34bd9548c4f6f220489053b21653acf92ca08617ac5f06e24d85786e29599568":raise ValueError("Selection changed")
    historical={r["filename"]:r for r in read_csv(selection)}
    frozen={r["filename"]:r for r in all_rows}
    for row in selected:
        prior=historical[row["filename"]];source=frozen[row["filename"]]
        if any(row[k]!=prior[k] for k in ("subject_id","selection_key")) or source["source_sha256"]!=prior["image_sha256"]:raise ValueError("Selection/image mismatch")
        row["source_sha256"]=source["source_sha256"]
    references={}
    for condition in CONDITIONS:
        path=OLD/f"predictions_{condition}.csv"
        if digest(path)!=PINNED[condition]:raise ValueError("Historical predictions changed")
        table={r["filename"]:r for r in read_csv(path)}
        if len(table)!=115 or set(table)!=set(historical):raise ValueError("Reference selection mismatch")
        for row in selected:
            ref=table[row["filename"]]
            if ref["subject_id"]!=row["subject_id"] or float(ref["age"])!=row["age"]:raise ValueError("Reference label mismatch")
        references[condition]=table
    clean_path=ROOT/"artifacts/mivolo_validation_v1/predictions.csv"
    clean={r["filename"]:r for r in read_csv(clean_path)}
    if len(clean)!=3406 or len({r["subject_id"] for r in clean.values()})!=115:raise ValueError("Clean candidate table incomplete")
    clean_result=json.loads((ROOT/"artifacts/mivolo_validation_v1/comparison.json").read_text())
    if digest(ROOT/"artifacts/mivolo_validation_v1/comparison.json")!="93dea70c6906593d31fb2d6c0388ee6b6270a66f3b578b4fc8a5582ec021f193":raise ValueError("Verified clean comparison changed")
    if clean_result["decision"]!="passes_clean_gate_requires_review_and_robustness":raise ValueError("Clean gate not passed")
    full_reference={r["filename"]:r for r in full_reference}
    for row in selected:
        full=full_reference[row["filename"]];old=references["original"][row["filename"]];candidate=clean[row["filename"]]
        if any(candidate[k]!=row[k] for k in ("filename","subject_id")) or float(candidate["age"])!=row["age"]:raise ValueError("Clean candidate pairing changed")
        if full["status"]!=old["status"]:raise ValueError("Historical clean detector mismatch")
        if old["status"]=="prediction_ready" and abs(float(full["expected_age"])-float(old["expected_age"]))>=1e-4:raise ValueError("Historical clean point-age mismatch")
    return study,selected,references,clean


def contract():
    from evaluate_mivolo_validation import contract as current_clean_contract
    current=current_clean_contract()
    prior=json.loads((ROOT/"artifacts/mivolo_validation_v1/protocol_lock.json").read_text())
    if current!=prior:raise ValueError("Completed clean-validation contract changed")
    files=["scripts/evaluate_mivolo_robustness.py","scripts/mivolo_robustness_support.py",
           "scripts/evaluate_agedb_robustness.py","scripts/mivolo_validation_support.py"]
    return {"protocol":PROTOCOL,"clean_contract":current,"sources":{p:digest(ROOT/p) for p in files},
            "reference_predictions":PINNED,"clean_candidate_sha256":digest(ROOT/"artifacts/mivolo_validation_v1/predictions.csv"),
            "clean_comparison_sha256":digest(ROOT/"artifacts/mivolo_validation_v1/comparison.json")}


def summarize(reference,candidate):
    if set(reference)!=set(CONDITIONS) or set(candidate)!=set(CONDITIONS):raise ValueError("Ten conditions required")
    original=reference["original"];coriginal=candidate["original"]
    results={};deltas=[];statuses_equal=True
    for condition in CONDITIONS:
        a,b=reference[condition],candidate[condition]
        if len(a)!=115 or set(a)!=set(b) or len({r["subject_id"] for r in a.values()})!=115:raise ValueError("115 fixed identities required")
        pairs=[];rshift=[];cshift=[];mismatches=0
        for name,x in a.items():
            y=b[name]
            if x["subject_id"]!=y["subject_id"] or float(x["age"])!=float(y["age"]):raise ValueError("Pairing mismatch")
            mismatches+=x["status"]!=y["status"]
            if y["status"]=="prediction_ready" and not np.isfinite(float(y["point_age"])):raise ValueError("Nonfinite success")
            if x["status"]==y["status"]=="prediction_ready":
                pairs.append((abs(float(x["expected_age"])-float(x["age"])),abs(float(y["point_age"])-float(y["age"]))))
                if original[name]["status"]==coriginal[name]["status"]=="prediction_ready":
                    rshift.append(float(x["expected_age"])-float(original[name]["expected_age"]))
                    cshift.append(float(y["point_age"])-float(coriginal[name]["point_age"]))
        statuses_equal &= mismatches==0
        entry={"inputs":115,"reference_status_counts":dict(Counter(r["status"] for r in a.values())),
          "candidate_status_counts":dict(Counter(r["status"] for r in b.values())),"status_mismatches":mismatches,
          "paired_identities":len(pairs),"reference_success_rate":sum(r["status"]=="prediction_ready" for r in a.values())/115,
          "candidate_success_rate":sum(r["status"]=="prediction_ready" for r in b.values())/115,
          "reference_mae":None,"candidate_mae":None,"candidate_minus_reference_mae":None}
        if pairs:
            arr=np.asarray(pairs);delta=arr[:,1]-arr[:,0];rng=np.random.default_rng(2026)
            ci=np.quantile(delta[rng.integers(0,len(delta),size=(5000,len(delta)))].mean(axis=1),[.025,.975]).tolist()
            entry.update(reference_mae=float(arr[:,0].mean()),candidate_mae=float(arr[:,1].mean()),
                         candidate_minus_reference_mae=float(delta.mean()),paired_identity_bootstrap_ci=ci)
            if condition!="original":deltas.append(float(delta.mean()))
        for prefix,shifts in [("reference",rshift),("candidate",cshift)]:
            entry[prefix+"_original_to_condition_shift"]={"pairs":len(shifts),"signed_mean":float(np.mean(shifts)) if shifts else None,
                "mean_absolute":float(np.mean(np.abs(shifts))) if shifts else None,"p90_absolute":float(np.quantile(np.abs(shifts),.9)) if shifts else None}
        results[condition]=entry
    checks={"all_statuses_identical":bool(statuses_equal),"nine_conditions_have_pairs":len(deltas)==9,
      "mean_regression_at_most_one":len(deltas)==9 and np.mean(deltas)<=1,
      "each_regression_at_most_two":len(deltas)==9 and max(deltas)<=2}
    checks={k:bool(v) for k,v in checks.items()}
    return {"conditions":results,"mean_corrupted_mae_difference":float(np.mean(deltas)) if len(deltas)==9 else None,
      "checks":checks,"decision":"passes_robustness_gate_requires_user_review" if all(checks.values()) else "does_not_pass_robustness_gate",
      "model_replacement_authorized":False,"independent_evaluation":False,"calibration_applied":False}
