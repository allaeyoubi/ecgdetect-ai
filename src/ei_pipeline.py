"""Build, train and test an Edge Impulse pipeline ("impulse") through the API.

Track B (rhythm) impulse:
  input   : time series, 10 s window, resampled 100 -> 50 Hz, 500 samples x 12 leads, one window per record
  features: Raw data block (just scaling uV -> mV)
  model   : small 1D CNN (Edge Impulse Keras block, visual mode), int8 profiled

Stages (run in order, each one waits for its Edge Impulse job):
  python src/ei_pipeline.py --track B --stage impulse     # create/overwrite the impulse
  python src/ei_pipeline.py --track B --stage features    # set DSP params + generate features
  python src/ei_pipeline.py --track B --stage train       # train the classifier
  python src/ei_pipeline.py --track B --stage test        # classify the testing set (fold 9) -> outputs/
"""
import argparse
import json
import os
import sys
import time

import edgeimpulse_api as api
import requests

sys.path.insert(0, os.path.dirname(__file__))
from data import ROOT  # noqa: E402
from ei_upload import LEADS, get_api_key  # noqa: E402

HOST = "https://studio.edgeimpulse.com/v1"
IMPULSE_ID = 1

TRACKS = {
    "B": {
        "impulse": {
            "name": "rhythm-10s-raw-cnn",
            "inputBlocks": [{"id": 1, "type": "time-series", "name": "Time series", "title": "Time series data",
                             "windowSizeMs": 10000, "windowIncreaseMs": 10000, "frequencyHz": 50, "padZeros": False}],
            # fresh block ids: id 2 kept stale spectral settings ("unexpected keyword argument 'filter_cutoff'")
            "dspBlocks": [{"id": 5, "type": "raw", "name": "Raw", "title": "Raw data", "axes": LEADS, "input": 1}],
            "learnBlocks": [{"id": 6, "type": "keras", "name": "Classifier", "title": "Classification", "dsp": [5]}],
            "postProcessingBlocks": [],
        },
        "dsp": {5: {"scale-axes": "0.001"}},  # uploaded values are microvolts -> millivolts
        "keras": {
            "mode": "visual",
            "visualLayers": [  # 500 x 12 -> each conv1d layer also halves the length (max-pool)
                {"type": "reshape", "columns": 12},
                {"type": "conv1d", "neurons": 16, "kernelSize": 7, "stack": 1},
                {"type": "conv1d", "neurons": 32, "kernelSize": 7, "stack": 1},
                {"type": "conv1d", "neurons": 64, "kernelSize": 5, "stack": 1},
                {"type": "conv1d", "neurons": 64, "kernelSize": 5, "stack": 1},
                {"type": "flatten"},
                {"type": "dropout", "dropoutRate": 0.3},
            ],
            "trainingCycles": 60,
            "learningRate": 0.001,
            "batchSize": 64,
            "trainTestSplit": 0.2,
            "autoClassWeights": True,
            "profileInt8": True,
        },
    },
}

# Track A (diagnosis): same raw-CNN design, but 100 Hz (wave SHAPE matters: QRS width, ST level)
# and one more conv layer for the longer input (1000 -> 31). 17 combination classes (label powerset);
# p(MI) etc. are recovered by summing every class that contains MI (see src/ei_eval.py).
TRACKS["A"] = {
    "impulse": {
        "name": "diagnosis-10s-raw-cnn",
        "inputBlocks": [{"id": 1, "type": "time-series", "name": "Time series", "title": "Time series data",
                         "windowSizeMs": 10000, "windowIncreaseMs": 10000, "frequencyHz": 100, "padZeros": False}],
        "dspBlocks": [{"id": 5, "type": "raw", "name": "Raw", "title": "Raw data", "axes": LEADS, "input": 1}],
        "learnBlocks": [{"id": 6, "type": "keras", "name": "Classifier", "title": "Classification", "dsp": [5]}],
        "postProcessingBlocks": [],
    },
    "dsp": {5: {"scale-axes": "0.001"}},
    "keras": {
        **TRACKS["B"]["keras"],
        "visualLayers": [  # 1000 x 12 -> 500 -> 250 -> 125 -> 62 -> 31
            {"type": "reshape", "columns": 12},
            {"type": "conv1d", "neurons": 16, "kernelSize": 7, "stack": 1},
            {"type": "conv1d", "neurons": 32, "kernelSize": 7, "stack": 1},
            {"type": "conv1d", "neurons": 64, "kernelSize": 5, "stack": 1},
            {"type": "conv1d", "neurons": 64, "kernelSize": 5, "stack": 1},
            {"type": "conv1d", "neurons": 64, "kernelSize": 3, "stack": 1},
            {"type": "flatten"},
            {"type": "dropout", "dropoutRate": 0.3},
        ],
        "trainingCycles": 40,  # 2x longer input than Track B; keep the job inside the free-plan time limit
    },
}

# Tried first (2026-12-04) and dropped: Spectral Analysis (12 leads) + HR block on lead II.
# Edge Impulse's HRV needs >= 30 s windows (ours are 10 s); spectral + HR features reached only
# macro F1 0.41 even with a local gradient-boosting model (raw-waveform CNN baseline: 0.71).


def client(track):
    cfg = api.Configuration(host=HOST, api_key={"ApiKeyAuthentication": get_api_key(track)})
    c = api.ApiClient(cfg)
    pid = api.ProjectsApi(c).list_projects().projects[0].id
    return c, pid


def wait(c, pid, job_id, what):
    jobs = api.JobsApi(c)
    t0, last = time.time(), 0
    while True:
        st = jobs.get_job_status(pid, job_id).job
        if st.finished:
            ok = st.finished_successful
            print(f"{what}: {'OK' if ok else 'FAILED'} after {time.time() - t0:.0f}s", flush=True)
            if not ok:
                logs = jobs.get_jobs_logs(pid, job_id).stdout
                for line in reversed(logs[:30]):  # API returns newest first
                    print("   ", str(line.data).rstrip())
                sys.exit(1)
            return
        if time.time() - last > 60:
            print(f"{what}: running {time.time() - t0:.0f}s ...", flush=True)
            last = time.time()
        time.sleep(10)


def stage_impulse(c, pid, spec):
    req = api.models.CreateImpulseRequest.from_dict(spec["impulse"])
    r = api.ImpulseApi(c).create_impulse(pid, req, impulse_id=IMPULSE_ID)
    print("impulse:", "OK" if r.success else r.error)


def stage_features(c, pid, spec, only=None):
    dsp = api.DSPApi(c)
    blocks = {k: v for k, v in spec["dsp"].items() if only is None or k == only}
    for dsp_id, params in blocks.items():
        cur = {it.param: it.value for g in dsp.get_dsp_config(pid, dsp_id).config for it in g.items}
        unknown = set(params) - set(cur)
        if unknown:
            sys.exit(f"DSP {dsp_id}: unknown params {unknown}")
        cur.update(params)
        r = dsp.set_dsp_config(pid, dsp_id, api.models.DSPConfigRequest(config=cur))
        print(f"DSP {dsp_id} config:", "OK" if r.success else r.error)
    for dsp_id in blocks:
        req = api.models.GenerateFeaturesRequest(dsp_id=dsp_id, calculate_feature_importance=False,
                                                 skip_feature_explorer=True)
        job = api.JobsApi(c).generate_features_job(pid, req)
        wait(c, pid, job.id, f"features DSP {dsp_id}")


# SDK bug: SetKerasParameterRequest.to_dict() always sends assertGpuUsagePercentage=null, and Edge Impulse
# rejects that field for free accounts ("User cannot set assertGpuUsagePercentage"). Drop null fields.
_orig_keras_to_dict = api.models.SetKerasParameterRequest.to_dict
api.models.SetKerasParameterRequest.to_dict = lambda self: {
    k: v for k, v in _orig_keras_to_dict(self).items() if v is not None}


def raw_get(track, pid, path, **params):
    """GET an API path and return parsed JSON (bypasses SDK models that fail to deserialize)."""
    r = requests.get(f"{HOST}/api/{pid}/{path}", headers={"x-api-key": get_api_key(track)},
                     params=params, timeout=300)
    r.raise_for_status()
    return r.json()


def stage_train(c, pid, spec):
    learn_id = spec["impulse"]["learnBlocks"][0]["id"]
    req = api.models.SetKerasParameterRequest.from_dict(spec["keras"])
    job = api.JobsApi(c).train_keras_job(pid, learn_id, req)
    wait(c, pid, job.id, "training")
    meta = raw_get(args_track, pid, f"training/keras/{learn_id}/metadata")
    out = ROOT / "outputs" / f"ei_track{args_track}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "keras_metadata.json").write_text(json.dumps(meta, indent=1))
    for m in meta.get("modelValidationMetrics", []):
        print(f"validation ({m['type']}): accuracy {m['accuracy']:.4f}, loss {m['loss']:.4f}")


def stage_test(c, pid, spec):
    req = api.models.StartClassifyJobRequest(model_variants=["int8", "float32"])
    job = api.JobsApi(c).start_classify_job(pid, req, impulse_id=IMPULSE_ID)
    wait(c, pid, job.id, "classify testing set")
    out = ROOT / "outputs" / f"ei_track{args_track}"
    out.mkdir(parents=True, exist_ok=True)
    for variant in ["int8", "float32"]:
        res = raw_get(args_track, pid, "classify/all/result", variant=variant, impulseId=IMPULSE_ID)
        (out / f"classify_{variant}.json").write_text(json.dumps(res))
        print(f"saved classify_{variant}.json ({len(res.get('result') or [])} samples)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=list(TRACKS), required=True)
    ap.add_argument("--stage", choices=["impulse", "features", "train", "test"], required=True)
    ap.add_argument("--dsp", type=int, help="features stage: only this DSP block id")
    a = ap.parse_args()
    args_track = a.track
    c, pid = client(a.track)
    if a.stage == "features":
        stage_features(c, pid, TRACKS[a.track], a.dsp)
    else:
        {"impulse": stage_impulse, "train": stage_train, "test": stage_test}[a.stage](c, pid, TRACKS[a.track])
