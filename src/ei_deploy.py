"""Build and download the Edge Impulse Arduino library (int8, EON compiler) for a track.

Usage: python src/ei_deploy.py --track A|B
Output: outputs/ei_deploy/ecg-track-<x>_arduino_int8.zip  (install in Arduino: Sketch > Include Library > Add .ZIP)
"""
import argparse
import os
import sys

import edgeimpulse_api as api
import requests

sys.path.insert(0, os.path.dirname(__file__))
from data import ROOT  # noqa: E402
from ei_pipeline import HOST, IMPULSE_ID, client, wait  # noqa: E402
from ei_upload import get_api_key  # noqa: E402

TARGET, ENGINE, MODEL_TYPE = "arduino", "tflite-eon", "int8"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["A", "B"], required=True)
    a = ap.parse_args()
    c, pid = client(a.track)

    req = api.models.BuildOnDeviceModelRequest(engine=ENGINE, model_type=MODEL_TYPE)
    job = api.JobsApi(c).build_on_device_model_job(pid, TARGET, req, impulse_id=IMPULSE_ID)
    wait(c, pid, job.id, f"build {TARGET} library (track {a.track})")

    r = requests.get(f"{HOST}/api/{pid}/deployment/download", headers={"x-api-key": get_api_key(a.track)},
                     params={"type": TARGET, "modelType": MODEL_TYPE, "engine": ENGINE, "impulseId": IMPULSE_ID},
                     timeout=600)
    r.raise_for_status()
    out = ROOT / "outputs" / "ei_deploy"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"ecg-track-{a.track.lower()}_arduino_int8.zip"
    path.write_bytes(r.content)
    print(f"saved {path} ({len(r.content) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
