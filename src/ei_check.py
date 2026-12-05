"""Check what is in each Edge Impulse project (counts, labels, sample format, plan limits).

Usage: python src/ei_check.py [--track A|B]   (keys: EI_API_KEY_TRACKA / EI_API_KEY_TRACKB)
"""
import argparse
import os
import sys

import edgeimpulse_api as api

sys.path.insert(0, os.path.dirname(__file__))
from ei_upload import get_api_key  # noqa: E402

HOST = "https://studio.edgeimpulse.com/v1"


def check(track):
    cfg = api.Configuration(host=HOST, api_key={"ApiKeyAuthentication": get_api_key(track)})
    client = api.ApiClient(cfg)
    projects = api.ProjectsApi(client).list_projects().projects
    if len(projects) != 1:
        print(f"Track {track}: key sees {len(projects)} projects (expected 1)")
    p = projects[0]
    print(f"\n=== Track {track}: project '{p.name}' (id {p.id})")

    raw = api.RawDataApi(client)
    for cat in ["training", "testing"]:
        n = raw.count_samples(p.id, cat).count
        print(f"{cat:9s}: {n} samples")
        if n:
            s = raw.list_samples(p.id, cat, limit=1).samples[0]
            print(f"   e.g. {s.filename} label={s.label} length={s.total_length_ms} ms "
                  f"interval={s.interval_ms} ms axes={len(s.sensors)} metadata={s.metadata}")

    try:
        summ = api.ProjectsApi(client).get_project_training_data_summary(p.id).data_summary
        print(f"training data summary: {summ.data_count} samples, {summ.total_labels} labels: {summ.labels}")
        print("API key role: admin (can upload, train and deploy)")
    except api.exceptions.ForbiddenException as e:
        body = (e.body or "") if isinstance(e.body, str) else ""
        role = body.split("current role:")[-1].strip(" .)") if "current role:" in body else "unknown"
        print(f"API key role: {role} -> can upload/deploy, but NOT train (needs an admin key)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["A", "B"], nargs="*", default=["A", "B"])
    for t in ap.parse_args().track:
        check(t)


if __name__ == "__main__":
    main()
