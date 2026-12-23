"""Build data/flights.csv + one merged 100 Hz CSV per flight from the public UAV Attack Dataset.

Dataset: Whelan, Sangarapillai, Minawi, Almehmadi, El-Khatib, "UAV Attack Dataset",
IEEE DataPort, 2020, doi:10.21227/00dg-0d12. Licence: CC BY 4.0.

    python build_whelan_dataset.py <extracted UAVAttackData dir> <out dir> <training_pipeline dir>

Labelling (the dataset ships labels only for the two live attack flights):
  * live spoofing / jamming: the authors' own `label` column in Processed/*-merged-gps-only.csv;
    rows at or after the first 'malicious' timestamp are labelled 1 (one contiguous block each).
  * SITL spoofing: a row is labelled 1 when the reported GPS position is more than 20 m from
    the simulator's ground-truth position (vehicle_global_position_groundtruth).
  * normal flights: all 0.
Not used: Ping DoS flights (no attack timing given), PX4-H480 spoofing and PX4-QUAD-HITL
flights (sensor_combined / GPS / attitude topics missing from the archive).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

src, out, pipe = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, pipe)
import prepare_ulog  # noqa: E402

os.makedirs(out, exist_ok=True)
LIVE = os.path.join(src, "Live GPS Spoofing and Jamming")
SIM = os.path.join(src, "Simulated - OTU Survey")
EXTRA = ["vehicle_global_position_groundtruth"]


def load_topics(folder, extra=()):
    topics = prepare_ulog.read_csv_dir(folder)
    for t in extra:
        hits = sorted(glob.glob(os.path.join(folder, f"*_{t}_0.csv")))
        if hits:
            topics[t] = pd.read_csv(hits[0])
    return topics


rows = []


def save(df, fid, attack, source, note):
    df.to_csv(os.path.join(out, f"{fid}.csv"), index=False)
    rows.append({"file": f"{fid}.csv", "flight_id": fid, "attack_type": attack, "source": source,
                 "rows": len(df), "attack_rows": int(df["label"].sum()), "labelling": note})
    print(f"{fid}: {len(df)} rows, {int(df['label'].sum())} attack rows")


# ---- live flights (Holybro S500 + Pixhawk 4, HackRF)
for sub, fid, attack in (("Benign Flight", "live_normal", "normal"),
                         ("GPS Spoofing", "live_gps_spoof", "gps_spoof"),
                         ("GPS Jamming", "live_gps_jam", "gps_jam")):
    folder = os.path.join(LIVE, sub)
    df = prepare_ulog.merge(load_topics(folder), 100.0)
    df["label"] = 0
    note = "all benign"
    if attack != "normal":
        proc = pd.read_csv(glob.glob(os.path.join(folder, "Processed", "*.csv"))[0])
        t_start = proc.loc[proc["label"] == "malicious", "timestamp"].min()
        df["label"] = (df["timestamp_us"] >= t_start).astype(int)
        note = f"authors' label: malicious from timestamp {t_start} us to end"
    save(df, fid, attack, "hardware", note)

# ---- SITL flights
for af in sorted(os.listdir(SIM)):
    for sub, attack in (("Normal", "normal"), ("GPS Spoofing", "gps_spoof")):
        folder = os.path.join(SIM, af, sub)
        if not os.path.isdir(folder):
            continue
        fid = f"{af.lower().replace('px4-', '').replace('-', '_')}_{'normal' if attack == 'normal' else 'gps_spoof'}"
        try:
            topics = load_topics(folder, EXTRA)
            df = prepare_ulog.merge({k: v for k, v in topics.items() if k not in EXTRA}, 100.0)
        except Exception as e:  # noqa: BLE001
            print(f"skip {af}/{sub}: {e}")
            continue
        df["label"] = 0
        note = "all benign"
        if attack != "normal":
            if "vehicle_global_position_groundtruth" not in topics:
                print(f"skip {af}/{sub}: no ground truth to label the attack")
                continue
            gt = topics["vehicle_global_position_groundtruth"][["timestamp", "lat", "lon"]].sort_values("timestamp")
            m = pd.merge_asof(df[["timestamp_us"]].rename(columns={"timestamp_us": "timestamp"}), gt,
                              on="timestamp", direction="backward")
            err = np.hypot((df["lat"].to_numpy() - m["lat"].to_numpy()) * 111320,
                           (df["lon"].to_numpy() - m["lon"].to_numpy()) * 111320 * np.cos(np.radians(m["lat"].to_numpy())))
            df["label"] = (np.nan_to_num(err) > 20).astype(int)
            note = "GPS vs simulator ground truth > 20 m"
        save(df, fid, attack, "sitl", note)

man = pd.DataFrame(rows)
man.to_csv(os.path.join(out, "flights.csv"), index=False)
print(man.to_string())
