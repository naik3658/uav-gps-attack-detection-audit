"""Download selected public PX4 Flight Review logs, convert to compact 100 Hz npz, delete the .ulg."""
import json, os, sys, subprocess, traceback, concurrent.futures as cf
import numpy as np, pandas as pd
sys.path.insert(0, '/mnt/project-files/Machine_Learning/training_pipeline')
import prepare_ulog as pu
pu.ALIASES['lat'].insert(1,('vehicle_gps_position','latitude_deg'))
pu.ALIASES['lon'].insert(1,('vehicle_gps_position','longitude_deg'))
from pyulog import ULog
OUT = '/tmp/w/fr/npz'; TMP = '/tmp/w/fr/ulg'
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
KEEP = ["accel_x","accel_y","accel_z","gyro_x","gyro_y","gyro_z","lat","lon","vel_n_m_s","vel_e_m_s","vel_d_m_s",
        "eph","epv","satellites_used","fix_type","vx","vy","roll","pitch","yaw"]
EXTRA = {"vz":["vehicle_local_position__vz"],"x":["vehicle_local_position__x"],"y":["vehicle_local_position__y"],
         "ref_lat":["vehicle_local_position__ref_lat"],"ref_lon":["vehicle_local_position__ref_lon"],
         "xy_valid":["vehicle_local_position__xy_valid"]}
def convert(path):
    ulog = ULog(path, message_name_filter_list=pu.TOPICS)
    topics = {d.name: pd.DataFrame(d.data) for d in ulog.data_list if d.multi_id == 0}
    if 'vehicle_gps_position' in topics and 'sensor_gps' in topics: topics.pop('sensor_gps')
    for t in topics.values(): t['timestamp'] = t['timestamp'].astype(np.int64)
    df = pu.merge(topics, 100.0)
    out = {k: df[k].to_numpy(np.float32) for k in KEEP}
    for k, cands in EXTRA.items():
        for c in cands:
            c2 = c.replace('[','_').replace(']','')
            if c2 in df: out[k] = df[c2].to_numpy(np.float64 if 'ref' in k else np.float32); break
    out['timestamp_us'] = df['timestamp_us'].to_numpy(np.int64)
    return out
def job(x):
    lid = x['log_id']; dst = f"{OUT}/{lid}.npz"
    if os.path.exists(dst) or os.path.exists(dst+'.fail'): return lid, 'skip'
    ulg = f"{TMP}/{lid}.ulg"
    try:
        r = subprocess.run(['curl','-sL','--max-filesize','120000000','-m','300','-o',ulg,x['download_url']],capture_output=True)
        if r.returncode != 0 or not os.path.exists(ulg): raise RuntimeError(f'curl {r.returncode}')
        np.savez_compressed(dst, **convert(ulg))
        return lid, 'ok'
    except Exception as e:
        open(dst+'.fail','w').write(repr(e)); return lid, 'fail '+repr(e)[:80]
    finally:
        if os.path.exists(ulg): os.remove(ulg)
sel = json.load(open('/tmp/w/fr/selection.json'))
items = [dict(x, group='hardware') for x in sel['hardware']] + [dict(x, group='sitl') for x in sel['sitl']]
with cf.ThreadPoolExecutor(6) as ex:
    for i, (lid, st) in enumerate(ex.map(job, items)):
        print(i, lid, st, flush=True)
