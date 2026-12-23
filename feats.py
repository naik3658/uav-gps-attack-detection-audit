"""Feature sets for the re-evaluation study.

RAW20 : the 20 telemetry features used in the original manuscript (absolute lat/lon, yaw, raw IMU ...)
DISP20: RAW20 with lat/lon replaced by north/east displacement (m) from the first GPS sample
PCR   : proposed location-free physical-consistency representation (13 features)
        - kinematic residuals: GPS velocity minus EKF velocity (N, E, D), GPS position minus
          EKF position in the EKF's own local frame (N, E)
        - receiver quality relative to the flight's own first 30 s after 3D fix: log(eph/eph0), log(epv/epv0),
          satellites_used - sats0, loss of 3D fix
        - motion context: GPS ground speed, |specific force| - g, |gyro|, tilt angle
PCR_KIN: PCR without the four receiver-quality features (9 features)
"""
import numpy as np

RAW20 = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z", "lat", "lon", "vel_n_m_s", "vel_e_m_s",
         "vel_d_m_s", "eph", "epv", "vx", "vy", "roll", "pitch", "yaw", "satellites_used", "fix_type"]
RECV = ["eph", "epv", "satellites_used", "fix_type"]
RECV_REL = ["eph_rel", "epv_rel", "sats_rel", "fix_drop"]
KIN = ["r_vn", "r_ve", "r_vd", "r_pn", "r_pe", "gps_speed", "spec_force", "gyro_norm", "tilt"]
PCR = KIN + RECV_REL
BASELINE_ROWS = 3000  # first 30 s after the first 3D fix: per-flight reference for receiver quality
R_EARTH = 6378137.0


def ne_from(lat, lon, lat0, lon0):
    n = np.radians(lat - lat0) * R_EARTH
    e = np.radians(lon - lon0) * R_EARTH * np.cos(np.radians(lat0))
    return n, e


def build(cols: dict) -> dict:
    """cols: dict of 1-D arrays (merged 100 Hz flight). Returns dict with all derived columns."""
    out = dict(cols)
    lat, lon = np.asarray(cols["lat"], float), np.asarray(cols["lon"], float)
    n0, e0 = ne_from(lat, lon, lat[0], lon[0])
    out["disp_n"], out["disp_e"] = n0, e0
    vz = np.asarray(cols.get("vz", np.zeros_like(lat)), float)
    out["r_vn"] = np.asarray(cols["vel_n_m_s"], float) - np.asarray(cols["vx"], float)
    out["r_ve"] = np.asarray(cols["vel_e_m_s"], float) - np.asarray(cols["vy"], float)
    out["r_vd"] = np.asarray(cols["vel_d_m_s"], float) - vz
    if "ref_lat" in cols and "x" in cols and np.isfinite(cols["ref_lat"]).any():
        rl = np.asarray(cols["ref_lat"], float); ro = np.asarray(cols["ref_lon"], float)
        gn, ge = ne_from(lat, lon, rl, ro)
        out["r_pn"] = gn - np.asarray(cols["x"], float)
        out["r_pe"] = ge - np.asarray(cols["y"], float)
    else:
        out["r_pn"] = np.zeros_like(lat); out["r_pe"] = np.zeros_like(lat)
    # clip position residual: a spoofer can move GPS by many km; keep it on a log scale
    for k in ("r_pn", "r_pe"):
        v = np.nan_to_num(out[k]); out[k] = np.sign(v) * np.log1p(np.abs(v))
    out["gps_speed"] = np.hypot(cols["vel_n_m_s"], cols["vel_e_m_s"])
    a = np.stack([cols["accel_x"], cols["accel_y"], cols["accel_z"]], 1).astype(float)
    out["spec_force"] = np.linalg.norm(a, axis=1) - 9.80665
    g = np.stack([cols["gyro_x"], cols["gyro_y"], cols["gyro_z"]], 1).astype(float)
    out["gyro_norm"] = np.linalg.norm(g, axis=1)
    b = slice(0, BASELINE_ROWS)
    for src, dst in (("eph", "eph_rel"), ("epv", "epv_rel")):
        v = np.asarray(cols[src], float); ref = max(np.nanmedian(v[b]), 0.1)
        out[dst] = np.log(np.maximum(v, 0.01) / ref)
    s = np.asarray(cols["satellites_used"], float)
    out["sats_rel"] = s - np.nanmedian(s[b])
    out["fix_drop"] = np.clip(3 - np.asarray(cols["fix_type"], float), 0, 3)
    out["tilt"] = np.arccos(np.clip(np.cos(cols["roll"]) * np.cos(cols["pitch"]), -1, 1))
    return out


FEATURE_SETS = {
    "RAW20": RAW20,
    "DISP20": [("disp_n" if f == "lat" else "disp_e" if f == "lon" else f) for f in RAW20],
    "PCR": PCR,
    "PCR_KIN": KIN,
    "RESID": KIN[:5] + RECV_REL,
}


def matrix(d: dict, names) -> np.ndarray:
    x = np.stack([np.asarray(d[n], np.float64) for n in names], 1)
    x = np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
    return x.astype(np.float32)
