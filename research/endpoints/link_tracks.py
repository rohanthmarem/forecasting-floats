import sys
import numpy as np
import pandas as pd

competition_path, archive_path = sys.argv[1], sys.argv[2]
cutoff = pd.Timestamp("2021-12-02T17:00:00Z")
window_end = pd.Timestamp("2021-12-02T23:00:00Z")
overlap_start = pd.Timestamp("2021-11-02T17:00:00Z")

competition = pd.read_csv(competition_path, parse_dates=["timestamp"])
archive = pd.read_csv(archive_path)
archive["time"] = pd.to_datetime(archive["time"], utc=True)

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))

archive_overlap = archive[(archive.time >= overlap_start) & (archive.time < cutoff)]
rows = []
for spotter_id, track in competition.groupby("spotterId"):
    track = track.sort_values("timestamp")
    seconds = track.timestamp.dt.as_unit("s").astype("int64").to_numpy()
    best = None
    for trajectory_id, candidate in archive_overlap.groupby("trajectory_id"):
        candidate_seconds = candidate.time.dt.as_unit("s").astype("int64").to_numpy()
        inside = (candidate_seconds >= seconds.min()) & (candidate_seconds <= seconds.max())
        if inside.sum() < 24:
            continue
        lat = np.interp(candidate_seconds[inside], seconds, track.latitude.to_numpy())
        lon = np.interp(candidate_seconds[inside], seconds, track.longitude.to_numpy())
        distance = haversine_km(lat, lon, candidate.lat.to_numpy()[inside], candidate.lon.to_numpy()[inside])
        score = (np.median(distance), int(inside.sum()), float(np.percentile(distance, 95)), trajectory_id)
        if best is None or score[0] < best[0]:
            best = score
    record = {"spotterId": spotter_id, "competition_last_report": track.timestamp.max()}
    if best is not None:
        median_km, n_overlap, p95_km, trajectory_id = best
        after = archive[(archive.trajectory_id == trajectory_id) & (archive.time >= cutoff) & (archive.time <= window_end)]
        whole = archive[archive.trajectory_id == trajectory_id]
        record.update(
            archive_trajectory_id=trajectory_id,
            overlap_hours=n_overlap,
            median_km=round(median_km, 3),
            p95_km=round(p95_km, 3),
            archive_track_start=whole.time.min(),
            archive_track_end=whole.time.max(),
            first_archive_time_at_or_after_1700Z=after.time.min() if len(after) else pd.NaT,
            archive_hours_1700_2300Z=len(after),
        )
    rows.append(record)
result = pd.DataFrame(rows)
result.to_csv(sys.argv[3], index=False)
print(result.drop(columns=[]).to_string())
