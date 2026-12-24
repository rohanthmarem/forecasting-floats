import sys
import numpy as np
import pandas as pd

competition = pd.read_csv(sys.argv[1], parse_dates=["timestamp"])
archive = pd.read_csv(sys.argv[2])
archive["time"] = pd.to_datetime(archive["time"], utc=True)
linkage = pd.read_csv(sys.argv[3])
linked = linkage[(linkage.median_km < 0.01) & (linkage.overlap_hours >= 24)]
print("linked spotters", len(linked), "unique trajectories", linked.archive_trajectory_id.nunique())
print("duplicate trajectory links", linked.archive_trajectory_id[linked.archive_trajectory_id.duplicated()].tolist())
bridged, gaps_seen, max_error_m = 0, 0, 0.0
for _, row in linked.iterrows():
    track = competition[competition.spotterId == row.spotterId].sort_values("timestamp")
    times = track.timestamp.dt.tz_localize(None).to_numpy()
    candidate = archive[archive.trajectory_id == row.archive_trajectory_id]
    for start, end in zip(times[:-1], times[1:]):
        if end - start > np.timedelta64(3, "h"):
            gaps_seen += 1
            inside = candidate[(candidate.time > pd.Timestamp(start).tz_localize("UTC") + pd.Timedelta(hours=1)) & (candidate.time < pd.Timestamp(end).tz_localize("UTC") - pd.Timedelta(hours=1))]
            bridged += len(inside) > 0
    seconds = track.timestamp.dt.as_unit("s").astype("int64").to_numpy()
    window = candidate[(candidate.time >= track.timestamp.min()) & (candidate.time <= track.timestamp.max())]
    cs = window.time.dt.as_unit("s").astype("int64").to_numpy()
    dlat = np.interp(cs, seconds, track.latitude.to_numpy()) - window.lat.to_numpy()
    dlon = np.interp(cs, seconds, track.longitude.to_numpy()) - window.lon.to_numpy()
    max_error_m = max(max_error_m, float(np.max(np.hypot(dlat, dlon)) * 111000) if len(cs) else 0)
print("competition gaps >3h", gaps_seen, "bridged by archive rows", bridged)
print("max deviation from linear interp of competition reports (m, approx)", round(max_error_m, 3))
