import sys
import pandas as pd

archive = pd.read_csv(sys.argv[1])
archive["time"] = pd.to_datetime(archive["time"], utc=True)
linkage = pd.read_csv(sys.argv[2])
linked = linkage[(linkage.median_km < 0.01) & (linkage.overlap_hours >= 24)][["spotterId", "archive_trajectory_id"]]
window = archive[(archive.time >= pd.Timestamp("2021-12-02T17:00:00Z")) & (archive.time <= pd.Timestamp("2021-12-02T23:00:00Z"))]
merged = linked.merge(window, left_on="archive_trajectory_id", right_on="trajectory_id").drop(columns="trajectory_id")
merged = merged.sort_values(["spotterId", "time"])
merged["time"] = merged.time.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
merged.to_csv(sys.argv[3], index=False)
linkage.to_csv(sys.argv[4], index=False)
covered = merged.spotterId.unique()
competition_ids = pd.read_csv(sys.argv[5]).spotterId.unique()
print("rows", len(merged), "spotters with window rows", len(covered))
print("hours per spotter", merged.groupby("spotterId").size().value_counts().to_dict())
print("first time per spotter", merged.groupby("spotterId").time.min().value_counts().to_dict())
print("ids without window rows", sorted(set(competition_ids) - set(covered)))
