from concurrent.futures import ThreadPoolExecutor
import buoys
import forcing
from shared import OLD_SEED, PLAN, stamp

extra = PLAN["dev"]["extra_dates"]


def tracks(date):
    history = buoys.history_reports(date)
    codes = buoys.eligible(history, date)
    later = buoys.later_reports(date)
    if stamp(int(later.epoch.max())) >= PLAN["dev"]["last_observation_utc"]:
        raise ValueError("Dev answers run past the dev period")
    return f"{date}: {len(codes)} eligible buoys, {len(buoys.pick(codes, OLD_SEED, date))} picked, answers to {stamp(int(later.epoch.max()))}"


with ThreadPoolExecutor(max_workers=2) as pool:
    files = pool.submit(forcing.fetch_all, extra)
    lines = pool.submit(lambda: [tracks(date) for date in extra])
    print("\n".join(lines.result()), flush=True)
    print("forcing files fetched:", files.result())
for date in extra:
    forcing.check(date)
print("every forcing file was published before its cutoff")
