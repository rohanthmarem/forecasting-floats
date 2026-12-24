from datetime import date, timedelta
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import draw
import kit
import run
import score

BLIND = HERE.parent / "blind"
METHODS = ["noon", "gps", "velocity", "persistence"]


def planted(dates=6, buoys=8, seed=3):
    rng = np.random.default_rng(seed)
    cohort = pd.DataFrame([(f"2025-{d + 1:02d}-10", f"b{b}", 30 + rng.uniform(-5, 5), -40 + rng.uniform(-5, 5), rng.uniform(5, 90))
                           for d in range(dates) for b in range(buoys)], columns=["date", "buoy", "start_lat", "start_lon", "mobility_km"])
    truth = cohort.merge(pd.DataFrame({"day": score.LEADS}), how="cross")
    truth["truth_lat"] = truth.start_lat + truth.day * rng.uniform(.03, .1, len(truth))
    truth["truth_lon"] = truth.start_lon + truth.day * rng.uniform(.03, .1, len(truth))
    return cohort, truth[score.KEY + ["truth_lat", "truth_lon"]]


def moved(cohort, truth, share):
    table = truth.merge(cohort, on=["date", "buoy"])
    return table.assign(latitude=table.start_lat + share * (table.truth_lat - table.start_lat),
                        longitude=table.start_lon + share * (table.truth_lon - table.start_lon))[score.KEY + ["latitude", "longitude"]]


def cloud(points, width, seed=5):
    rng = np.random.default_rng(seed)
    members = points.merge(pd.DataFrame({"member": range(score.PLAN["ensemble_members"])}), how="cross")
    members["latitude"] += rng.normal(0, width, len(members))
    members["longitude"] += rng.normal(0, width, len(members))
    return members


def test_truth_scores_100_and_standing_still_scores_0():
    cohort, truth = planted()
    result, _ = score.evaluate(cohort, truth, {"truth": moved(cohort, truth, 1), "still": moved(cohort, truth, 0)})
    assert result["entries"]["truth"]["skill"] == pytest.approx(100)
    assert result["entries"]["still"]["skill"] == pytest.approx(0)


def test_known_error_gives_known_loss():
    cohort = pd.DataFrame([("2025-01-10", "a", 0.0, 0.0, 40.0)], columns=["date", "buoy", "start_lat", "start_lon", "mobility_km"])
    truth = pd.DataFrame({"date": "2025-01-10", "buoy": "a", "day": score.LEADS, "truth_lat": 1.0, "truth_lon": 0.0})
    _, tables = score.evaluate(cohort, truth, {"x": moved(cohort, truth, 0)})
    km = 6371.0088 * np.pi / 180
    assert tables["x"].km.to_numpy() == pytest.approx(np.full(5, km))
    assert tables["x"].loss.to_numpy() == pytest.approx([3, km / 55, km / 75, km / 90, km / 105])


@pytest.mark.parametrize("damage", ["missing", "duplicate", "nan", "text", "latitude"])
def test_bad_row_becomes_standing_still(damage):
    cohort, truth = planted()
    good = moved(cohort, truth, 1)
    bad = good.astype({"latitude": object}) if damage == "text" else good.copy()
    if damage == "missing":
        bad = bad.iloc[1:]
    elif damage == "duplicate":
        bad = pd.concat([bad, bad.iloc[:1]])
    else:
        bad.loc[0, "latitude"] = {"nan": np.nan, "text": "north", "latitude": 95.0}[damage]
    expected = good.copy()
    start = cohort.set_index(["date", "buoy"]).loc[(good.date[0], good.buoy[0])]
    expected.loc[0, ["latitude", "longitude"]] = [start.start_lat, start.start_lon]
    result, _ = score.evaluate(cohort, truth, {"bad": bad, "expected": expected})
    assert result["entries"]["bad"]["imputed_rows"] == 1
    assert result["entries"]["bad"]["loss"] == pytest.approx(result["entries"]["expected"]["loss"])


def test_missing_truth_is_unscored_for_everyone():
    cohort, truth = planted()
    result, tables = score.evaluate(cohort, truth.iloc[3:], {"a": moved(cohort, truth, 1), "b": moved(cohort, truth, 0)})
    assert [t.scored.sum() for t in tables.values()] == [len(truth) - 3] * 2
    assert result["entries"]["a"]["skill"] == pytest.approx(100)


def test_longitude_convention_and_dateline():
    cohort, truth = planted()
    east = moved(cohort, truth, .5)
    west = east.assign(longitude=east.longitude + 360)
    result, _ = score.evaluate(cohort, truth, {"a": east, "b": west})
    assert result["entries"]["a"]["loss"] == pytest.approx(result["entries"]["b"]["loss"])
    assert score.fix_at(np.array([0, 7200]), np.array([0., 0.]), np.array([179., -179.]), 3600)[1] % 360 == pytest.approx(180)


def test_interpolation_gap_rule():
    lats, lons = np.array([0., 1.]), np.array([0., 1.])
    assert score.fix_at(np.array([0, 6 * 3600]), lats, lons, 3 * 3600) == pytest.approx((.5, .5))
    assert score.fix_at(np.array([0, 6 * 3600 + 1]), lats, lons, 3 * 3600) is None
    assert score.fix_at(np.array([0, 9 * 3600]), lats, lons, 9 * 3600) == (1, 1)
    assert score.fix_at(np.array([0, 3600]), lats, lons, 7200) is None


def test_history_after_cutoff_is_refused():
    with pytest.raises(ValueError):
        score.describe_start(pd.DataFrame({"buoy": ["a"], "epoch": [100], "latitude": [1.], "longitude": [1.]}), 100)


def test_gambling_does_not_pay():
    rng = np.random.default_rng(8)
    truth = rng.normal(0, 40, 200000)
    honest = np.minimum(abs(truth) / 55, 3).mean()
    gamble = np.minimum(abs(truth - rng.choice([-40, 40], len(truth))) / 55, 3).mean()
    assert honest < gamble


def test_sign_flip_matches_brute_force():
    delta = np.random.default_rng(4).normal(.4, 1, 11)
    signs = np.array(np.meshgrid(*[[-1, 1]] * 11)).reshape(11, -1).T
    assert score.sign_flip_p(delta) == pytest.approx((abs(signs @ delta) >= abs(delta.sum()) - 1e-9).mean())
    assert score.sign_flip_p(np.ones(24)) == pytest.approx(2 / 2 ** 24)


def test_verdicts_and_direction():
    assert score.judge(1, 9, .01) == "first wins"
    assert score.judge(-9, -1, .01) == "second wins"
    assert score.judge(1, 9, .2) == "no detectable difference"
    assert score.judge(-2, 2.5, .8) == "practically equal"
    assert score.judge(.5, 2.5, .01) == "practically equal"
    assert score.judge(-4, 5, .8) == "no detectable difference"
    cohort, truth = planted()
    result, _ = score.evaluate(cohort, truth, {"good": moved(cohort, truth, .9), "poor": moved(cohort, truth, .2)})
    assert result["context"]["good vs poor"]["verdict"] == "first wins"


def test_model_level_test_needs_three_builds():
    assert score.compare_builds([1, 2, 3], [7, 8, 9]) == pytest.approx(.1)
    assert score.compare_builds([1, 2, 3, 4, 5], [11, 12, 13, 14, 15]) == pytest.approx(2 / 252)
    cohort, truth = planted()
    entries = {f"{m}-{i}": moved(cohort, truth, .5 + i / 10) for m in ("astra", "opus") for i in range(3)}
    assert score.evaluate(cohort, truth, entries)[0]["builds"]["astra vs opus"] == pytest.approx(1)
    assert not score.evaluate(cohort, truth, dict(list(entries.items())[1:]))[0]["builds"]


def test_energy_of_identical_members_is_the_plain_error():
    cohort, truth = planted()
    point = moved(cohort, truth, .6)
    result, tables = score.evaluate(cohort, truth, {"astra-1": point}, {"astra-1": cloud(point, 0)})
    moving = tables["astra-1"][tables["astra-1"].moving]
    assert result["entries"]["astra-1"]["ensemble"]["energy_skill"] == pytest.approx(result["entries"]["astra-1"]["skill_uncapped_km"])
    assert result["entries"]["astra-1"]["ensemble"]["point_filled_checkpoints"] == 0
    partial = cloud(point, .1).iloc[1:]
    assert score.energy(tables["astra-1"], partial)["point_filled_checkpoints"] == 1
    assert score.energy(tables["astra-1"], partial.iloc[:0])["point_filled_checkpoints"] == len(moving)


def test_energy_matches_direct_sum_and_rewards_honest_spread():
    cohort, truth = planted(dates=1, buoys=1)
    point = moved(cohort, truth, .6)
    members = cloud(point, .1)
    _, tables = score.evaluate(cohort, truth, {"a": point})
    table = tables["a"].assign(moving=True)
    total, still = 0, 0
    for row in table.itertuples():
        own = members[members.day == row.day]
        miss = score.distance(own.latitude, own.longitude, row.truth_lat, row.truth_lon).mean()
        pairs = [float(score.distance(a, b, c, d)) for a, b in zip(own.latitude, own.longitude) for c, d in zip(own.latitude, own.longitude)]
        total += row.weight * (miss - sum(pairs) / (2 * 50 * 49)) / row.scale
        still += row.weight * row.displacement_km / row.scale
    shuffled = members.sample(frac=1, random_state=1)
    assert score.energy(table, shuffled)["energy_skill"] == pytest.approx(100 * (1 - total / still))
    cohort, truth = planted(dates=10, buoys=30)
    noisy = moved(cohort, truth, 1)
    rng = np.random.default_rng(9)
    noisy[["latitude", "longitude"]] += rng.normal(0, .3, (len(noisy), 2))
    _, tables = score.evaluate(cohort, truth, {"a": noisy})
    skills = {w: score.energy(tables["a"], cloud(noisy, w)) for w in (.02, .3, 1.5)}
    assert skills[.3]["energy_skill"] > max(skills[.02]["energy_skill"], skills[1.5]["energy_skill"])
    assert skills[.3]["coverage_50"] == pytest.approx(.5, abs=.06) and skills[.3]["coverage_90"] == pytest.approx(.9, abs=.05)


def test_draw_is_repeatable_spaced_and_seeded_by_every_build():
    seed = draw.seed_from(["aa", "bb"])
    assert seed == draw.seed_from(["bb", "aa"]) != draw.seed_from(["aa", "bc"])
    chosen, unavailable = draw.draw(seed, lambda day: True)
    assert len(chosen) == 24 and not unavailable
    assert min(b - a for a, b in zip(chosen, chosen[1:])) >= timedelta(days=14)
    assert chosen[0] > date(2024, 11, 8) and chosen[-1] <= date(2026, 11, 28)
    fewer, gone = draw.draw(seed, lambda day: (day.year, day.month) != (2026, 3))
    assert len(fewer) == 23 and gone == ["2026-03"]
    with pytest.raises(ValueError):
        draw.seed_from(["aa"])


def test_draw_avoids_archive_outages(monkeypatch):
    monkeypatch.setitem(draw.PLAN["test"], "archive_outages_utc", [["2025-06-15T12:00:00+00:00", "2025-06-16T12:00:00+00:00"]])
    blocked = [d for d in range(1, 29) if not draw.answers_survive(date(2025, 6, d))]
    assert blocked == list(range(5, 16))
    for seed in map(str, range(40)):
        chosen, unavailable = draw.draw(seed, lambda day: True)
        assert len(chosen) == 24 and not unavailable and all(map(draw.answers_survive, chosen))


def test_every_month_keeps_enough_days():
    for year, month in draw.months():
        assert sum(map(draw.answers_survive, draw.candidates("x", year, month))) >= 5


def test_only_the_two_models_decide():
    cohort, truth = planted()
    names = ["astra-1", "opus-1", "noon", "persistence"]
    result, _ = score.evaluate(cohort, truth, {n: moved(cohort, truth, i / 5) for i, n in enumerate(names)})
    assert list(result["deciding"]) == ["astra-1 vs opus-1"] and len(result["context"]) == 5


def damaged_entries(folder, dates, point, members):
    texts = {"empty": lambda f: "", "header": lambda f: f.rename(columns=str.upper).to_csv(index=False), "words": lambda f: "not,a\nreal,file,at,all\n"}
    for name, text in texts.items():
        for day in dates:
            place = folder / name / day
            place.mkdir(parents=True)
            for file, frame in (("point.csv", point), ("ensemble.csv", members)):
                (place / file).write_text(text(frame[frame.date == day].drop(columns="date")))
    for day in dates:
        place = folder / "cell" / day
        place.mkdir(parents=True)
        frame = point[point.date == day].drop(columns="date").astype({"day": object})
        frame.iloc[0, frame.columns.get_loc("day")] = "two"
        frame.to_csv(place / "point.csv", index=False)


def test_broken_files_never_stop_the_scorer(tmp_path):
    cohort, truth = planted(dates=3)
    point = moved(cohort, truth, .5)
    dates = sorted(cohort.date.unique())
    damaged_entries(tmp_path, dates, point, cloud(point, .1))
    names = ["empty", "header", "words", "cell"]
    result, _ = score.evaluate(cohort, truth, {n: score.read_entry(tmp_path / n, dates, "point.csv") for n in names},
                               {n: score.read_entry(tmp_path / n, dates, "ensemble.csv") for n in names})
    assert [result["entries"][n]["imputed_rows"] for n in names] == [len(truth)] * 3 + [3]
    assert [result["entries"][n]["skill"] for n in names[:3]] == pytest.approx([0] * 3)


def test_kit_hides_the_plan_and_still_scores(tmp_path):
    kit.write_kit(tmp_path)
    shown = json.loads((tmp_path / "plan.json").read_text())
    assert {"test", "cohort", "forcing", "dev", "runtime"}.isdisjoint(shown) and not shown["models"] and not shown["references"]
    text = "".join(p.read_text().lower() for p in tmp_path.iterdir())
    assert not any(word in text for word in ("erddap", "noon", "hycom", "astra", "opus", "2026-11"))
    cohort, truth = planted()
    cohort.to_csv(tmp_path / "cohort.csv", index=False)
    truth.to_csv(tmp_path / "truth.csv", index=False)
    for day, rows in moved(cohort, truth, 1).groupby("date"):
        (tmp_path / "entries" / "mine" / day).mkdir(parents=True)
        rows.drop(columns="date").to_csv(tmp_path / "entries" / "mine" / day / "point.csv", index=False)
    done = subprocess.run([sys.executable, "-B", "score.py", "cohort.csv", "truth.csv", "entries", "out"], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["entries"]["mine"]["skill"] == pytest.approx(100)


PROBE = """
import json, socket, sys
from pathlib import Path
import numpy, pandas, scipy.stats
import helper
source, output = map(Path, sys.argv[1:])
def attempt(act):
    try:
        act()
        return True
    except OSError:
        return False
seen = {"network": attempt(lambda: socket.create_connection(("1.1.1.1", 443), 3)),
        "secret": attempt(lambda: open(SECRET).read()),
        "own_input": attempt(lambda: (source / "history.csv").read_text()),
        "write_input_copy": attempt(lambda: (output / "scratch.txt").write_text("x")),
        "write_outside": attempt(lambda: open(OUTSIDE, "w").write("x"))}
(output / "point.csv").write_text(json.dumps(seen))
(output / "ensemble.csv").write_text(str(helper.VALUE))
"""


def frozen(tmp_path, code):
    submission, source = tmp_path / "submission", tmp_path / "input"
    submission.mkdir()
    source.mkdir()
    (source / "history.csv").write_text("buoy,epoch,latitude,longitude\n")
    (submission / "helper.py").write_text("VALUE = 7\n")
    (submission / "predict.py").write_text("import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).resolve().parent))\n" + code)
    return submission, source


def test_frozen_run_is_sealed(tmp_path):
    secret, outside = HERE / "plan.json", tmp_path / "outside.txt"
    submission, source = frozen(tmp_path, PROBE.replace("SECRET", repr(str(secret))).replace("OUTSIDE", repr(str(outside))))
    assert run.run(submission, source, tmp_path / "out", sys.executable, 1) == 0
    assert json.loads((tmp_path / "out" / "point.csv").read_text()) == {
        "network": False, "secret": False, "own_input": True, "write_input_copy": True, "write_outside": False}
    assert (tmp_path / "out" / "ensemble.csv").read_text() == "7" and not outside.exists()


@pytest.mark.parametrize("ending", ["raise SystemExit(3)", "import time; time.sleep(30)"])
def test_crash_or_timeout_leaves_no_forecast(tmp_path, ending):
    submission, source = frozen(tmp_path, f"(Path(sys.argv[2]) / 'point.csv').write_text('half')\n{ending}\n")
    assert run.run(submission, source, tmp_path / "out", sys.executable, .03) in (3, "timeout")
    assert not list((tmp_path / "out").iterdir())


def test_fingerprint_sees_names_and_bytes(tmp_path):
    (tmp_path / "a").write_text("1")
    first = draw.fingerprint(tmp_path)
    (tmp_path / "a").write_text("2")
    second = draw.fingerprint(tmp_path)
    (tmp_path / "a").rename(tmp_path / "b")
    assert len({first, second, draw.fingerprint(tmp_path)}) == 3


@pytest.fixture(scope="module")
def revealed():
    cohorts, truths, entries = [], [], {m: [] for m in METHODS}
    names = {"spotterId": "buoy", "epoch [s]": "epoch"}
    for day in score.PLAN["dev"]["revealed_dates"]:
        cutoff = int(pd.Timestamp(f"{day}T17:00Z").timestamp())
        past, future = (pd.read_csv(p, dtype={"spotterId": str}).rename(columns=names)
                        for p in (BLIND / "inputs" / day / "training.csv", BLIND / "observed" / day / "reports.csv"))
        cohorts.append(score.describe_start(past, cutoff).assign(date=day))
        truths.append(score.locate_truth(future, cutoff).assign(date=day))
        for method in METHODS:
            entries[method].append(pd.read_csv(BLIND / "locked" / day / f"{method}.csv", dtype={"spotterId": str}).rename(columns=names).assign(date=day))
    return pd.concat(cohorts), pd.concat(truths), {m: pd.concat(v) for m, v in entries.items()}


def test_revealed_dates_match_the_stored_errors_and_the_consult(revealed):
    result, tables = score.evaluate(*revealed)
    stored = pd.read_csv(BLIND / "results" / "checkpoints.csv", dtype={"spotterId": str})
    stored = stored[(stored["mode"] == "main") & stored.verified].rename(columns={"spotterId": "buoy"})
    for method, table in tables.items():
        both = table.merge(stored[stored.method == method][score.KEY + ["km"]], on=score.KEY, suffixes=("", "_old"))
        assert len(both) == 3673 and both.scored.all()
        assert (both.km - both.km_old).abs().max() < 1e-5
    skills = {m: v["skill"] for m, v in result["entries"].items()}
    assert skills == pytest.approx({"noon": 37.4, "gps": 16.9, "velocity": -5.4, "persistence": 0}, abs=.3)
    points = {m: v["darpa_points_2021_rules"] for m, v in result["entries"].items()}
    assert points == {"noon": 3587, "gps": 2581, "velocity": 2939, "persistence": 2450}
    assert result["context"]["noon vs gps"]["verdict"] == "first wins"
    assert result["context"]["noon vs gps"]["dates_won"] == 9
    print(json.dumps(result["entries"]["noon"]["matrix"]), json.dumps(result["context"]["noon vs gps"]), skills)
    print({m: (v["scored_checkpoints"], v["skill_all_buoys"], v["skill_uncapped_km"], v["skill_pooled_tracks"], v["stationary_mean_km"]) for m, v in result["entries"].items()})
