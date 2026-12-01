"""Estimate repairs for the five-stage insurance claims log."""

from time import perf_counter

import pandas as pd

ACTIVITIES = [
    "Register Claim", "Verify Documents", "Evaluate Claim", "Approve Claim", "Close Claim",
]
FORMAT = "%Y-%m-%dT%H:%M:%S"


def repair_timestamps(data, method):
    start = perf_counter()
    required = {"CaseID", "Activity", "Timestamp", "User", "Cost"}
    if not required.issubset(data.columns):
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(required - set(data.columns)))}")
    if data.empty or data.CaseID.isna().any():
        raise ValueError("The CSV needs at least one case and a CaseID on every row.")
    if method not in ("statistical", "ml"):
        raise ValueError("Choose statistical or ml.")

    corrected = data.reset_index(drop=True).copy()
    corrected["Timestamp"] = corrected.Timestamp.fillna("").astype(str)
    rows = corrected.copy()
    cases = rows.groupby("CaseID")
    if any(len(case) != len(ACTIVITIES) or set(case.Activity) != set(ACTIVITIES)
           for _, case in cases):
        raise ValueError("Each case needs exactly one event for each of the five insurance activities.")

    rows["stage"] = cases.cumcount()
    rows["previous_activity"] = cases.Activity.shift()
    timestamps = rows.Timestamp.where(rows.Timestamp.str.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"
    ))
    rows["time"] = pd.to_datetime(timestamps, format=FORMAT, errors="coerce")
    rows["gap"] = rows.groupby("CaseID").time.diff().dt.total_seconds() / 60
    transitions = rows[rows.stage > 0]
    clean = transitions.groupby("CaseID").gap.apply(lambda gaps: gaps.gt(0).all())
    training = transitions[transitions.CaseID.isin(clean[clean].index)]
    if training.empty:
        raise ValueError("Repair needs a case with five complete timestamps in chronological order.")

    by_stage = gap_statistics(training.groupby("stage").gap)
    by_transition = gap_statistics(training.groupby(["previous_activity", "Activity"]).gap)
    expected = {}

    if method == "ml":
        from sklearn.ensemble import RandomForestRegressor

        features = transitions[["stage", "previous_activity", "Activity", "Cost", "User"]].copy()
        features["Cost"] = pd.to_numeric(features.Cost, errors="coerce")
        if features.Cost.isna().any():
            raise ValueError("The ML method needs a numeric Cost on every transition.")
        features = pd.get_dummies(features, columns=["previous_activity", "Activity", "User"])
        forest = RandomForestRegressor(n_estimators=100, random_state=42)
        forest.fit(features.loc[training.index], training.gap)
        expected = pd.Series(forest.predict(features), index=features.index)

    changes = []
    flagged = 0
    unresolved = 0
    for case_id, case in rows.groupby("CaseID"):
        if case.gap.iloc[1:].gt(0).all():
            continue
        typical = [
            by_transition.get((row.previous_activity, row.Activity), by_stage[row.stage])
            for row in case.iloc[1:].itertuples()
        ]
        gaps = [median for median, _, _ in typical]
        if method == "ml":
            gaps = expected.loc[case.index[1:]].tolist()
        fences = [(low, high) for _, low, high in typical]
        times = case.time.tolist()
        original_score = score(times, gaps, fences)
        flagged += 1
        truncated = case.Timestamp.where(case.Timestamp.str.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}"))
        known_hours = pd.to_datetime(truncated, format="%Y-%m-%dT%H", errors="coerce").tolist()
        repair = best_repair(times, known_hours, gaps, fences, original_score)
        if repair is None:
            unresolved += 1
            continue
        stage, timestamp = repair
        row = case.iloc[stage]
        corrected.at[row.name, "Timestamp"] = timestamp
        changes.append({
            "case": str(case_id), "activity": row.Activity,
            "before": row.Timestamp, "after": timestamp,
        })

    summary = {
        "method": method,
        "gap_estimator": "Median gap per activity transition" if method == "statistical"
        else "Random Forest using activity transition, position, user, and cost",
        "cases_analyzed": len(cases),
        "training_cases": int(clean.sum()),
        "flagged_cases": flagged,
        "timestamps_changed": len(changes),
        "cases_without_a_repair": unresolved,
        "seconds": round(perf_counter() - start, 3),
        "examples": changes[:10],
    }
    
    summary["download_filename"] = f"corrected_{method}.csv"
    summary["download_button"] = f"Download corrected CSV ({method})"
    
    return corrected, summary


def gap_statistics(gaps):
    lower = gaps.quantile(0.25)
    upper = gaps.quantile(0.75)
    # Allow at least a minute around a zero-width range.
    margin = (1.5 * (upper - lower)).clip(lower=1)
    return dict(zip(lower.index, zip(gaps.median(), lower - margin, upper + margin)))


def score(times, expected, fences):
    """Count anomalous transitions, then measure distance from expected gaps."""
    anomalies = 0
    distance = 0.0
    for i, (low, high) in enumerate(fences):
        if pd.isna(times[i]) or pd.isna(times[i + 1]):
            anomalies += 1
            continue
        gap = (times[i + 1] - times[i]).total_seconds() / 60
        anomalies += int(gap <= 0 or not low <= gap <= high)
        distance += abs(gap - expected[i]) / (high - low)
    return anomalies, distance


def best_repair(times, known_hours, expected, fences, original_score):
    """Try replacing one event using the other timestamps as anchors."""
    best = None
    best_score = original_score
    for stage in range(len(times)):
        for anchor, time in enumerate(times):
            if anchor == stage or pd.isna(time):
                continue
            minutes = sum(expected[min(anchor, stage):max(anchor, stage)])
            if anchor > stage:
                minutes = -minutes
            candidate = time + pd.Timedelta(minutes=round(minutes))
            hour = known_hours[stage]
            if pd.notna(hour):
                candidate = max(hour, min(candidate, hour + pd.Timedelta(minutes=59)))
            trial = times.copy()
            trial[stage] = candidate
            quality = score(trial, expected, fences)
            if quality[0] == 0 and quality < best_score:
                best_score = quality
                best = stage, candidate.strftime(FORMAT)
    return best
