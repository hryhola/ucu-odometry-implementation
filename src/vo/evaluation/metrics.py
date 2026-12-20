"""Error measures and timing."""

import csv
import time
from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from vo.data.sequences import GROUPS, sequence_info
from vo.datatypes import Correspondences3D, Correspondences3D2D, EstimationResult, PairRecord
from vo.motion.stereo.pose_uncertainty import KEYS, pose_uncertainty
from vo.motion.stereo.sensitivity import uniqueness_margin

def rotation_error(R_estimated, R_true):
    R_estimated = np.asanyarray(R_estimated)
    R_true = np.asanyarray(R_true)

    relative_R = R_estimated.T @ R_true

    cos_angle = (np.trace(relative_R) - 1) / 2
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    return float(np.degrees(np.arccos(cos_angle)))


def translation_error(t_estimated, t_true):
    t_estimated = np.asarray(t_estimated, dtype=float)
    t_true = np.asarray(t_true, dtype=float)

    return float(np.linalg.norm(t_estimated - t_true))


def relative_translation_error(t_estimated, t_true):
    t_true = np.asanyarray(t_true, dtype=float)

    magnitude = np.linalg.norm(t_true)

    if magnitude < 1e-12:
        return float("nan")

    return translation_error(t_estimated, t_true) / magnitude

def translation_angle(t_estimated, t_true, min_norm=0.01) -> float:
    """Angle in degrees between two translations; NaN if either is shorter than min_norm meters (the direction is then noise)."""
    a, b = np.asarray(t_estimated, dtype=float), np.asarray(t_true, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < min_norm or nb < min_norm:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1.0, 1.0))))


def rotation_angle(R) -> float:
    """Rotation angle of R in degrees."""
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec())))


def pair_record(sequence, i, j, estimator, data: Correspondences3D | Correspondences3D2D, result: EstimationResult, n_matches, gt, elapsed, fallback="none") -> PairRecord:
    """PairRecord of one estimate; gt = (R, t) of the true motion or None, errors are NaN without it. 3D-2D estimates have no H, so its columns are NaN."""
    nan = float("nan")
    R_gt, t_gt = gt if gt is not None else (None, None)
    points = data.P if isinstance(data, Correspondences3D) else data.X
    s, d = (result.diagnostics["singular_values"], float(result.diagnostics["d"])) if "singular_values" in result.diagnostics else (np.full(3, nan), nan)
    residuals = result.diagnostics["residuals"]
    unc = pose_uncertainty(result.R, result.t, data, result.inliers) if fallback == "none" else dict.fromkeys(KEYS, nan)
    e_R = rotation_error(result.R, R_gt) if gt else nan
    e_t = translation_error(result.t, t_gt) if gt else nan
    return PairRecord(
        sequence=sequence, i=i, j=j, estimator=estimator, R=result.R, t=result.t,
        e_R=e_R,
        e_t=e_t,
        e_t_rel=relative_translation_error(result.t, t_gt) if gt else nan,
        e_t_angle=translation_angle(result.t, t_gt) if gt else nan,
        angle=rotation_angle(result.R), angle_gt=rotation_angle(R_gt) if gt else nan,
        t_norm=float(np.linalg.norm(result.t)), t_norm_gt=float(np.linalg.norm(t_gt)) if gt else nan,
        n_matches=n_matches, n_triangulated=len(points),
        n_inliers=int(result.inliers.sum()) if result.inliers is not None else len(points),
        median_depth=float(np.median(points[:, 2])),
        singular_values=s, d=d, margin=uniqueness_margin(s, d) if np.isfinite(d) else nan,
        residual_median=float(np.median(residuals)), residual_max=float(residuals.max()), time=elapsed, fallback=fallback,
        **unc, z_R=e_R / unc["rot_std_deg"], z_t=e_t / unc["trans_std_m"],
    )


def record_row(record: PairRecord) -> dict:
    """Flat dict of a PairRecord: R, t and the singular values are split into scalar columns."""
    row = {"sequence": record.sequence, **sequence_info(record.sequence), **asdict(record)}
    R, t, s = row.pop("R"), row.pop("t"), row.pop("singular_values")
    row.update({f"R{a}{b}": R[a, b] for a in range(3) for b in range(3)})
    row.update({f"t{axis}": t[k] for k, axis in enumerate("xyz")})
    row.update({f"s{k + 1}": s[k] for k in range(3)})
    return row


def save_rows(rows: list[dict], path):
    """Write dicts with the same keys to a csv file."""
    if not rows:
        return
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def save_records(records: list[PairRecord], path, params: dict | None = None):
    """Write the records to csv, every row also carries the run parameters."""
    save_rows([{**record_row(r), **(params or {})} for r in records], path)


def load_rows(path) -> list[dict]:
    """Rows of a csv file written by save_rows, numbers converted back to float."""
    def convert(value):
        try:
            return float(value)
        except ValueError:
            return value

    with open(path, newline="") as file:
        return [{key: convert(value) for key, value in row.items()} for row in csv.DictReader(file)]


def fallback_of(row: dict) -> str:
    """none / previous / split of a record row (older runs only have substeps)."""
    return row.get("fallback") or ("split" if float(row.get("substeps", 1)) > 1 else "none")


def summarize(rows: list[dict], failures: list[dict]) -> list[dict]:
    """One row per scope and estimator: each sequence, "all", then every difficulty / camera / environment (scope "difficulty=easy"); pairs, failures, error statistics, inlier fraction, time."""
    sequences = sorted({r["sequence"] for r in rows} | {f["sequence"] for f in failures})
    unknown = dict.fromkeys(GROUPS, "any")
    scopes = [(name, {**unknown, **sequence_info(name)}, lambda s, name=name: s == name) for name in sequences]
    scopes.append(("all", unknown, lambda s: True))
    for group in GROUPS:
        for value in sorted({sequence_info(name)[group] for name in sequences}):
            scopes.append((f"{group}={value}", {**unknown, group: value}, lambda s, group=group, value=value: sequence_info(s)[group] == value))

    out = []
    for label, info, belongs in scopes:
        for estimator in sorted({r["estimator"] for r in rows} | {f["estimator"] for f in failures}):
            mine = [r for r in rows if belongs(r["sequence"]) and r["estimator"] == estimator]
            n_fail = sum(belongs(f["sequence"]) and f["estimator"] == estimator for f in failures)
            head = dict(sequence=label, **info, estimator=estimator)
            if not mine:
                out.append(dict(**head, pairs=0, failures=n_fail))
                continue
            column = lambda key: np.array([r[key] for r in mine], dtype=float)
            median = lambda key: float(np.nanmedian(v)) if np.isfinite(v := np.array([r.get(key, np.nan) for r in mine], dtype=float)).any() else float("nan")
            e_R, e_t = column("e_R"), column("e_t")
            out.append(dict(
                **head, pairs=len(mine), failures=n_fail,
                e_R_median=np.nanmedian(e_R), e_R_mean=np.nanmean(e_R), e_R_p90=np.nanpercentile(e_R, 90), e_R_max=np.nanmax(e_R),
                e_t_median=np.nanmedian(e_t), e_t_mean=np.nanmean(e_t), e_t_p90=np.nanpercentile(e_t, 90), e_t_max=np.nanmax(e_t),
                e_t_rel_median=np.nanmedian(column("e_t_rel")), fallbacks=sum(fallback_of(r) != "none" for r in mine),
                inlier_fraction=float(np.mean(column("n_inliers") / column("n_triangulated"))),
                margin_median=np.median(column("margin")), time_median=np.median(column("time")),
                rot_std_median=median("rot_std_deg"), trans_std_median=median("trans_std_m"), chi2_dof_median=median("chi2_dof"),
                geom_l3_l1_median=median("geom_l3_l1"), z_R_median=median("z_R"), z_t_median=median("z_t"),
            ))
    return out


class Timer:
    def __init__(self):
        self.elapsed = None

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.elapsed = time.perf_counter() - self.start
