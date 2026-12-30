"""Binary judge calibration. Positive class = Pass, negative class = Fail."""
import random

from .common import percentile, require_unit, wilson


def _label(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, int) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s == "pass":
            return True
        if s == "fail":
            return False
    raise ValueError(f"invalid binary label {v!r}; use Pass/Fail")


def rogan_gladen(observed_pass_rate, tpr, tnr, min_informativeness=0.2):
    """Correct an observed Pass rate. Refuse to correct when TPR + TNR - 1 is small."""
    q = require_unit(observed_pass_rate, "observed_pass_rate")
    if tpr is None or tnr is None:
        return {"status": "undefined", "estimate": None, "raw": None, "reason": "TPR or TNR is undefined"}
    tpr = require_unit(tpr, "tpr")
    tnr = require_unit(tnr, "tnr")
    denom = tpr + tnr - 1
    if denom <= min_informativeness:
        return {
            "status": "weak_judge",
            "estimate": None,
            "raw": None,
            "reason": f"TPR + TNR - 1 = {denom:.3f}; judge is too weak for correction (heuristic minimum > {min_informativeness})",
        }
    raw = (q + tnr - 1) / denom
    return {"status": "ok", "estimate": min(1.0, max(0.0, raw)), "raw": raw, "clipped": raw < 0 or raw > 1}


def calibrate(records, observed_pass_rate=None, split="test", confidence=0.95,
              n_bootstrap=1000, seed=0, production_n=None, min_informativeness=0.2):
    """records: [{"human": "Pass"|"Fail", "judge": "Pass"|"Fail", "split"?: ...}]."""
    if not records:
        raise ValueError("no calibration records")
    pairs = []
    ids = set()
    for r in records:
        if "split" in r and r["split"] != split:
            raise ValueError(f"record from split {r['split']!r}; expected {split!r}")
        tid = r.get("trace_id")
        if tid is not None:
            if tid in ids:
                raise ValueError(f"duplicate trace_id {tid!r}")
            ids.add(tid)
        pairs.append((_label(r["human"]), _label(r["judge"])))

    def counts(ps):
        tp = sum(h and j for h, j in ps)
        fn = sum(h and not j for h, j in ps)
        tn = sum((not h) and (not j) for h, j in ps)
        fp = sum((not h) and j for h, j in ps)
        return tp, fn, tn, fp

    tp, fn, tn, fp = counts(pairs)
    tpr = tp / (tp + fn) if tp + fn else None
    tnr = tn / (tn + fp) if tn + fp else None
    warnings = []
    if tpr is None or tnr is None:
        warnings.append("one human class is absent; both Pass and Fail labels are required")
    if split != "test":
        warnings.append(f"computed on {split}; only test-split results are final")
    if len(pairs) < 30:
        warnings.append("fewer than 30 labeled records; intervals are likely wide")
    if tpr is not None and tnr is not None and min(tpr, tnr) <= 0.8:
        warnings.append("TPR or TNR is at or below 0.80 (heuristic minimum for use)")

    out = {
        "positive_class": "pass",
        "split": split,
        "n": len(pairs),
        "confusion": {"true_pass": tp, "false_fail": fn, "true_fail": tn, "false_pass": fp},
        "tpr": tpr,
        "tnr": tnr,
        "tpr_ci": wilson(tpr, tp + fn, confidence) if tpr is not None else [None, None],
        "tnr_ci": wilson(tnr, tn + fp, confidence) if tnr is not None else [None, None],
        "confidence": confidence,
        "warnings": warnings,
        "corrected": None,
    }
    if observed_pass_rate is not None:
        q = require_unit(observed_pass_rate, "observed_pass_rate")
        corr = rogan_gladen(q, tpr, tnr, min_informativeness)
        corr["observed_pass_rate"] = q
        corr["ci"] = [None, None]
        if corr["status"] == "ok":
            rng = random.Random(seed)
            # Stratified resampling keeps both human classes present.
            pos = [p for p in pairs if p[0]]
            neg = [p for p in pairs if not p[0]]
            est = []
            weak = 0
            for _ in range(n_bootstrap):
                a = sum(rng.choice(pos)[1] for _ in pos) / len(pos)
                b = sum(not rng.choice(neg)[1] for _ in neg) / len(neg)
                qq = q
                if production_n:
                    qq = sum(rng.random() < q for _ in range(int(production_n))) / int(production_n)
                r = rogan_gladen(qq, a, b, min_informativeness)
                if r["status"] == "ok":
                    est.append(r["estimate"])
                else:
                    weak += 1
            if weak > 0.05 * max(1, n_bootstrap) or not est:
                corr["status"] = "unstable"
                corr["reason"] = "many bootstrap resamples produced a weak judge; do not rely on the correction"
                corr["ci"] = [0.0, 1.0]
            else:
                alpha = (1 - confidence) / 2
                corr["ci"] = [percentile(est, alpha), percentile(est, 1 - alpha)]
            if not production_n:
                warnings.append("corrected interval reflects calibration uncertainty only; pass production_n to include production sampling")
            if corr.get("clipped"):
                warnings.append("corrected estimate was clipped to [0, 1]")
        out["corrected"] = corr
    return out
