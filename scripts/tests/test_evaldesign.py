import asyncio
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.dont_write_bytecode = True

from evaldesign import calibration, diagnosis, hitl
from evaldesign.common import read_jsonl
from evaldesign.example import INITIAL, make_cases, make_spec, _record_from_candidate, run_example
from evaldesign.hillclimb import HillClimber, group_split, paired_bootstrap, pareto_front
from evaldesign.reward import dspy_metric, evaluate, gepa_evaluator, summarize_failures, trl_reward, zero_variance_check
from evaldesign.spec import validate_spec


def record():
    spec = make_spec()
    return spec, _record_from_candidate(spec, INITIAL, make_cases()[3], "run")


class SpecAndReward(unittest.TestCase):
    def test_valid_spec(self):
        self.assertTrue(validate_spec(make_spec())["valid"])

    def test_validator_flags_problems(self):
        s = make_spec()
        del s["decision"]
        s["modules"][0]["guardrails"] = []
        del s["modules"][2]["checks"][2]["judge"]["calibration"]
        s["modules"][1]["escalation"][0]["runtime"] = False
        s["reward"]["judge_weight"] = 0.7
        text = "\n".join(validate_spec(s)["errors"])
        for expected in ("decision", "no guardrail", "no calibration", "runtime", "judge_weight"):
            self.assertIn(expected, text)

    def test_changed_judge_requires_recalibration(self):
        s = make_spec()
        s["modules"][2]["checks"][2]["judge"]["prompt_version"] = "v2"
        self.assertFalse(validate_spec(s)["valid"])

    def test_gates_partial_credit_and_missing(self):
        s, r = record()
        r["checks"]["pair.components"] = 0.5
        out = evaluate(s, r, "run")
        self.assertGreater(out["reward"], 0)
        self.assertLess(out["reward"], 1)
        self.assertLessEqual(out["judge_contribution"], 0.25)
        self.assertIn("pair.components", out["feedback"])
        self.assertEqual(out["first_failed_module"], "pair")
        r["checks"]["normalize.schema"] = False
        self.assertEqual(evaluate(s, r, "run")["reward"], 0)
        r["checks"]["normalize.schema"] = True
        del r["checks"]["normalize.schema"]
        self.assertEqual(evaluate(s, r, "run")["reward"], 0)

    def test_rejects_bad_results_and_supports_isolation(self):
        s, r = record()
        r["checks"]["explain.useful"]["judge_prompt_version"] = "v2"
        with self.assertRaises(ValueError):
            evaluate(s, r, "run")
        s, r = record()
        iso = evaluate(s, {"case_id": "a", "trace_id": "t", "checks": {"pair.components": 1}}, "run", module_id="pair")
        self.assertEqual(iso["scope"], "module")
        self.assertEqual(iso["reward"], 1)
        r["checks"]["unknown"] = 1
        with self.assertRaises(ValueError):
            evaluate(s, r, "run")

    def test_framework_shapes(self):
        s, r = record()
        score, info = gepa_evaluator(s, lambda c, e: r, "run")("cand", {})
        self.assertEqual(info["feedback"], "All checks passed.")
        self.assertEqual(dspy_metric(s, lambda g, p: r, "run")({}, {}, None, None, None), score)
        d = dspy_metric(s, lambda g, p: r, "run", prediction_factory=lambda **kw: kw)({}, {})
        self.assertEqual(d["score"], score)
        rw = trl_reward(s, lambda p, c, i, kw: r, "run")
        self.assertEqual(rw(prompts=["a", "b"], completions=["x", "y"], trainer_state=None), [score, score])

    def test_variance_and_ignored_rules(self):
        v = zero_variance_check(rewards=[0, 0, 1, 0, 1, 1], group_size=2)
        self.assertEqual(v["zero_variance_groups"], 2)
        self.assertEqual(v["all_zero_groups"], 1)
        a = [{"trace_id": str(i), "module_id": "pair", "failure_id": "wrong_pair", "ignored_rule": "units"} for i in range(3)]
        self.assertEqual(summarize_failures(a)["move_to_code"][0]["rule"], "units")


class Calibration(unittest.TestCase):
    def test_pass_is_positive_and_correction(self):
        rows = ([{"human": "Pass", "judge": "Pass"}] * 9 + [{"human": "Pass", "judge": "Fail"}]
                + [{"human": "Fail", "judge": "Fail"}] * 8 + [{"human": "Fail", "judge": "Pass"}] * 2)
        c = calibration.calibrate(rows, observed_pass_rate=0.6, n_bootstrap=100)
        self.assertAlmostEqual(c["tpr"], 0.9)
        self.assertAlmostEqual(c["tnr"], 0.8)
        self.assertAlmostEqual(c["corrected"]["estimate"], (0.6 + 0.8 - 1) / 0.7)
        self.assertLess(c["tpr_ci"][0], 0.9)
        self.assertGreater(c["corrected"]["ci"][1], c["corrected"]["ci"][0])

    def test_weak_and_missing(self):
        self.assertEqual(calibration.rogan_gladen(0.5, 0.5, 0.5)["status"], "weak_judge")
        c = calibration.calibrate([{"human": "Pass", "judge": "Pass"}], observed_pass_rate=0.5)
        self.assertEqual(c["corrected"]["status"], "undefined")
        self.assertEqual(calibration.rogan_gladen(0.0, 0.9, 0.9)["estimate"], 0.0)
        with self.assertRaises(ValueError):
            calibration.calibrate([{"human": "Pass", "judge": "Pass", "split": "dev"}])


class Diagnosis(unittest.TestCase):
    def probes(self, **kw):
        p = {
            "baseline": lambda c: False,
            "check_eval": lambda c: {"eval_faulty": False},
            "correct_inputs": lambda c: False,
            "ideal_instructions": lambda c: False,
            "stronger_model": lambda c: False,
            "substitute_correct_output": lambda c: 1.0,
        }
        p.update(kw)
        return p

    def test_causes(self):
        case = {"case_id": "a", "end_to_end": 0.0}
        for probe, cause in (("repaired_structure", "structure"), ("correct_inputs", "inputs"), ("ideal_instructions", "instructions"),
                             ("stronger_model", "model")):
            d = diagnosis.diagnose(case, "m", self.probes(**{probe: lambda c: True}))
            self.assertEqual(d["cause"], cause)
            self.assertEqual(d["end_to_end_ceiling_gain"], 1.0)
        d = diagnosis.diagnose(case, "m", self.probes(check_eval=lambda c: {"eval_faulty": True}))
        self.assertEqual(d["cause"], "eval")

    def test_inconclusive(self):
        case = {"case_id": "a"}
        self.assertEqual(diagnosis.diagnose(case, "m", self.probes())["cause"], "inconclusive")
        both = self.probes(correct_inputs=lambda c: True, ideal_instructions=lambda c: True)
        self.assertEqual(diagnosis.diagnose(case, "m", both)["cause"], "inconclusive")
        self.assertEqual(diagnosis.diagnose(case, "m", self.probes(baseline=lambda c: True))["cause"], "inconclusive")

        def boom(c):
            raise RuntimeError("probe failed")
        d = diagnosis.diagnose(case, "m", self.probes(correct_inputs=boom, ideal_instructions=lambda c: True))
        self.assertEqual(d["cause"], "inconclusive")
        self.assertIn("correct_inputs", d["errors"])
        d = diagnosis.diagnose(case, "m", self.probes(repaired_structure=boom, ideal_instructions=lambda c: True))
        self.assertEqual(d["cause"], "inconclusive")


def splits():
    rows = [{"case_id": f"c{i}", "group_id": f"g{i // 2}"} for i in range(60)]
    return group_split(rows, seed=1)


class Hill(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "h.jsonl"
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def ev(self, cand, case, run_id):
        self.calls.append(case["case_id"])
        x = cand["instructions"]["x"]
        return {"outcome": x, "guardrails": {"safe": cand["instructions"].get("safe", 1)}, "tokens": 1, "cost": 0.1}

    def make(self, **kw):
        args = dict(splits=splits(), evaluator=self.ev,
                    guardrails=[{"guardrail_id": "safe", "direction": "higher", "limit": 1}],
                    history_path=self.path, eval_run_id="r", max_tokens=10000, n_bootstrap=100)
        args.update(kw)
        return HillClimber(**args)

    @staticmethod
    def seq(values):
        it = iter(values)

        def p(ctx):
            try:
                v = next(it)
            except StopIteration:
                return None
            return {"candidate": {"instructions": {"x": 0.9}, "grader": {}} if isinstance(v, tuple) else {"instructions": v}, "tokens": 2}
        return p

    def test_single_group_cannot_justify_promotion(self):
        sample = splits()
        sample["selection"] = sample["selection"][:2]
        runner = self.make(splits=sample)
        runner.run({"instructions": {"x": 0}}, self.seq([{"x": 1}]),
                            [{"layer": "instructions", "target_failure": "quality", "iterations": 1}])
        self.assertEqual(runner.incumbent["instructions"]["x"], 0)

    def test_duplicate_split_names(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            group_split([], names=("dev", "dev", "test"))

    def test_group_split_and_leak_detection(self):
        s = splits()
        gs = [{r["group_id"] for r in s[k]} for k in ("dev", "selection", "test")]
        self.assertFalse(gs[0] & gs[1] or gs[0] & gs[2] or gs[1] & gs[2])
        leaked = copy.deepcopy(s)
        leaked["test"][0]["group_id"] = leaked["dev"][0]["group_id"]
        with self.assertRaises(ValueError):
            self.make(splits=leaked)

    def test_accept_reject_scope_and_blind(self):
        contexts = []
        base = self.seq([{"x": 0.8}, {"x": 1.0, "safe": 0}, ("bad",)])

        def proposer(ctx):
            contexts.append(ctx)
            return base(ctx)

        audits = []
        h = self.make(audit=audits.append, screen_size=3)
        out = h.run({"instructions": {"x": 0.2}}, proposer,
                    [{"layer": "instructions", "target_failure": "f", "iterations": 3}])
        self.assertEqual(out["best_candidate"]["instructions"]["x"], 0.8)
        rows = [r for r in read_jsonl(self.path) if r["event"] == "candidate"]
        self.assertEqual([r["status"] for r in rows], ["accepted", "rejected", "rejected_out_of_scope"])
        self.assertTrue(rows[0]["gain_per_1k_tokens"] > 0)
        dev_ids = {c["case_id"] for c in splits()["dev"]}
        for ctx in contexts:
            self.assertEqual({d["case"]["case_id"] for d in ctx["dev"]}, dev_ids)
        test_ids = {c["case_id"] for c in splits()["test"]}
        self.assertFalse(test_ids & set(self.calls))
        self.assertEqual(len(audits), 2)
        h.blind_test()
        self.assertTrue(test_ids <= set(self.calls))
        with self.assertRaises(RuntimeError):
            h.blind_test()

    def test_budget_patience_and_early_stop(self):
        h = self.make(max_tokens=70)
        out = h.run({"instructions": {"x": 0.5}}, self.seq([{"x": 0.9}] * 5),
                    [{"layer": "instructions", "target_failure": "f", "iterations": 5}])
        self.assertEqual(out["stop_reason"], "budget_exhausted")
        self.assertLessEqual(out["tokens"], 70)

    def test_patience(self):
        h = self.make(patience=2)
        h.run({"instructions": {"x": 0.5}}, self.seq([{"x": 0.1}, {"x": 0.2}, {"x": 0.9}]),
              [{"layer": "instructions", "target_failure": "f", "iterations": 3}])
        rows = read_jsonl(self.path)
        self.assertEqual([r["status"] for r in rows if r["event"] == "candidate"], ["early_stopped", "early_stopped"])
        self.assertTrue(any(r["event"] == "patience_stop" for r in rows))

    def test_grader_change_aborts(self):
        state = {"v": 1}

        def p(ctx):
            state["v"] = 2
            return {"candidate": {"instructions": {"x": 1}}, "tokens": 1}

        h = self.make(grader_fingerprint=lambda: state["v"])
        with self.assertRaises(RuntimeError):
            h.run({"instructions": {"x": 0}}, p, [{"layer": "instructions", "target_failure": "f"}])

    def test_noise_and_pareto(self):
        a = {str(i): {"outcome": 0.5, "group_id": i} for i in range(10)}
        b = {str(i): {"outcome": 1.0 if i % 2 else 0.0, "group_id": i} for i in range(10)}
        self.assertLessEqual(paired_bootstrap(a, b, n_bootstrap=200)["ci"][0], 0)
        front = pareto_front([{"quality": .5, "cost": 1}, {"quality": .4, "cost": 2}, {"quality": .9, "cost": 3}])
        self.assertEqual([p["quality"] for p in front], [.5, .9])


class Hitl(unittest.TestCase):
    def rows(self, prefix="a"):
        out = []
        for i in range(100):
            risk = i / 100
            out.append({"case_id": f"{prefix}{i}", "risk": risk, "is_error": i >= 80})
        return out

    def test_min_review(self):
        f = hitl.fit(self.rows(), "p1", max_escaped_error=0.0)
        self.assertEqual(f["status"], "ok")
        self.assertAlmostEqual(f["threshold"], 0.8)
        self.assertEqual(f["fit_metrics"]["escalation_recall"], 1)
        self.assertEqual(f["fit_metrics"]["escalation_precision"], 1)
        self.assertTrue(hitl.report(f, self.rows("b"))["meets_constraints"])
        with self.assertRaises(ValueError):
            hitl.report(f, self.rows("a"))

    def test_bounds_capacity_cost_hard_rules(self):
        rows = self.rows()
        strict = hitl.fit(rows, "p1", max_escaped_error=0.01, use_upper_bound=True)
        self.assertEqual(strict["status"], "infeasible")
        self.assertEqual(hitl.decide(strict, "x", 0, False, "p1")["action"], "escalate")
        cap = hitl.fit(rows, "p1", max_escaped_error=0.0, capacity=0.1)
        self.assertEqual(cap["status"], "infeasible")
        rows[0]["hard_rule"] = True
        rows[0]["is_error"] = True
        c = hitl.fit(rows, "p1", max_escaped_error=None, review_cost=1, error_cost=10)
        self.assertEqual(c["strategy"], "min_cost")
        self.assertAlmostEqual(c["threshold"], .8)
        d = hitl.decide(c, "x", .01, True, "p1")
        self.assertEqual(d["reason"], "hard_rule")
        self.assertEqual(hitl.decide(c, "x", .01, False, "p2")["reason"], "stale_threshold_refit_required")
        with self.assertRaises(ValueError):
            hitl.runtime_risk({"gold": 1}, {"flag": 1})
        self.assertEqual(hitl.runtime_risk({}, {"flag": 1}), 1)

    def test_audit(self):
        f = hitl.fit(self.rows(), "p1", max_escaped_error=0, audit_rate=1)
        self.assertEqual(hitl.decide(f, "x", 0, False, "p1")["action"], "audit")


class Cli(unittest.TestCase):
    def test_demo_and_cli(self):
        with tempfile.TemporaryDirectory() as d:
            s = run_example(d)
            self.assertTrue(s["synthetic"])
            self.assertGreater(s["blind_test"]["final_outcome"], s["blind_test"]["baseline_outcome"])
            p = Path(d) / "spec.json"
            p.write_text(json.dumps(make_spec()))
            r = subprocess.run([sys.executable, str(SCRIPTS / "cli.py"), "validate", "--spec", str(p)],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)

    def test_core_imports_without_optional_libraries(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import cli; "
                "assert 'mlflow' not in sys.modules and 'deepeval' not in sys.modules")
        r = subprocess.run([sys.executable, "-c", code, str(SCRIPTS)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


class OptionalAdapters(unittest.TestCase):
    def test_deepeval(self):
        try:
            from deepeval.test_case import LLMTestCase
        except ImportError:
            self.skipTest("deepeval not installed")
        from evaldesign.adapters import deepeval_metric
        s, r = record()
        m = deepeval_metric(s, "run")
        tc = LLMTestCase(input="synthetic", actual_output="synthetic", metadata={"eval_record": r})
        self.assertEqual(m.measure(tc), 1.0)
        r["checks"]["normalize.schema"] = False
        tc = LLMTestCase(input="synthetic", actual_output="synthetic", metadata={"eval_record": r})
        self.assertEqual(asyncio.run(m.a_measure(tc)), 0.0)
        self.assertFalse(m.is_successful())

    def test_mlflow(self):
        try:
            import mlflow
        except ImportError:
            self.skipTest("mlflow not installed")
        from evaldesign.adapters import annotate_mlflow_trace, log_mlflow, mlflow_scorer
        s, r = record()
        with tempfile.TemporaryDirectory() as d:
            previous = mlflow.get_tracking_uri()
            try:
                try:
                    import sqlalchemy  # noqa: F401
                    uri = "sqlite:///" + os.path.join(d, "mlflow.db")
                except ImportError:
                    uri = "file://" + os.path.join(d, "mlruns")
                mlflow.set_tracking_uri(uri)
                eid = mlflow.create_experiment("test", artifact_location="file://" + os.path.join(d, "art"))
                mlflow.set_experiment(experiment_id=eid)
                fb = mlflow_scorer(s, "run")(outputs=r)
                self.assertEqual(fb[0].value, 1.0)
                res = evaluate(s, r, "run")
                rid = log_mlflow([res])
                self.assertEqual(mlflow.get_run(rid).data.metrics["reward_mean"], 1.0)
                with mlflow.start_span(name="pair") as span:
                    tid = span.trace_id
                if hasattr(mlflow, "flush_trace_async_logging"):
                    mlflow.flush_trace_async_logging()
                annotate_mlflow_trace(tid, res)
                t = mlflow.get_trace(tid)
                self.assertEqual(t.info.tags["eval_run_id"], "run")
                self.assertEqual(len(t.info.assessments), 4)
            finally:
                mlflow.set_tracking_uri(previous)


class EvidenceAudit(unittest.TestCase):
    def test_corruptions(self):
        from evaldesign.evidence import audit

        source = dict(source_id="s", url="https://example.org/doc", excerpt="A supplies B",
                      verified=True, illustrative=False, stance="supports")
        claim = dict(inferred=False, evidence=[source])
        run = dict(tasks=["t", "missing"], documents=[dict(task_id="t", source_id="s")],
                   claims=[claim], cost=4)
        self.assertEqual(audit(run)["cost_per_backed_claim"], 4)
        self.assertEqual(audit(run)["task_hit_rate"], 0.5)
        for change in [dict(verified=False), dict(illustrative=True), dict(excerpt=" "),
                       dict(source_id="absent"), dict(url=""), dict(entailed=False)]:
            claim["evidence"] = [dict(source, **change)]
            self.assertEqual(audit(run)["backed"], 0, change)
        claim["evidence"] = [source, dict(source, stance="contradicts")]
        self.assertEqual(audit(run)["backed"], 0)
        claim["inferred"] = True
        self.assertIsNone(audit(run)["evidence_backed_rate"])

    def test_optional_schemes_and_cli_entry_point(self):
        from evaldesign.cli import main as cli_main
        from evaldesign.evidence import audit

        source = dict(source_id="ed-1", url="edital://chamada-01/secao-2", excerpt="Limite de R$ 100k",
                      verified=True, illustrative=False, stance="supports")
        run = dict(tasks=["t1"], documents=[dict(task_id="t1", source_id="ed-1")],
                   claims=[dict(evidence=[source])])
        self.assertEqual(audit(run)["backed"], 0)
        self.assertEqual(audit(run, allowed_schemes=("https", "http", "edital"))["backed"], 1)

        bad_http = dict(source, url="http://")
        run_bad = dict(tasks=["t1"], documents=[dict(task_id="t1", source_id="ed-1")],
                       claims=[dict(evidence=[bad_http])])
        self.assertEqual(audit(run_bad, allowed_schemes=("https", "http", "edital"))["backed"], 0)

        spec_path = str(Path(__file__).resolve().parents[2] / "assets" / "synthetic-spec.json")
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(cli_main(["validate", "--spec", spec_path]), 0)
        self.assertTrue(json.loads(buf.getvalue())["valid"])


if __name__ == "__main__":
    unittest.main()
