"""Duplicate detection, contamination, the tripwire, and selection."""

from __future__ import annotations

import pytest

from cooperative_distillation.algorithms.contamination import (ContaminationChecker,
                                                               HiddenPoolLeak, LeakGuard)
from cooperative_distillation.algorithms.dedup import (diversity_report,
                                                       find_duplicate_clusters,
                                                       greedy_deduplicate)
from cooperative_distillation.algorithms.fingerprint import (ast_fingerprint,
                                                             canonical_code, containment,
                                                             node_profile, signature_of)
from cooperative_distillation.algorithms.quality import (decisive_items,
                                                         judge_calibration,
                                                         memorisation_report)
from cooperative_distillation.algorithms.selection import (Candidate, curriculum_order,
                                                           max_min_diversify,
                                                           select_examples)


def test_ast_fingerprint_ignores_names_and_literals():
    a = "def f(x):\n    return x + 1\n"
    b = "def totally_different(value):\n    return value + 99\n"
    assert ast_fingerprint(a) == ast_fingerprint(b)


def test_ast_fingerprint_separates_different_programs():
    a = "def f(x):\n    return x + 1\n"
    b = "def f(x):\n    return x * 1\n"
    assert ast_fingerprint(a) != ast_fingerprint(b)


def test_ast_fingerprint_ignores_docstrings_and_comments():
    a = "def f(x):\n    \"\"\"doc\"\"\"\n    return x\n"
    b = "def f(x):\n    # comment\n    return x\n"
    assert ast_fingerprint(a) == ast_fingerprint(b)


def test_canonical_code_returns_none_for_unparseable_input():
    assert canonical_code("def f(:\n") is None
    assert ast_fingerprint("def f(:\n") is None


def test_node_profile_marks_a_bare_except():
    profile = node_profile("try:\n    pass\nexcept:\n    pass\n")
    assert profile.get("marker:bare_except") == 1
    targeted = node_profile("try:\n    pass\nexcept ValueError:\n    pass\n")
    assert "marker:bare_except" not in targeted
    assert targeted.get("except:ValueError") == 1


def test_containment_is_asymmetric():
    short = {"a b", "b c"}
    long = {"a b", "b c", "c d", "d e", "e f"}
    assert containment(short, long) == 1.0
    assert containment(long, short) == pytest.approx(0.4)


def test_near_duplicates_are_clustered():
    sigs = [signature_of("A", "fix the parser", "def f(s):\n    return int(s)\n"),
            signature_of("B", "fix the parser", "def g(t):\n    return int(t)\n"),
            signature_of("C", "sort the rows by date",
                         "def h(rows):\n    return sorted(rows, key=lambda r: r[1])\n")]
    clusters, pairs = find_duplicate_clusters(sigs, threshold=0.8)
    members = {m for c in clusters for m in c.members}
    assert members == {"A", "B"}
    assert any(p["reason"] == "ast" for p in pairs)


def test_diversity_report_flags_a_redundant_dataset():
    sigs = [signature_of("E%d" % i, "fix it", "def f(s):\n    return int(s)\n")
            for i in range(10)]
    report = diversity_report(sigs)
    assert report.passed is False
    assert report.effective_size == pytest.approx(1.0)
    assert report.largest_cluster_share == pytest.approx(1.0)


def test_diversity_report_passes_a_varied_dataset():
    bodies = ["return int(s)", "return s.strip()", "return len(s)", "return s[::-1]",
              "return s.upper()", "return s.split(',')", "return float(s)",
              "return s.encode()", "return bool(s)", "return hash(s)",
              "return s.count('a')", "return s.replace('a','b')"]
    sigs = [signature_of("E%d" % i, "task number %d about %s" % (i, body),
                         "def f%d(s):\n    %s\n" % (i, body))
            for i, body in enumerate(bodies)]
    report = diversity_report(sigs, min_effective_size=10)
    assert report.passed is True, report.violations
    assert report.effective_size >= 10


def test_greedy_deduplicate_keeps_one_per_group():
    sigs = [signature_of("A", "x", "def f(s):\n    return int(s)\n"),
            signature_of("B", "x", "def g(t):\n    return int(t)\n"),
            signature_of("C", "y", "def h(u):\n    return len(u)\n")]
    assert greedy_deduplicate(sigs) == ["A", "C"]


def test_contamination_detects_an_exact_and_a_structural_copy():
    checker = ContaminationChecker().add_pool(
        "hidden_test", [("H1", "compute the median",
                         "def med(x):\n    return sorted(x)[len(x)//2]\n")])
    report = checker.check([
        ("T1", "compute the median", "def med(x):\n    return sorted(x)[len(x)//2]\n"),
        ("T2", "compute the median", "def middle(v):\n    return sorted(v)[len(v)//2]\n"),
        ("T3", "reverse a string", "def rev(s):\n    return s[::-1]\n")])
    assert "T1" in report.blocked_keys
    assert "T2" in report.blocked_keys
    assert "T3" not in report.blocked_keys
    assert report.clean is False


def test_advisory_pools_do_not_block():
    checker = ContaminationChecker().add_pool(
        "development", [("D1", "compute the median",
                         "def med(x):\n    return sorted(x)[len(x)//2]\n")],
        blocking=False)
    report = checker.check([("T1", "compute the median",
                             "def med(x):\n    return sorted(x)[len(x)//2]\n")])
    assert report.blocked_keys == []
    assert report.advisory_keys == ["T1"]
    assert report.clean is True


def test_leakguard_refuses_to_send_protected_content():
    guard = LeakGuard(n=6).protect(
        ["the student must handle an unknown key without swallowing it"]
    ).allow(["some ordinary shared boilerplate text here"]).finalise()
    guard.assert_clean("a completely unrelated prompt about sorting")
    with pytest.raises(HiddenPoolLeak):
        guard.assert_clean("prefix the student must handle an unknown key without "
                           "swallowing it suffix")


def test_leakguard_allows_shared_boilerplate():
    shared = "def normalise(value):\n    try:\n        return int(value)\n"
    guard = LeakGuard(n=5).protect([shared + "    except ValueError:\n        return 0\n"])
    guard.allow([shared]).finalise()
    guard.assert_clean(shared)


def test_leakguard_is_inert_before_it_is_built():
    assert LeakGuard().scan("anything at all whatsoever") == []


def test_memorisation_detects_a_verbatim_and_a_structural_copy():
    target = "def f(s):\n    try:\n        return int(s)\n    except ValueError:\n        return 0\n"
    report = memorisation_report(
        [{"item_id": "a", "code": target},
         {"item_id": "b", "code": "def g(t):\n    return len(t)\n"}],
        [target])
    assert report.per_item[0]["structural_match"] is True
    assert report.per_item[1]["structural_match"] is False
    assert report.copy_rate == pytest.approx(0.5)


def test_judge_calibration_downweights_a_disagreeing_teacher():
    good = judge_calibration([True] * 9 + [False] * 9, [True] * 9 + [False] * 9)
    assert good.kappa == pytest.approx(1.0)
    assert good.weight == pytest.approx(1.0)
    bad = judge_calibration([True] * 18, [True] * 9 + [False] * 9)
    assert bad.weight == 0.0
    assert bad.trustworthy is False
    assert "not used as evidence" in bad.note


def test_decisive_items_flags_a_concentrated_effect():
    before = [0.0] * 40
    after = [1.0, 1.0] + [0.0] * 38
    out = decisive_items(before, after, ["T%d" % i for i in range(40)])
    assert out["decisive_count"] == 2
    assert out["decisive_share"] == pytest.approx(0.05)
    assert out["items"] == ["T0", "T1"]


def test_selection_respects_quotas_and_spreads_difficulty():
    sigs = [signature_of("C%d" % i, "task %d" % i,
                         "def f%d(x):\n    return x + %d\n" % (i, i))
            for i in range(24)]
    buckets = ["direct_solution", "error_correction", "counterexample", "transfer"]
    candidates = [Candidate("C%d" % i, buckets[i % 4], 1 + i % 4, sigs[i],
                            cluster="FC-%03d" % (1 + i % 3))
                  for i in range(24)]
    quotas = {"direct_solution": 2, "error_correction": 4, "counterexample": 3,
              "transfer": 1}
    result = select_examples(candidates, quotas)
    assert result.per_bucket == quotas
    assert len(result.selected) == sum(quotas.values())
    assert len(result.coverage["difficulty"]) >= 2
    assert result.trace and result.trace[0]["marginal_gain"] is not None


def test_selection_reports_a_shortfall_instead_of_inventing_examples():
    sigs = [signature_of("C%d" % i, "t%d" % i, "def f%d(x):\n    return %d\n" % (i, i))
            for i in range(3)]
    candidates = [Candidate("C%d" % i, "transfer", 2, sigs[i]) for i in range(3)]
    result = select_examples(candidates, {"transfer": 10})
    assert len(result.selected) == 3
    assert result.shortfall == {"transfer": 7}


def test_max_min_diversify_picks_distinct_items():
    sigs = [signature_of("A", "x", "def f(a):\n    return 1\n"),
            signature_of("B", "x", "def g(b):\n    return 1\n"),
            signature_of("C", "totally other", "class K:\n    pass\n")]
    candidates = [Candidate(k, "transfer", 2, s)
                  for k, s in zip("ABC", sigs)]
    assert set(max_min_diversify(candidates, 2)) == {"A", "C"}


def test_curriculum_order_interleaves_types_within_a_difficulty_tier():
    items = [{"example_type": t, "difficulty": d}
             for d in (1, 2) for t in ("a", "a", "b", "b")]
    order = curriculum_order(items, revisit_hard=False)
    assert len(order) == len(items)
    assert sorted(order) == list(range(len(items)))
    first_tier = [items[i]["example_type"] for i in order[:4]]
    assert first_tier[0] != first_tier[1]        # interleaved, not blocked
