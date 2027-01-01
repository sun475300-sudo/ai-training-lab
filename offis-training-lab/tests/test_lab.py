"""시험판 구조 점검: 42 ID 일치, 모의 시험 봉인, split 누수 없음, human_verified 0건."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lab  # noqa: E402


def _profiles():
    return lab.parse_profiles(lab.directory_text())


def test_42_ids_match_directory():
    profiles = _profiles()
    assert len(profiles) == 42
    assert len({p["role_id"] for p in profiles}) == 42
    assert {p["role_id"] for p in profiles} == set(lab.MOCK)
    assert all(p["input"] and p["deliverable"] and p["review"] for p in profiles)


def test_mock_exams_sealed():
    profiles = _profiles()
    samples, exams = lab.build(profiles)
    assert len(exams) == 42 and all(e["split"] == "exam" for e in exams)
    assert all(e["sample_id"] == f"mock-{i:02d}" for i, e in enumerate(exams, 1))
    assert not any(s["input"] in {e["input"] for e in exams} for s in samples)


def test_no_split_leakage_by_family():
    profiles = _profiles()
    samples, _ = lab.build(profiles)
    fam: dict[str, set[str]] = {}
    for s in samples:
        fam.setdefault(s["scenario_family"], set()).add(s["split"])
    assert all(len(v) == 1 for v in fam.values())


def test_nothing_claims_human_verified():
    profiles = _profiles()
    samples, exams = lab.build(profiles)
    assert all(not r["human_verified"] for r in samples + exams)


def test_reported_metrics_are_flagged_synthetic():
    m = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    assert m["human_verified_count"] == 0
    assert m["heads"] == 42
    assert "합성" in m["disclaimer"]
    assert {"val", "internal_test", "mock_exam"} <= set(m["metrics"])
    assert "per_role" not in m["metrics"]["mock_exam"], "직무별 수치는 per_role_exam.csv에 둔다"

    rows = (ROOT / "results" / "per_role_exam.csv").read_text(encoding="utf-8").strip().splitlines()
    assert rows[0] == "role_id,precision,recall,f1"
    assert len(rows) == 43  # 42직무 + 머리글
    zero = sum(1 for r in rows[1:] if r.endswith(",0.0,0.0,0.0"))
    assert zero == 22, f"recall 0 직무 수: {zero}"
