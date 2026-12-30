"""Offis 42직무 분류 시험판: Directory.ts 파싱 → 합성 샘플 → 42헤드 로지스틱 → 평가.

주의: 여기서 만드는 학습 샘플은 템플릿으로 찍어낸 합성 문장이며, 사람이 검토한
실사용 정답은 0건이다. 점수는 이 템플릿을 얼마나 잘 가르는지만 보여 준다.

실행: python scripts/lab.py [Directory.ts 경로]
"""
from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
OFFIS_COMMIT = "96dd195a35db7e0ef10247ca33936b4161d243ce"
SRC_URL = f"https://raw.githubusercontent.com/sun475300-sudo/offis/{OFFIS_COMMIT}/src/agent/Directory.ts"
DIR_SHA256 = "57188bcae43b5e2633f99c130518af0d474a05a4058a71bbfc4be91bdeed6498"

# 사용자가 준 번호 1~42 순서 그대로. role_id → 독립 모의 시험 질문
MOCK = {
    "sunwoo": "내일 오전 병원과 오후 상담이 겹치는지 보고 먼저 처리할 연락 정해줘",
    "pm-1": "세 명 개발자가 모바일 버전 출시를 준비 중이니 업무 진척과 지연 위험을 정리해",
    "pm-2": "회의 녹취 메모에서 실제 의결사항과 추가 검토만 분리",
    "followup": "지난주 약속 중 답변 안 온 건과 처리 끝난 건을 구별해",
    "review-architect": "세 사람이 작성 검수 총괄을 나눠서 결과를 합칠 구조를 그려줘",
    "pm-3": "출시 전에 반드시 들어갈 기능과 나중으로 미룰 기능을 구분해",
    "research": "제공한 논문 세 편에서 각 주장과 이를 지지하는 근거 페이지를 찾아 정리",
    "be-3": "지난 달 A제품 가격과 이번 달 가격이 달라진 부분 표시",
    "qa-4": "새 서비스 아이디어가 틀릴 가능성을 확인할 방법과 판정 기준을 제시",
    "trends": "이번 주 기술 기사에서 새로 등장한 흐름을 날짜와 출처별로 요약",
    "be-1": "저장 버튼을 두 번 누르면 데이터 중복되는 오류를 수정할 코드 제안",
    "qa-1": "변경된 코드 줄을 검토하고 숨은 버그나 회귀 가능성을 적어",
    "be-6": "처음 설치하는 독자를 위한 실행 명령과 사용법을 작성",
    "be-2": "결제 조회 API의 요청 응답과 오류 계약을 정의해",
    "qa-3": "요구조건 목록과 실제 시험 로그를 대조해 통과한 항목을 표시",
    "fe-1": "휴대폰에서도 잘 보이는 소개 페이지 HTML CSS를 만들어",
    "ds-1": "디자인한 버튼의 기본 로딩 비활성 오류 상태를 개발자가 구현할 수 있게 명세",
    "ds-2": "화면 사용자 경험에서 불편한 부분을 우선순위별로 제안",
    "fe-4": "사이트를 키보드만으로 쓸 수 있는지와 대비 기준을 검토",
    "ds-4": "2D 게임 캐릭터와 배경의 색상 규칙과 그래픽 방향을 정해",
    "fe-5": "사진 자료를 플랫폼 크기에 잘라 쓰고 캡션 및 파일 정리 규칙을 만들자",
    "avatar": "개인 프로필용 아바타의 얼굴 표정과 스타일 가이드를 작성",
    "ds-3": "서비스를 소개하는 광고 메시지와 캠페인 원고를 만들어",
    "qa-2": "이 보고서 문장을 자연스럽고 짧게 다듬되 뜻은 그대로",
    "fe-6": "인터뷰 영상 중 재미있는 20초 구간과 자막을 타임코드로 뽑아",
    "do-4": "인스타그램과 블로그에 올릴 게시물 카피와 일정 초안을 추천",
    "fe-2": "독자의 검색 의도에 맞춘 블로그 키워드와 글 목차를 제안",
    "do-2": "브랜드에 대한 온라인 반응을 긍정 부정 유형으로 분류하고 확인 필요 표시",
    "fe-3": "방문 대비 가입률을 높이기 위한 실험 가설과 측정 지표 정리",
    "be-5": "페이지별 검색 노출 개선 항목과 현재 순위 점검표 작성",
    "partners": "행사 공동 주최 후보와 서로 얻는 효과를 비교해 제안",
    "leads": "공개 홈페이지를 참고한 기업 후보 중 연락 대상으로 검토할 표를 만들어",
    "coach": "익명 상담 기록을 읽고 질문 방식과 다음 대화 스크립트 피드백",
    "analysis": "두 서비스 기능 가격 구매 조건을 나란히 놓고 고객 관점 비교",
    "be-4": "제품 구매를 고려한다는 상담에 답할 문안을 만들어",
    "do-1": "비품 배송 일정과 사무실 시설 점검 할 일을 정리",
    "events": "초청된 세미나에 갈지 시간과 비용을 비교해 검토",
    "do-3": "사용하지 않는 구독 서비스의 월 청구액을 합산하고 절감 후보를 보여줘",
    "hiring": "지원자와 면접관이 가능한 시간 중 겹치는 슬롯을 찾아 안내 초안",
    "talent": "사람이 판단할 수 있도록 익명 이력 요건과 공고 기준을 대조",
    "home": "오늘 집에서 해야 할 심부름과 장보기 시간을 정리",
    "plants": "화분의 흙이 촉촉하고 며칠 전 물을 줬다면 확인할 점을 적어",
}
SPLITS = ("train", "train", "train", "train", "val", "test")
TEMPLATES = [
    "{a} 상황인데 {b} 기준으로 정리해줘",
    "요청: {c}. {d} 형태로 초안 작성",
    "{b} 확인해서 {e} 결과물 만들어줘",
    "{a} 관련 문의야. {d} 기준을 알려줘",
    "{c}에 맞는 {e} 작업 부탁해",
    "{b} 점검하고 {a} 내용을 표로 정리해줘",
]
POS_WEIGHT, LR, PATIENCE, MAX_EPOCHS, THRESH = 8.0, 1.0, 40, 2000, 0.15


def parse_profiles(text: str) -> list[dict]:
    def args(p: str) -> list[str]:
        out, cur, depth, q = [], "", 0, False
        for c in p:
            if q:
                cur += c
                if c == "'":
                    q = False
            elif c == "'":
                q = True
                cur += c
            elif c in "[{(":
                depth += 1
                cur += c
            elif c in "]})" and depth:
                depth -= 1
                cur += c
            elif c == "," and depth == 0:
                out.append(cur.strip())
                cur = ""
            else:
                cur += c
        return out

    rows = []
    for p in re.split(r"\n  profile\('", text)[1:]:
        v = [x.strip("'") for x in args("'" + p)[:8]]
        rows.append(dict(zip(("role_id", "category", "title", "specialty", "input", "deliverable", "review", "example"), v)))
    return rows


def build(profiles: list[dict]) -> tuple[list[dict], list[dict]]:
    samples, exams = [], []
    for i, p in enumerate(profiles, 1):
        rid = p["role_id"]
        exams.append({"sample_id": f"mock-{i:02d}", "role_id": rid, "scenario_family": "모의시험",
                      "input": MOCK[rid], "rubric": p["review"], "source": "사용자 제공 모의 시험 질문",
                      "split": "exam", "human_verified": False})
        for k, tpl in enumerate(TEMPLATES):
            text = tpl.format(a=p["specialty"], b=p["review"], c=p["input"], d=p["deliverable"], e=p["title"])
            samples.append({"sample_id": f"tmpl-{rid}-{k + 1}", "role_id": rid, "scenario_family": f"tpl-{k + 1}",
                            "input": text, "expected_output": f"{p['deliverable']} 초안", "rubric": p["review"],
                            "source": "템플릿 합성 (Directory 필드 조합, 실사용 데이터 아님)",
                            "split": SPLITS[k], "human_verified": False})
    return samples, exams


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def bce(z, y):
    p = np.clip(sigmoid(z), 1e-9, 1 - 1e-9)
    return float((-(y * np.log(p)) * POS_WEIGHT - (1 - y) * np.log(1 - p)).sum(axis=1).mean())


def train(Xtr, Ytr, Xva, Yva, seed=42):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, size=(Xtr.shape[1], 42)).astype(np.float32)
    b = np.zeros(42, dtype=np.float32)
    best = (float("inf"), 0, W.copy(), b.copy())
    curve, wait = [], 0
    for epoch in range(1, MAX_EPOCHS + 1):
        P = sigmoid(Xtr @ W + b)
        G = np.where(Ytr > 0, (P - Ytr) * POS_WEIGHT, P - Ytr) / len(Xtr)
        W -= LR * (Xtr.T @ G)
        b -= LR * G.sum(axis=0)
        curve.append({"epoch": epoch, "train_loss": round(bce(Xtr @ W + b, Ytr), 5),
                      "val_loss": round(bce(Xva @ W + b, Yva), 5)})
        if curve[-1]["val_loss"] < best[0] - 1e-6:
            best, wait = (curve[-1]["val_loss"], epoch, W.copy(), b.copy()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    return {"loss": best[0], "epoch": best[1], "W": best[2], "b": best[3]}, curve, epoch


def evaluate(P, rows, idx, thr=THRESH):
    y = np.array([idx[r["role_id"]] for r in rows])
    top = np.argsort(-P, axis=1)[:, :3]
    pred = np.where(P.max(axis=1) >= thr, P.argmax(axis=1), -1)
    inv = {v: k for k, v in idx.items()}
    per = {}
    for j in range(42):
        tp = int(((pred == j) & (y == j)).sum())
        fp = int(((pred == j) & (y != j)).sum())
        fn = int(((pred != j) & (y == j)).sum())
        pr, rc = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
        per[inv[j]] = {"precision": round(pr, 3), "recall": round(rc, 3),
                       "f1": round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0}
    cm = np.zeros((42, 43), dtype=int)
    for yy, pp in zip(y, pred):
        cm[yy, 42 if pp == -1 else pp] += 1
    f1 = [v["f1"] for v in per.values()]
    return {"n": len(rows), "top1_acc": round(float((top[:, 0] == y).mean()), 4),
            "top3_acc": round(float((top == y[:, None]).any(axis=1).mean()), 4),
            "macro_f1": round(float(np.mean(f1)), 4), "abstain": int((pred == -1).sum()),
            "threshold": thr, "per_role": per, "_cm": cm}


def keyword_baseline(rows, profiles):
    toks = lambda s: {s[i:i + 2] for i in range(len(s) - 1)}  # noqa: E731
    kw = {p["role_id"]: {w for w in (p["title"] + " " + p["specialty"] + " " + p["input"] + " " +
                                     p["deliverable"] + " " + p["review"]).split() for w in {w, *toks(w)} - {""}}
          for p in profiles}
    hit = 0
    for r in rows:
        q = {w for w in r["input"].split() for w in {w, *toks(w)} - {""}}
        hit += max(kw, key=lambda k: len(q & kw[k]) / len(kw[k]) ** 0.5) == r["role_id"]
    return {"n": len(rows), "top1_acc": round(hit / len(rows), 4)}


def directory_text(path: pathlib.Path | None = None) -> str:
    """Offis Directory.ts 스냅샷을 읽는다. 없으면 고정 커밋에서 받아 SHA-256을 확인한다."""
    path = path or ROOT / "data" / "Directory.ts"
    if not path.exists():
        import urllib.request
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SRC_URL, path)
    text = path.read_text(encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if sha != DIR_SHA256:
        raise SystemExit(f"Directory.ts 스냅샷 불일치: {sha} (기대 {DIR_SHA256})")
    return text


def main(src: str | None) -> None:
    text = directory_text(pathlib.Path(src) if src else None)
    profiles = parse_profiles(text)
    ids = [p["role_id"] for p in profiles]
    assert len(profiles) == 42 and set(ids) == set(MOCK), f"42 ID 불일치: {len(profiles)}"
    samples, exams = build(profiles)
    assert all(not r["human_verified"] for r in samples + exams)

    idx = {rid: i for i, rid in enumerate(ids)}
    Y = lambda rows: np.array([[r["role_id"] == rid for rid in ids] for r in rows], dtype=np.float32)  # noqa: E731
    tr = [r for r in samples if r["split"] == "train"]
    va = [r for r in samples if r["split"] == "val"]
    te = [r for r in samples if r["split"] == "test"]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    X = lambda rows: vec.transform([r["input"] for r in rows]).toarray().astype(np.float32)  # noqa: E731
    Xtr = vec.fit_transform([r["input"] for r in tr]).toarray().astype(np.float32)

    model, curve, epochs = train(Xtr, Y(tr), X(va), Y(va))
    side = ROOT / "results"
    side.mkdir(exist_ok=True)
    res = {"val": evaluate(sigmoid(X(va) @ model["W"] + model["b"]), va, idx),
           "internal_test": evaluate(sigmoid(X(te) @ model["W"] + model["b"]), te, idx),
           "mock_exam": evaluate(sigmoid(X(exams) @ model["W"] + model["b"]), exams, idx)}
    # 검증이 전부 만점이라 임계값을 검증으로 고를 수 없다. 0.15는 시험지를 보기 전에
    # 정해 둔 안전 기본값(자동 배정 억제)이며 시험지로 조정하지 않았다. 비교용으로 무임계값도 남긴다.
    res["mock_exam_no_threshold"] = evaluate(sigmoid(X(exams) @ model["W"] + model["b"]), exams, idx, 0.0)
    base = {k: keyword_baseline(rows, profiles) for k, rows in
            {"val": va, "internal_test": te, "mock_exam": exams}.items()}
    out = {"disclaimer": "템플릿 합성 문장 기준 참고치. 사람 검토 실사용 정답 0건. 실운영 정확도 아님.",
           "offis_commit": OFFIS_COMMIT, "directory_sha256": hashlib.sha256(text.encode()).hexdigest(),
           "heads": 42, "feature_dim": int(Xtr.shape[1]), "epochs": epochs, "best_epoch": model["epoch"],
           "max_epochs": MAX_EPOCHS, "human_verified_count": 0,
           "metrics": {k: {kk: vv for kk, vv in v.items() if kk not in ("_cm", "per_role")}
                       for k, v in res.items()},
           "keyword_baseline": base}
    (side / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with (side / "per_role_exam.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["role_id", "precision", "recall", "f1"])  # 모의 시험, thr=0.15 기준
        for rid in ids:
            v = res["mock_exam"]["per_role"][rid]
            w.writerow([rid, v["precision"], v["recall"], v["f1"]])
    with (side / "confusion_matrix_exam.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true", "pred", "count"])  # 희소 형식: 0이 아닌 칸만
        for i, rid in enumerate(ids):
            for j, n in enumerate(res["mock_exam"]["_cm"][i]):
                if n:
                    w.writerow([rid, "미분류" if j == 42 else ids[j], int(n)])
    for k in ("val", "internal_test", "mock_exam", "mock_exam_no_threshold"):
        m = res[k]
        print(f"{k:14s} n={m['n']} top1={m['top1_acc']} top3={m['top3_acc']} macroF1={m['macro_f1']} abstain={m['abstain']}")
    print("exam_no_thr     top1={top1_acc} top3={top3_acc} macroF1={macro_f1} abstain={abstain}".format(**res["mock_exam_no_threshold"]))
    print("baseline", base)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
