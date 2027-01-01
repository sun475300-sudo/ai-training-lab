"""Offis와 주고받는 읽기 전용 상태 파일과 로컬 연결 확인.

Lab은 `results/lab-status.json`에 지금까지의 학습 기록 요약을 원자적으로 쓴다.
Offis는 이 파일을 읽어 화면에 보여 준다. 반대 방향으로 Lab은 Offis의 로컬
상태 API(`/api/offis/status`)만 짧게 확인한다. 외부 주소로는 요청하지 않는다.
"""
import json
import os
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from games import GAMES, METHOD_NAMES

SCHEMA_VERSION = 1
FILE_NAME = "lab-status.json"
RUN_LIMIT = 12
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def status_path(store):
    return store.results / FILE_NAME


def _number(value):
    """DB 값이 NULL이거나 계산 불가(NaN)면 그대로 None으로 보낸다. 0으로 바꾸지 않는다."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def collect(store, run_limit=RUN_LIMIT):
    """DB에서 최근 실행 요약만 읽는다. 학습 기록이나 저장본은 바꾸지 않는다."""
    runs = []
    for run in store.runs(run_limit):
        game = GAMES.get(run["game"])
        if game is None:  # 알 수 없는 과제가 적힌 기록은 내보내지 않는다
            continue
        runs.append({
            "id": int(run["id"]),
            "game": run["game"],
            "gameTitle": game.TITLE,
            "method": run["method"],
            "methodTitle": METHOD_NAMES.get(run["method"], run["method"]),
            "characters": int(run["characters"]),
            "gen": int(run["gen"]),
            "targetGens": int(run["target_gens"]),
            "scoreName": game.SCORE_NAME,
            "isRate": game.SCORE_NAME == "정답률",
            "unit": game.UNIT,
            "score": _number(run["final_mean"]),
            "best": _number(run["best"]),
            "practice": int(run["practice"]),
            "startedAt": run["started_at"],
            "elapsed": _number(run["elapsed"]),
        })
    return {
        "schemaVersion": SCHEMA_VERSION,
        "source": "results/training.db",
        "publishedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runs": runs,
    }


def publish(store):
    """상태 파일을 원자적으로 바꾼다. 실패하면 기존 파일을 그대로 남긴다."""
    body = collect(store)
    target = status_path(store)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, target)
    return target


def local_offis_url(url):
    """Offis 주소는 로컬 HTTP만 허용한다. 외부로 기록을 보내지 않는다."""
    if not url:
        return None
    parts = urlsplit(url)
    if (parts.scheme != "http" or parts.hostname not in LOCAL_HOSTS or parts.path not in ("", "/")
            or parts.username is not None or parts.password is not None or parts.query or parts.fragment):
        raise ValueError("Offis 주소는 http://127.0.0.1:<포트> 형식의 로컬 주소만 쓸 수 있습니다.")
    return f"{parts.scheme}://{parts.netloc}"


def offis_status(url, timeout=1.5):
    """Offis 로컬 서버의 공개 설정 상태만 확인한다. 응답 본문의 키·모델 외 내용은 쓰지 않는다."""
    base = local_offis_url(url)
    if base is None:
        return {"reachable": False, "error": "Offis 주소가 설정되지 않았습니다."}
    request = urllib.request.Request(base + "/api/offis/status", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
    except Exception as error:  # 연결 거부, 시간 초과, 잘못된 JSON
        return {"reachable": False, "error": f"Offis에 연결하지 못했습니다 ({type(error).__name__})."}
    if not isinstance(data, dict) or not isinstance(data.get("configured"), bool):
        return {"reachable": False, "error": "Offis 상태 응답 형식이 올바르지 않습니다."}
    return {
        "reachable": True,
        "configured": data["configured"],
        "provider": data.get("provider") if isinstance(data.get("provider"), str) else None,
        "model": data.get("model") if isinstance(data.get("model"), str) else None,
    }


def report(store, offis_url=None):
    body = collect(store)
    body["offis"] = offis_status(offis_url) if offis_url else None
    return body
