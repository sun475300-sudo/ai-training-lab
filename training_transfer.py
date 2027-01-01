"""AI Training Lab 학습 기록 이동 도구. 프로젝트 루트에서 실행한다."""
import argparse
import hashlib
import os
import pickle
import shutil
import sqlite3
import tempfile
import zipfile
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime
from pathlib import Path

import torch

from games import GAMES
from learning.session import ROOT, TABLES, RunInUse, Store, columns
from learning.trainer import restore

DB = "results/training.db"
META = "started_at,method,characters,seed,device,target_gens,elapsed,game"
MAX_BYTES = 8 * 1024**3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checkpoint(root, number):
    return root / "checkpoints" / f"run_{number}.pt"


def check_db(db):
    require(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "학습 DB 손상")


def runs(db):
    return list(db.execute(f"SELECT id,{META} FROM runs ORDER BY id"))


def history(db, run):
    game = run["game"]
    fields = ",".join(columns(game)[1:])
    return db.execute(f"SELECT {fields} FROM {TABLES[game]} WHERE run_id=? ORDER BY gen,character",
                      (run["id"],))


def fingerprint(db, root, run, validate=False):
    """번호를 제외한 실행 정보, 전체 기록, 저장본이 일치할 때만 같은 실행이다."""
    number, n = run["id"], run["characters"]
    path = checkpoint(root, number)
    require(path.is_file(), f"#{number} 저장본 누락")
    digest = hashlib.sha256(repr(tuple(run)[1:]).encode())
    count = 0
    for row in history(db, run):
        if validate:
            require(tuple(row)[:2] == divmod(count, n) and all(type(v) is int for v in row),
                    f"#{number} 세대 또는 캐릭터 기록 오류")
        digest.update(repr(tuple(row)).encode())
        count += 1
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if validate:
        require(count and count % n == 0, f"#{number} 기록 불완전")
        try:
            saved = torch.load(path, map_location="cpu", weights_only=True)
        except (EOFError, RuntimeError, pickle.UnpicklingError) as error:
            raise ValueError(f"#{number} 저장본 손상") from error
        state = saved["trainer"]
        gen = count // n - 1
        require((state.get("game", "piano"), state["method"], state["n"], state["seed"], state["gen"]) ==
                (run["game"], run["method"], n, run["seed"], gen) and gen <= run["target_gens"],
                f"#{number} 저장본과 실행 정보 불일치")
        trainer = restore(state, "cpu")
        require(0 <= trainer.step_in_gen <= trainer.steps_per_gen and
                trainer.counts.shape == (n, len(GAMES[run["game"]].FIELDS)) and
                saved["elapsed"] >= 0, f"#{number} 진행 상태 오류")
        # 복원한 메모리 복사본에서 텐서와 옵티마이저가 실제로 작동하는지 확인한다.
        trainer.step()
    return digest.hexdigest()


@contextmanager
def unpack(archive):
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(archive) as z, ExitStack() as stack:
        root = Path(folder)
        entries = z.infolist()
        names = {entry.filename for entry in entries}
        require(len(names) == len(entries) and DB in names, "ZIP 구조 오류 또는 중복 경로")
        require(sum(e.file_size for e in entries) <= MAX_BYTES, "압축 해제 용량 8 GiB 초과")
        for name in names:
            require(not name.startswith("/") and not set(name.split("/")) & {"..", "."}
                    and "\\" not in name and ":" not in name, "잘못된 ZIP 경로")
        # ZIP 경로로 직접 쓰지 않고 필요한 정규 파일 이름만 선택한다.
        def copy(path):
            name = path.relative_to(root).as_posix()
            require(name in names, f"ZIP에 {name} 누락")
            path.parent.mkdir(exist_ok=True)
            with z.open(name) as src, path.open("xb") as dest:
                shutil.copyfileobj(src, dest)

        copy(root / DB)
        db = stack.enter_context(closing(sqlite3.connect((root / DB).as_uri() + "?mode=ro&immutable=1", uri=True)))
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        check_db(db)
        items = runs(db)
        require(items, "가져올 기록이 없습니다.")
        expected = set()
        for run in items:
            number, game = run["id"], run["game"]
            require(type(number) is int and number > 0 and game in GAMES and
                    run["method"] in GAMES[game].METHODS and run["device"] in ("cpu", "cuda")
                    and type(run["characters"]) is int and 1 <= run["characters"] <= 1024
                    and type(run["target_gens"]) is int and run["target_gens"] > 0,
                    f"#{number} 실행 정보 오류")
            path = checkpoint(root, number)
            expected.add(path.relative_to(root).as_posix())
            copy(path)
        require({n for n in names if n.endswith(".pt")} == expected, "DB에 없는 저장본이 있습니다.")
        yield root, db, [(r, fingerprint(db, root, r, True)) for r in items]


@contextmanager
def locked(root):
    if not (root / DB).exists() and any((root / "checkpoints").glob("*.pt")):
        raise ValueError("기존 저장본에 대응하는 DB가 없습니다. 먼저 백업을 복구하세요.")
    store = Store(root)
    with closing(store.db) as db, ExitStack() as locks:
        db.execute("BEGIN IMMEDIATE")
        check_db(db)
        items = runs(db)
        expected = {store.checkpoint_path(run["id"]) for run in items}
        require(not set(store.checkpoints.glob("*.pt")) - expected, "기존 저장본과 DB 충돌. 백업을 확인하세요.")
        for run in items:
            locks.enter_context(store.lock(run["id"]))
            require(store.checkpoint_path(run["id"]).is_file(), f"기존 #{run['id']} 저장본 누락")
        yield db, items


def snapshot(root, prefix):
    folder = root / "results" / "transfers"
    folder.mkdir(exist_ok=True)
    output = folder / f"{prefix}-{datetime.now():%Y%m%d-%H%M%S-%f}.zip"
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        dbfile = Path(temp) / "training.db"
        with closing(sqlite3.connect(root / DB)) as src, closing(sqlite3.connect(dbfile)) as dest:
            src.backup(dest)
            check_db(dest)
        temp_zip = Path(temp) / "snapshot.zip"
        with zipfile.ZipFile(temp_zip, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(dbfile, DB)
            for path in sorted((root / "checkpoints").glob("run_*.pt")):
                z.write(path, path.relative_to(root).as_posix())
        with zipfile.ZipFile(temp_zip) as z:
            require(z.testzip() is None, "백업 파일 검사 실패")
        temp_zip.rename(output)
    return output


def export_zip(root=ROOT):
    with locked(root) as (db, items):
        require(items, "내보낼 기록이 없습니다.")
        require((root / DB).stat().st_size + sum(checkpoint(root, r["id"]).stat().st_size for r in items)
                <= MAX_BYTES, "내보내기 용량 8 GiB 초과")
        for r in items:
            fingerprint(db, root, r, True)
        return snapshot(root, "export")


def merge(archive, root=ROOT, apply=False, confirm=False):
    with unpack(archive) as (src, source, incoming), ExitStack() as stack:
        # 빈 PC에서 미리보기만 할 때는 실제 DB를 만들지 않는다.
        if not apply and not (root / DB).exists() and not (root / "checkpoints").exists():
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        db, local = stack.enter_context(locked(root))
        db.execute("CREATE TABLE IF NOT EXISTS imported_runs(digest TEXT PRIMARY KEY, local_id INTEGER NOT NULL)")
        known = dict(db.execute("SELECT digest,local_id FROM imported_runs JOIN runs ON local_id=runs.id"))
        for r in local:
            known[fingerprint(db, root, r)] = r["id"]
        seq = db.execute("SELECT seq FROM sqlite_sequence WHERE name='runs'").fetchone()
        last = max([seq[0] if seq else 0] + [r["id"] for r in local])
        plan = []
        for run, digest in incoming:
            old = run["id"]
            if digest in known:
                print(f"#{old} → #{known[digest]} (중복, 건너뜀)")
                continue
            last += 1
            require(not os.path.lexists(checkpoint(root, last)), f"기존 저장본 #{last}과 충돌")
            known[digest] = last
            plan.append((run, digest, last))
            print(f"#{old} → #{last}  {run['game']} / {run['method']}")
        print(f"추가 예정 {len(plan)}건, 중복 {len(incoming)-len(plan)}건")
        mapping = {run["id"]: new for run, _, new in plan}
        if not plan or not apply:
            return mapping
        if confirm and input(f"{root / 'results' / 'transfers'}에 백업 후 적용하려면 YES 입력: ").strip() != "YES":
            print("취소했습니다.")
            return {}
        print("자동 백업", snapshot(root, "backup"))
        # SQLite가 디스크 오류로 스스로 롤백해도 이미 쓴 파일은 제거해야 한다.
        created = []
        committing = False
        try:
            for run, digest, new in plan:
                path = checkpoint(root, new)
                with checkpoint(src, run["id"]).open("rb") as reader, path.open("xb") as writer:
                    created.append(path)
                    shutil.copyfileobj(reader, writer)
                    writer.flush()
                    os.fsync(writer.fileno())
                db.execute(f"INSERT INTO runs(id,{META}) VALUES(?,?,?,?,?,?,?,?,?)", (new, *tuple(run)[1:]))
                game = run["game"]
                fields = columns(game)
                db.executemany(f"INSERT INTO {TABLES[game]}({','.join(fields)}) VALUES({','.join('?' * len(fields))})",
                               ((new, *row) for row in history(source, run)))
                copied = db.execute(f"SELECT id,{META} FROM runs WHERE id=?", (new,)).fetchone()
                require(fingerprint(db, root, copied) == digest, f"#{new} 복사 검증 실패")
                db.execute("INSERT INTO imported_runs VALUES(?,?)", (digest, new))
            check_db(db)
            committing = True
            db.commit()
        except BaseException:
            if not committing or db.in_transaction:
                for path in created:
                    path.unlink(missing_ok=True)
                db.rollback()
            raise
        print(f"병합 완료 {len(plan)}건")
        return mapping


def resume(number=None):
    from app.window import App

    store = Store()
    if number is None:
        for run in store.runs(-1):
            print(f"#{run['id']} {run['game']} {run['method']} {run['gen']}/{run['target_gens']}")
        number = int(input("이어서 학습할 실행 번호: "))
    run = store.run(number)
    require(run is not None, "실행 번호가 없습니다.")
    app = App(store, "cpu", 100)
    app.resume_run(number)
    require(app.session is not None, app.message)
    require(not app.session.finished, "이미 목표 세대에 도달했습니다.")
    app.loop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command")
    load = actions.add_parser("import")
    load.add_argument("archive", type=Path)
    load.add_argument("--apply", action="store_true")
    actions.add_parser("export")
    actions.add_parser("resume").add_argument("number", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "import":
        merge(args.archive, apply=args.apply)
    elif args.command == "export":
        print(export_zip())
    elif args.command == "resume":
        resume(args.number)
    else:
        print("학습 창을 모두 닫으세요. 신뢰하는 ZIP만 가져오세요.")
        choice = input("1. ZIP 병합   2. ZIP 내보내기   3. 번호로 이어하기   그 외 종료: ").strip()
        if choice == "1":
            path = input("ZIP 경로 (Enter = 동봉된 cloud.zip): ").strip().strip('"')
            merge(Path(path) if path else ROOT / "transfer_files" / "cloud.zip", apply=True, confirm=True)
        elif choice == "2":
            print(export_zip())
        elif choice == "3":
            resume()


if __name__ == "__main__":
    try:
        main()
    except RunInUse:
        raise SystemExit("다른 창에서 학습 중입니다. 모든 학습 창을 닫은 후 다시 시도하세요.")
    except Exception as error:
        raise SystemExit(f"작업 중단 ({type(error).__name__}) {error}")
