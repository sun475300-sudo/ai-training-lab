import shutil
import zipfile

import pytest
import torch

import training_transfer as transfer
from learning.session import RunInUse, Session, Store


def make(root, game="typing", seed=2):
    store = Store(root)
    session = Session.start(store, "rl", 2, 3, seed=seed, game=game)
    session.advance()
    session.save()
    store.db.close()
    return session.run_id


@pytest.mark.parametrize("game", ["piano", "typing", "2048"])
def test_roundtrip_and_continue(tmp_path, game):
    pc, cloud = tmp_path / "pc", tmp_path / "cloud"
    make(pc, "piano", 9)
    first = transfer.checkpoint(pc, 1).read_bytes()
    make(cloud, game)
    archive = transfer.export_zip(cloud)
    assert transfer.merge(archive, pc) == {1: 2}
    assert not transfer.checkpoint(pc, 2).exists()
    assert transfer.merge(archive, pc, apply=True) == {1: 2}
    assert transfer.checkpoint(pc, 1).read_bytes() == first
    with zipfile.ZipFile(next((pc / "results/transfers").glob("backup-*.zip"))) as z:
        z.extractall(tmp_path / "restored")
    restored = Store(tmp_path / "restored")
    assert len(restored.runs()) == 1
    assert restored.checkpoint_path(1).read_bytes() == first
    restored.db.close()

    source, dest = Store(cloud), Store(pc)
    assert dest.checkpoint_path(2).read_bytes() == source.checkpoint_path(1).read_bytes()
    a, b = Session.resume(source, 1), Session.resume(dest, 2)
    assert a.trainer.step_in_gen == b.trainer.step_in_gen == 1
    a.advance()
    b.advance()
    assert torch.equal(a.trainer.counts, b.trainer.counts)
    assert torch.equal(a.trainer.rng.get_state(), b.trainer.rng.get_state())
    if game == "2048":
        assert torch.equal(a.trainer.weights, b.trainer.weights)
    else:
        assert all(torch.equal(x, y) for x, y in zip(a.trainer.params, b.trainer.params))
    b.save()
    del a, b
    assert transfer.merge(archive, pc, apply=True) == {}
    assert len(dest.runs()) == 2
    assert dest.load_trainer(2)[0].step_in_gen == 2
    source.db.close()
    dest.db.close()


def test_cancel_and_lock(tmp_path, monkeypatch):
    make(tmp_path)
    src = tmp_path / "src"
    make(src, seed=3)
    archive = transfer.export_zip(src)
    store = Store(tmp_path)
    with store.lock(1), pytest.raises(RunInUse):
        transfer.merge(archive, tmp_path, apply=True)
    monkeypatch.setattr("builtins.input", lambda _: "NO")
    assert transfer.merge(archive, tmp_path, apply=True, confirm=True) == {}
    assert len(store.runs()) == 1
    assert not (tmp_path / "results/transfers").exists()
    store.db.close()


@pytest.mark.parametrize("fault", ["missing", "empty", "truncated", "wrong", "path", "db"])
def test_invalid_archive(tmp_path, fault):
    pc, src = tmp_path / "pc", tmp_path / "src"
    make(src)
    make(src, seed=3)
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(transfer.DB, b"broken" if fault == "db" else (src / transfer.DB).read_bytes())
        z.write(transfer.checkpoint(src, 1), "checkpoints/run_1.pt")
        if fault != "missing":
            data = transfer.checkpoint(src, 1 if fault == "wrong" else 2).read_bytes()
            data = {"empty": b"", "truncated": data[:len(data) // 2]}.get(fault, data)
            z.writestr("checkpoints/run_2.pt", data)
        if fault == "path":
            z.writestr("../escape", "bad")
    # 빈 저장본에서 나는 예외는 PyTorch 버전마다 다르므로, 번호가 적힌 안내로 바뀌는지 본다.
    message = "#2 저장본 손상" if fault in ("empty", "truncated") else None
    with pytest.raises((ValueError, transfer.sqlite3.DatabaseError), match=message):
        transfer.merge(archive, pc, apply=True)
    assert not pc.exists()
    assert not (tmp_path / "escape").exists()


def test_failure_after_first_insert(tmp_path, monkeypatch):
    pc, src = tmp_path / "pc", tmp_path / "src"
    make(pc, seed=4)
    make(src)
    make(src, seed=3)
    archive = transfer.export_zip(src)
    before = transfer.checkpoint(pc, 1).read_bytes()
    copy = shutil.copyfileobj

    def fail(reader, writer, *args, **kwargs):
        if getattr(writer, "name", None) == str(transfer.checkpoint(pc, 3)):
            raise OSError("disk full")
        return copy(reader, writer, *args, **kwargs)

    monkeypatch.setattr(shutil, "copyfileobj", fail)
    with pytest.raises(OSError, match="disk full"):
        transfer.merge(archive, pc, apply=True)
    assert list((pc / "checkpoints").glob("*.pt")) == [transfer.checkpoint(pc, 1)]
    assert transfer.checkpoint(pc, 1).read_bytes() == before
    store = Store(pc)
    assert len(store.runs()) == 1
    store.db.close()


def test_existing_identical_and_orphan(tmp_path):
    pc = tmp_path / "pc"
    make(pc)
    archive = transfer.export_zip(pc)
    assert transfer.merge(archive, pc, apply=True) == {}
    orphan = transfer.checkpoint(pc, 2)
    orphan.write_bytes(b"keep")
    other = tmp_path / "other"
    make(other, seed=5)
    with pytest.raises(ValueError, match="충돌"):
        transfer.merge(transfer.export_zip(other), pc, apply=True)
    assert orphan.read_bytes() == b"keep"
