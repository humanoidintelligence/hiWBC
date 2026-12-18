"""``python -m hiwbc.setup``: checks, fixes, modes and the source table.

pip, the network and module discovery are patched: nothing is installed or downloaded.
"""

import hashlib
import io
import json
import re
from pathlib import Path

import pytest

import hiwbc
from hiwbc import setup
from hiwbc.configs._sources import MANUAL, SOURCES

BENI = "beni_loco/mondo_beni"


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@pytest.fixture
def fake(monkeypatch):
    """Patched probes: ``fake.modules`` are importable, ``fake.web`` maps URL -> bytes."""
    class Fake:
        def __init__(self):
            self.modules = {"onnxruntime", "torch", "mujoco"}
            self.web, self.pip, self.fetched = {}, [], []

    f = Fake()
    monkeypatch.setattr(setup, "_module_found", lambda m: m in f.modules)

    def pip(req):
        f.pip.append(req)
        f.modules.add(req.split(">")[0].split("=")[0])
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    def urlopen(url):
        f.fetched.append(url)
        if url not in f.web:
            raise OSError(f"no route to {url}")
        return _Resp(f.web[url])

    monkeypatch.setattr(setup, "_pip_install", pip)
    monkeypatch.setattr(setup, "_urlopen", urlopen)
    monkeypatch.setattr(setup, "_hirobot_has_setup", lambda: False)
    return f


def _beni(tmp_path, fake, content=b"onnx bytes", sha=None):
    """Point the Beni source at fake bytes; return the checkpoint path."""
    src = SOURCES[BENI]["policy.onnx"]
    fake.web[src.url] = content
    import dataclasses
    patched = dataclasses.replace(src, sha256=sha or hashlib.sha256(content).hexdigest(),
                                  size=len(content))
    SOURCES[BENI] = {**SOURCES[BENI], "policy.onnx": patched}
    return tmp_path / "policy.onnx"


@pytest.fixture(autouse=True)
def _restore_sources():
    saved = dict(SOURCES)
    yield
    SOURCES.clear()
    SOURCES.update(saved)


def _items(rep, kind=None):
    items = [it for t in rep["targets"] for it in t["items"]]
    return [it for it in items if kind is None or it["kind"] == kind]


# ----- the three states x three modes -----------------------------------------------------------
def test_ready_profile_reports_ok_in_every_mode(tmp_path, fake):
    (tmp_path / "policy.onnx").write_bytes(b"x")
    for mode in setup.MODES:
        rep = setup.run([BENI], mode=mode, options={"checkpoint_dir": str(tmp_path)})
        assert rep["ready"] and [it["status"] for it in _items(rep)] == ["ok", "ok"]
    assert fake.pip == [] and fake.fetched == []


def test_missing_file_check_and_dry_run_change_nothing(tmp_path, fake):
    path = _beni(tmp_path, fake)
    check = setup.run([BENI], mode="check", options={"checkpoint_dir": str(tmp_path)})
    dry = setup.run([BENI], mode="dry_run", options={"checkpoint_dir": str(tmp_path)})
    assert not check["ready"] and dry["ready"]  # dry run: apply would get there
    (item,) = _items(dry, "file")
    assert item["status"] == "missing" and item["auto"] and item["license"] == "MIT"
    assert not path.exists() and fake.fetched == []


def test_missing_file_apply_downloads_and_checks_sha256(tmp_path, fake):
    path = _beni(tmp_path, fake, b"the policy")
    rep = setup.run([BENI], options={"checkpoint_dir": str(tmp_path)})
    assert rep["ready"] and _items(rep, "file")[0]["status"] == "downloaded"
    assert path.read_bytes() == b"the policy"
    assert not path.with_name("policy.onnx.part").exists()


def test_download_with_wrong_sha256_keeps_no_file(tmp_path, fake):
    path = _beni(tmp_path, fake, b"tampered", sha="0" * 64)
    rep = setup.run([BENI], options={"checkpoint_dir": str(tmp_path)})
    (item,) = _items(rep, "file")
    assert not rep["ready"] and item["status"] == "failed" and "sha256" in item["error"]
    assert list(tmp_path.iterdir()) == []
    assert not path.exists()


def test_network_failure_is_reported_not_raised(tmp_path, fake):
    rep = setup.run([BENI], options={"checkpoint_dir": str(tmp_path)})  # no fake.web entry
    (item,) = _items(rep, "file")
    assert item["status"] == "failed" and "no route" in item["error"]


def test_missing_runtime_is_pip_installed_only_in_apply(tmp_path, fake):
    (tmp_path / "policy.onnx").write_bytes(b"x")
    fake.modules.discard("onnxruntime")
    opts = {"checkpoint_dir": str(tmp_path)}
    check = setup.run([BENI], mode="check", options=opts)
    assert not check["ready"] and _items(check, "python")[0]["pip"] == "onnxruntime>=1.16"
    assert setup.run([BENI], mode="dry_run", options=opts)["ready"] and fake.pip == []
    rep = setup.run([BENI], options=opts)
    assert rep["ready"] and fake.pip == ["onnxruntime>=1.16"]
    assert _items(rep, "python")[0]["status"] == "installed"


def test_manual_files_are_never_downloaded(tmp_path, fake):
    rep = setup.run(["supermimic/unitree_g1"], options={"checkpoint_dir": str(tmp_path)})
    by_name = {Path(it["name"]).name: it for it in _items(rep, "file")}
    policy = by_name["policy.onnx"]
    assert not policy["auto"] and "Google Drive" in policy["how"]
    assert all(not u.endswith("/policy.onnx") for u in fake.fetched)
    assert not rep["ready"]


def test_file_inside_an_archive_prints_unpack_steps_not_curl_o(tmp_path, fake):
    # Anchor's ONNX files ship only in a tarball: setup must not save the tarball under
    # the ONNX name (curl -o), it prints MANUAL's unpack steps with the pinned URL.
    rep = setup.run(["anchor/unitree_g1"], mode="dry_run",
                    options={"checkpoint_dir": str(tmp_path)})
    by_name = {Path(it["name"]).name: it for it in _items(rep, "file")}
    enc = by_name["encoder.onnx"]
    url = SOURCES["anchor/unitree_g1"]["anchor_1_release_v0/encoder.onnx"].url
    assert url.endswith(".tar.gz") and not enc["auto"]
    assert enc["license"] == "CC BY-NC 4.0" and enc["note"] == "non-commercial use only"
    assert "curl -fL --create-dirs -o" not in enc["how"]
    assert f"curl -fLO {url}" in enc["how"] and "tar xzf" in enc["how"]
    assert "<url>" not in enc["how"]
    # The motions are plain files: downloaded, Apache-2.0.
    motion = by_name["hprime.npz"]
    assert motion["auto"] and motion["license"] == "Apache-2.0"
    # A non-archive auto=False file keeps the curl -o hint.
    import dataclasses
    src = SOURCES[BENI]["policy.onnx"]
    SOURCES[BENI] = {**SOURCES[BENI], "policy.onnx": dataclasses.replace(src, auto=False)}
    rep = setup.run([BENI], mode="dry_run", options={"checkpoint_dir": str(tmp_path)})
    assert "curl -fL --create-dirs -o" in _items(rep, "file")[0]["how"]
    assert not any(u.endswith(".tar.gz") for u in fake.fetched)


def test_roboparty_is_fetched_from_upstream_with_its_gpl_label(tmp_path, fake):
    src = SOURCES["roboparty_loco/rp1"]["rp1/policy.onnx"]
    assert src.url.startswith("https://raw.githubusercontent.com/Roboparty/roboparty_inference/")
    content = b"rp1 policy"
    import dataclasses
    SOURCES["roboparty_loco/rp1"] = {
        **SOURCES["roboparty_loco/rp1"],
        "rp1/policy.onnx": dataclasses.replace(src, sha256=hashlib.sha256(content).hexdigest(),
                                               size=len(content))}
    fake.web[src.url] = content
    opts = {"checkpoint_dir": str(tmp_path)}
    dry = setup.run(["roboparty_loco/rp1"], mode="dry_run", options=opts)
    (item,) = _items(dry, "file")
    assert item["auto"] and item["license"] == "GPL-3.0" and dry["ready"]
    assert "GPL-3.0" in setup.format_report(dry)
    rep = setup.run(["roboparty_loco/rp1"], options=opts)
    assert rep["ready"] and fake.fetched == [src.url]
    assert (tmp_path / "rp1" / "policy.onnx").read_bytes() == content


def test_same_file_in_two_targets_is_downloaded_once(tmp_path, fake):
    _beni(tmp_path, fake)
    rep = setup.run([BENI, BENI], options={"checkpoint_dir": str(tmp_path)})
    assert rep["ready"] and len(fake.fetched) == 1


# ----- targets ---------------------------------------------------------------------------------
def test_config_target_expands_wbc_layers_mujoco_and_model(fake):
    pytest.importorskip("hirobot")
    rep = setup.run(["g1_sonic"], mode="check")
    (t,) = rep["targets"]
    assert t["kind"] == "config" and [d["profile"] for d in t["layers"]] == ["sonic/unitree_g1"]
    kinds = {(it["kind"], it["name"]) for it in t["items"]}
    assert ("python", "onnxruntime") in kinds and ("python", "mujoco") in kinds
    assert any(k == "model" and n.endswith("g1_29dof_rev_1_0.xml") for k, n in kinds)
    (ext,) = [it for it in t["items"] if it["kind"] == "hirobot"]
    assert ext["status"] == "external" and not ext["required"]


def test_for_hirobot_leaves_out_the_body_model_and_hirobot_item(fake):
    pytest.importorskip("hirobot")
    full = setup.run(["g1_sonic"], mode="check")
    rep = setup.run(["g1_sonic"], mode="check", for_hirobot=True)
    kinds = {it["kind"] for it in _items(rep)}
    assert "hirobot" not in kinds and "model" not in kinds
    assert {"hirobot", "model"} <= {it["kind"] for it in _items(full)}
    keep = [it for it in _items(full) if it["kind"] not in ("hirobot", "model")]
    assert _items(rep) == keep


def test_body_model_load_failure_is_named_by_the_configs_path(tmp_path, fake, monkeypatch):
    hirobot = pytest.importorskip("hirobot")

    def broken(path):
        raise ValueError("two bodies")

    monkeypatch.setattr(hirobot, "model_path", broken)
    cfg = {"assembly": {"parts": {"body": {"overrides": {"model": {"mjcf": "/m/g1.xml"}}}}}}
    assert setup._body_model_name(cfg) == ("/m/g1.xml", "")
    name, note = setup._body_model_name({"assembly": {"parts": {"body": {}}}})
    assert name == "body" and "no model path" in note
    rep = setup.run(["g1_sonic"], mode="check")
    (model,) = _items(rep, "model")
    assert model["status"] == "failed" and model["error"] == "two bodies"
    assert model["name"] == "body" and model["note"]   # g1_sonic sets no mjcf itself


def test_tracker_mjcf_is_optional(tmp_path, fake):
    rep = setup.run(["kungfubot_tracker/unitree_g1"], mode="check",
                    options={"checkpoint_dir": str(tmp_path), "mjcf": str(tmp_path / "no.xml")})
    (model,) = _items(rep, "model")
    assert model["status"] == "missing" and not model["required"]


def test_bad_targets_exit_2(capsys):
    assert setup.main(["nope/unitree_g1", "--check"]) == 2
    assert setup.main(["sonic/unitree_g1", "--variant", "nope", "--check"]) == 2
    assert setup.main([]) == 2


def test_cli_json_and_exit_codes(tmp_path, fake, capsys):
    opt = f"checkpoint_dir={tmp_path}"
    assert setup.main([BENI, "--check", "--json", "--option", opt]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["tool"] == "hiwbc.setup" and rep["schema"] == 1
    assert rep["mode"] == "check" and rep["ready"] is False
    (tmp_path / "policy.onnx").write_bytes(b"x")
    assert setup.main([BENI, "--check", "--option", opt]) == 0
    assert "ready" in capsys.readouterr().out


class _Stdin(io.StringIO):
    def __init__(self, text, tty):
        super().__init__(text)
        self._tty = tty

    def isatty(self):
        return self._tty


def _cli_apply(tmp_path, monkeypatch, capsys, *args, stdin="", tty=True):
    monkeypatch.setattr("sys.stdin", _Stdin(stdin, tty))
    code = setup.main([BENI, "--json", "--option", f"checkpoint_dir={tmp_path}", *args])
    out = capsys.readouterr()
    return code, json.loads(out.out), out.err


def test_cli_apply_asks_and_installs_on_yes(tmp_path, fake, monkeypatch, capsys):
    path = _beni(tmp_path, fake)
    code, rep, err = _cli_apply(tmp_path, monkeypatch, capsys, stdin="y\n")
    assert "This will run:" in err and "download https://" in err and "[" in err
    assert code == 0 and rep["mode"] == "apply" and path.is_file()


def test_cli_apply_declined_checks_only(tmp_path, fake, monkeypatch, capsys):
    path = _beni(tmp_path, fake)
    code, rep, err = _cli_apply(tmp_path, monkeypatch, capsys, stdin="n\n")
    assert code == 1 and rep["mode"] == "check" and not path.exists() and not fake.fetched
    assert "not installing" in err


def test_cli_apply_without_a_terminal_checks_only(tmp_path, fake, monkeypatch, capsys):
    path = _beni(tmp_path, fake)
    code, rep, err = _cli_apply(tmp_path, monkeypatch, capsys, tty=False)
    assert code == 1 and rep["mode"] == "check" and not path.exists() and not fake.fetched
    assert "--yes" in err and "This will run" not in err


def test_cli_yes_installs_without_asking(tmp_path, fake, monkeypatch, capsys):
    path = _beni(tmp_path, fake)
    fake.modules.discard("onnxruntime")
    code, rep, err = _cli_apply(tmp_path, monkeypatch, capsys, "--yes", tty=False)
    assert code == 0 and rep["mode"] == "apply" and path.is_file()
    assert fake.pip == ["onnxruntime>=1.16"] and "This will run" not in err


def test_cli_apply_with_nothing_to_do_does_not_ask(tmp_path, fake, monkeypatch, capsys):
    (tmp_path / "policy.onnx").write_bytes(b"x")
    code, rep, err = _cli_apply(tmp_path, monkeypatch, capsys, tty=True)
    assert code == 0 and rep["mode"] == "apply" and err == ""


def test_cli_without_a_terminal_checks_even_with_nothing_to_do(tmp_path, fake, monkeypatch,
                                                               capsys):
    # mode depends on how setup was called, not on what is missing (same as hirobot setup)
    (tmp_path / "policy.onnx").write_bytes(b"x")
    code, rep, err = _cli_apply(tmp_path, monkeypatch, capsys, tty=False)
    assert code == 0 and rep["mode"] == "check" and "--yes" in err


# ----- the source table ------------------------------------------------------------------------
def _all_sources():
    seen = {}
    for table in SOURCES.values():
        for rel, src in table.items():
            seen[(src.url, rel)] = src
    return seen.items()


def test_sources_are_pinned_and_hashed():
    for (url, rel), src in _all_sources():
        assert re.fullmatch(r"[0-9a-f]{64}", src.sha256), rel
        assert src.size and src.size > 0 and src.license, rel
        # A 40-hex commit or Hub revision in the URL: the file cannot change under us.
        assert re.search(r"/[0-9a-f]{40}/", url), url
        assert url.startswith(("https://raw.githubusercontent.com/", "https://huggingface.co/"))


def test_every_profile_file_has_a_source_or_instructions():
    configs = Path(hiwbc.__file__).parent / "configs"
    for name in hiwbc.available_profiles():
        if not (configs / f"{name}.py").is_file():  # registered by another test
            continue
        p = hiwbc.get_profile(name)
        for variant in p.variants:
            info = p.info(p.variants[variant], dict(p.default_options)) if p.info else None
            if name == "echo/default":
                assert info is None
                continue
            assert info and info["files"], f"{name}:{variant} lists no files"
            for f in info["files"]:
                item = setup._file_item(name, dict(p.default_options), Path(f))
                assert item.fix.get("url") or item.fix.get("how"), f"{name}:{variant} {f}"
                if name not in MANUAL:
                    assert item.fix.get("auto"), f"{name}:{variant} {f} has no download"
