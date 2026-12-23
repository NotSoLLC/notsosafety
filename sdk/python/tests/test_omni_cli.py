"""Offline checks of the installed CLI's Python entry point."""

import json

import pytest

from notsosafety.omni.cli import main


def test_directory_json_in_order_no_paths(tmp_path, capsys):
    folder = tmp_path / "private"
    folder.mkdir()
    (folder / "b.jpg").write_bytes(b"MZ")
    (folder / "a.txt").write_text("Hello")
    target = tmp_path / "private.txt"
    target.write_text("outside")
    try:
        (folder / "link.txt").symlink_to(target)
    except OSError:
        pass
    assert main(["scan", str(folder), "--only", "file_safety", "--offline", "--json"]) == 0
    captured = capsys.readouterr()
    assert not captured.err
    assert "private" not in captured.out and "Hello" not in captured.out
    results = [json.loads(line) for line in captured.out.splitlines()]
    assert [r["decision"] for r in results] == ["clear", "block"]
    assert results[1]["coverage"]["file_safety"]["verdict"] == "suspicious"


def test_cli_continues_after_missing_file(tmp_path, capsys):
    valid = tmp_path / "hello.txt"
    valid.write_text("hello")
    args = ["scan", str(tmp_path / "absent"), str(valid), "--only", "file_safety", "--json"]
    assert main(args) == 1
    captured = capsys.readouterr()
    assert "Input 1" in captured.err
    assert "absent" not in captured.err
    assert [json.loads(line)["decision"] for line in captured.out.splitlines()] == ["incomplete", "clear"]


def test_cli_check_links_without_models(tmp_path, capsys):
    registry = tmp_path / "list.json"
    registry.write_text(json.dumps({"bad.test": "malicious"}))
    assert (
        main(
            [
                "scan",
                "--text",
                "https://bad.test/sensitive",
                "--only",
                "links",
                "--link-list",
                str(registry),
                "--offline",
                "--json",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out)["decision"] == "block"
    assert "bad.test" not in captured.out and "sensitive" not in captured.out


@pytest.mark.parametrize("command", ["plan", "prefetch"])
def test_cli_files_no_download(command, tmp_path, capsys):
    assert main([command, "--only", "file_safety", "--offline", "--cache-dir", str(tmp_path)]) == 0
    assert isinstance(json.loads(capsys.readouterr().out), dict)
    assert list(tmp_path.iterdir()) == []


def test_cli_argument_errors(capsys):
    with pytest.raises(SystemExit) as missing:
        main(["scan"])
    assert missing.value.code == 2
    assert main(["scan", "--only", "invalid", "--text", "unshared message"]) == 2
    captured = capsys.readouterr()
    assert not captured.out and "unshared message" not in captured.err


def test_cli_configuration_for_optional_masking(capsys):
    assert main(["plan", "--only", "text", "--offline", "--censor", "ip_address"]) == 0
    assert json.loads(capsys.readouterr().out)["censor"] == ["ip_address"]
    assert main(["plan", "--only", "text", "--offline", "--censor-word", "secret"]) == 0
    out = capsys.readouterr().out
    assert "secret" not in out
    assert json.loads(out)["censor"] == ["custom"]


def test_cli_device_map_env_and_override(monkeypatch, capsys):
    mapping = {
        "vision": "auto",
        "text": "cpu",
        "audio_events": "cpu",
        "ocr": {"detection": "auto", "orientation": "cpu", "recognition": "auto"},
    }
    monkeypatch.setenv("NOTSOSAFETY_DEVICE", json.dumps(mapping))
    args = ["plan", "--offline", "--only", "file_safety"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["requested_device"] == mapping
    assert main([*args, "--device", "cpu"]) == 0
    assert json.loads(capsys.readouterr().out)["requested_device"] == "cpu"
    monkeypatch.setenv("NOTSOSAFETY_DEVICE", "invalid")
    assert main([*args, "--device", json.dumps(mapping)]) == 0
    assert json.loads(capsys.readouterr().out)["requested_device"] == mapping
    with pytest.raises(SystemExit) as invalid:
        main(args)
    assert invalid.value.code == 2


@pytest.mark.parametrize(
    "value",
    [
        '{"unknown":"cpu"}',
        '{"ocr":{"foo":"cpu"}}',
        '{"text":"wrong"}',
        "{}",
        '{"vision":"cpu","vision":"auto"}',
        '{"text":',
    ],
)
def test_cli_rejects_bad_device_maps(value, capsys):
    with pytest.raises(SystemExit) as invalid:
        main(["plan", "--device", value, "--offline"])
    assert invalid.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and "JSON device map" in captured.err


def test_cli_directory_walk_failure_keeps_next_input(tmp_path, monkeypatch, capsys):
    from notsosafety.omni import cli

    def unreadable(path, *, onerror):
        onerror(PermissionError("private directory"))
        return iter(())

    monkeypatch.setattr(cli.os, "walk", unreadable)
    file = tmp_path / "valid"
    file.write_bytes(b"hello")
    assert main(["scan", str(tmp_path), str(file), "--only", "file_safety", "--json"]) == 1
    captured = capsys.readouterr()
    assert "private directory" not in captured.err
    assert [json.loads(line)["decision"] for line in captured.out.splitlines()] == ["incomplete", "clear"]


def test_cli_json_unicode_stays_one_line(capsys):
    from notsosafety.omni.cli import _json

    value = {"text": "中文\u2028two\u0085three\nfour"}
    _json(value)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and json.loads(lines[0]) == value
