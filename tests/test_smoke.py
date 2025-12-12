import importlib


def test_import_and_message(capsys):
    module = importlib.import_module("src")

    assert module.status_message().startswith("password-gaze-strategy")

    module.main()
    captured = capsys.readouterr()
    assert "password-gaze-strategy: skeleton OK" in captured.out

