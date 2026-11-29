"""The 52 MB backbone (precision="q4"): where it comes from, the download check, the runtime check."""
import hashlib
import re

import pytest

from pronunciada import acoustic as A

MODEL = "zipa-small-crctc-500k"


def test_the_file_is_pinned_and_checked():
    assert A.PRECISION_FILES["q4"] == "model.q4.onnx"
    url, sha = A.OWN_FILES[(MODEL, "model.q4.onnx")]
    assert re.fullmatch(r"https://huggingface\.co/[\w-]+/[\w-]+/resolve/[0-9a-f]{40}/.+/model\.q4\.onnx", url)  # one commit
    assert re.fullmatch(r"[0-9a-f]{64}", sha)


def test_runtime_check():
    A.check_runtime("fp32", "1.16.0")
    A.check_runtime("int8", "1.16.0")
    A.check_runtime("q4", "1.23.0")
    A.check_runtime("q4", "1.32.0")
    for old in ("1.16.3", "1.22.0", "1.22.2"):
        with pytest.raises(RuntimeError, match="1.23 or newer"):
            A.check_runtime("q4", old)


def test_download_is_checked_against_the_sha(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"abc" * 1000)
    good = hashlib.sha256(src.read_bytes()).hexdigest()
    dest = tmp_path / "m" / "file.onnx"
    A._download(src.as_uri(), str(dest), sha256=good)
    assert dest.read_bytes() == src.read_bytes()
    bad = tmp_path / "m" / "bad.onnx"
    with pytest.raises(ValueError, match="SHA-256"):
        A._download(src.as_uri(), str(bad), sha256="0" * 64)
    assert not bad.exists() and not (tmp_path / "m" / "bad.onnx.part").exists()


def test_other_models_have_no_q4(tmp_path):
    with pytest.raises(ValueError, match="not available"):
        A.ensure_model_file("some-other-model", "model.q4.onnx", str(tmp_path))


def test_cli_offers_it():
    import pronunciada.__main__ as M
    import inspect

    assert '"q4"' in inspect.getsource(M)


@pytest.mark.model
def test_q4_scores_close_to_the_full_model(tts):
    import pronunciada

    if not A.model_cached(MODEL, "q4"):
        pytest.skip("q4 model not cached")
    text = "The quick brown fox jumps over the lazy dog"
    wav = tts(text)
    full = pronunciada.Scorer("en", threads=2).score((wav, 16000), text)
    small = pronunciada.Scorer("en", precision="q4", threads=2).score((wav, 16000), text)
    assert abs(full.prob - small.prob) < 0.1
    assert all(abs(a.prob - b.prob) < 0.25 for a, b in zip(full.words, small.words))


def test_default_is_q4_and_int8_is_gone(monkeypatch):
    monkeypatch.delenv("PRONUNCIADA_LEGACY_INT8", raising=False)
    monkeypatch.delenv("PRONUNCIADA_PRECISION", raising=False)
    assert A.DEFAULT_PRECISION == "q4" and A.resolve_precision(None) == "q4"
    assert A.resolve_precision(None, cuda=True) == "fp32"          # q4 is not tested on a GPU
    assert A.resolve_precision("fp32") == "fp32"
    with pytest.raises(ValueError, match="removed in Pronunciada 1.1.5"):
        A.resolve_precision("int8")
    with pytest.raises(ValueError, match="must be one of"):
        A.resolve_precision("int4")
    monkeypatch.setenv("PRONUNCIADA_PRECISION", "fp32")
    assert A.resolve_precision(None) == "fp32"
    import inspect

    import pronunciada.__main__ as M

    assert '"int8"' not in inspect.getsource(M)
