"""Caption languages: model files are found whatever the export calls them; listing marks installs."""
from lcf.asr.languages import installed, listing
from lcf.asr.sherpa_transducer import find_part
from lcf.config import load_settings


def test_find_part_prefers_int8_on_cpu(tmp_path):
    for n in ["encoder-epoch-99-avg-1.onnx", "encoder-epoch-99-avg-1.int8.onnx", "decoder.onnx", "joiner.int8.onnx"]:
        (tmp_path / n).write_bytes(b"x")
    assert find_part(tmp_path, "encoder", ".onnx", "cpu").name == "encoder-epoch-99-avg-1.int8.onnx"
    assert find_part(tmp_path, "encoder", ".onnx", "cuda").name == "encoder-epoch-99-avg-1.onnx"
    assert find_part(tmp_path, "decoder", ".onnx", "cpu").name == "decoder.onnx"          # exact name wins
    assert find_part(tmp_path, "joiner", ".onnx", "cuda").name == "joiner.int8.onnx"      # only one there


def test_listing_marks_installed_languages(tmp_path):
    s = load_settings(runtime={"models_dir": str(tmp_path)})
    d = tmp_path / s.models["asr"]["de"]["dirs"]["cpu"]
    d.mkdir()
    (d / "encoder.onnx").write_bytes(b"x"); (d / "tokens.txt").write_text("a 0\n")
    langs = {x["code"]: x for x in listing(s)}
    assert {"en", "de", "es", "fr", "ru", "ko", "zh"} <= set(langs) and "en_80ms" not in langs
    assert langs["de"]["installed"] and not langs["fr"]["installed"] and installed(s, "de")
    assert langs["en"]["custom_words"] and not langs["de"]["custom_words"]
