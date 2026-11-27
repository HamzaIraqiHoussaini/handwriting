import json
from pathlib import Path

import torch
from PIL import Image

from handwriting.data.iam import (
    LineRecord,
    assign_splits,
    discover_official,
    match_entry,
    parse_forms,
    parse_lines,
)
from handwriting.data.strokes import deltas_from_strokes, discover_strokes, parse_stroke_xml
from handwriting.eval.metrics import corpus_cer, corpus_wer
from handwriting.models.generator import LineGenerator, generator_step
from handwriting.models.stroke_decoder import StrokeDecoder, stroke_loss, teacher_force
from handwriting.models.style_jepa import StyleEncoder, StylePredictor, jepa_losses
from handwriting.textutil import encode_text, unknown_chars


def test_metrics():
    assert corpus_cer(["cat"], ["cat"]) == 0
    assert corpus_cer(["cot"], ["cat"]) == 1 / 3
    assert corpus_wer(["a b c"], ["a x c"]) == 1 / 3


def test_forms_lines_and_match(tmp_path: Path):
    forms = tmp_path / "forms.txt"
    forms.write_text("# comment\na01-000u 000 2 prt 7 5 52 36\nb02-001 017 1 all 1 1 2 2\n", encoding="utf-8")
    lines = tmp_path / "lines.txt"
    lines.write_text(
        "a01-000u-00 ok 154 19 408 746 200 40 A|MOVE|to|stop\n"
        "a01-000u-01 ok 154 19 10 10 80 40 A|MOVE|to|stop\n"
        "b02-001-00 ok 160 8 100 100 90 30 Hello|there\n",
        encoding="utf-8",
    )
    index = parse_lines(lines, parse_forms(forms))
    wide = match_entry("A MOVE to stop", aspect=200 / 40, index=index)
    narrow = match_entry("A MOVE to stop", aspect=80 / 40, index=index)
    assert wide is not None and wide.writer_id == "000"
    assert narrow is not None and narrow.id != wide.id
    assert match_entry("missing line", aspect=1, index=index) is None


def test_split_is_writer_disjoint():
    records = [
        LineRecord(id=f"l{i}", writer_id=str(i // 2), text="ab", image="x", split="train")
        for i in range(20)
    ]
    assign_splits(records, seed=1)
    seen: dict[str, str] = {}
    for record in records:
        assert seen.setdefault(record.writer_id, record.split) == record.split
    assert {record.split for record in records} >= {"train", "test"}


def _png(path: Path, size=(40, 20), color=0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, color).save(path)


def test_official_lines_words_and_xml(tmp_path: Path):
    root = tmp_path / "iam"
    (root / "ascii").mkdir(parents=True)
    (root / "ascii" / "forms.txt").write_text("a01-000u 000 1 all 1 1 1 1\n", encoding="utf-8")
    (root / "ascii" / "lines.txt").write_text(
        "a01-000u-00 ok 154 1 0 0 40 20 Hello\n",
        encoding="utf-8",
    )
    _png(root / "lines" / "a01" / "a01-000u" / "a01-000u-00.png")
    records = discover_official(root)
    assert records[0].writer_id == "000"
    assert records[0].text == "Hello"

    words = tmp_path / "words"
    (words / "ascii").mkdir(parents=True)
    (words / "ascii" / "forms.txt").write_text("a01-000u 004 1 all 1 1 2 2\n", encoding="utf-8")
    (words / "ascii" / "words.txt").write_text(
        "a01-000u-00-00 ok 154 1 0 0 10 10 AT Hi\n"
        "a01-000u-00-01 ok 154 1 12 0 10 10 NN there\n",
        encoding="utf-8",
    )
    _png(words / "words" / "a01-000u-00-00.png", (12, 16))
    _png(words / "words" / "a01-000u-00-01.png", (18, 16))
    stitched = discover_official(words, tmp_path / "stitched")
    assert stitched[0].writer_id == "004"
    assert Path(stitched[0].image).exists()

    forms = tmp_path / "forms"
    _png(forms / "a01-000u.png", (80, 40), color=255)
    (forms / "a01-000u.xml").write_text(
        """<form id="a01-000u" writer-id="9">
            <handwritten-part>
              <line id="a01-000u-00" text="Hi there" segmentation="ok">
                <word id="a01-000u-00-00" text="Hi">
                  <cmp x="2" y="4" width="10" height="12"/>
                </word>
                <word id="a01-000u-00-01" text="there">
                  <cmp x="20" y="4" width="18" height="12"/>
                </word>
              </line>
            </handwritten-part>
           </form>""",
        encoding="utf-8",
    )
    cropped = discover_official(forms, tmp_path / "crops")
    assert cropped[0].writer_id == "9"
    assert cropped[0].text == "Hi there"


def test_stroke_xml_and_models(tmp_path: Path):
    xml = tmp_path / "a01-000u-01.xml"
    xml.write_text(
        """<WhiteboardCaptureSession>
            <General><Form id="a01-000u" writerID="000"/></General>
            <Transcription><TextLine id="a01-000u-01" text="Hi"/></Transcription>
            <StrokeSet>
              <Stroke colour="black" start_time="0" end_time="1">
                <Point x="10" y="10" time="0"/><Point x="12" y="14" time="0.1"/><Point x="16" y="18" time="0.2"/>
              </Stroke>
              <Stroke colour="black" start_time="1" end_time="2">
                <Point x="30" y="10" time="1"/><Point x="34" y="16" time="1.1"/>
              </Stroke>
            </StrokeSet>
           </WhiteboardCaptureSession>""",
        encoding="utf-8",
    )
    sample = parse_stroke_xml(xml)
    assert sample is not None
    assert sample.writer_id == "000"
    assert sample.text == "Hi"
    assert 0 in sample.pen and 1 in sample.pen
    found = discover_strokes(tmp_path)
    assert len(found) == 1
    dx, dy, pen = deltas_from_strokes([[(0, 0), (1, 1)], [(5, 0), (6, 1)]])
    assert pen[0] == 1 and pen[1] == 0

    crops = torch.rand(2, 3, 1, 64, 64)
    encoder = StyleEncoder(32)
    predictor = StylePredictor(32)
    losses = jepa_losses(encoder, predictor, crops)
    losses["prediction"].backward()

    alphabet = "ab "
    generator = LineGenerator(vocab=len(alphabet) + 1, style_dim=32, max_chars=8, diffusion_steps=8)
    images = torch.rand(2, 1, 64, 128)
    tokens = torch.tensor([encode_text("ab", alphabet, 8), encode_text("a", alphabet, 8)])
    style = torch.randn(2, 32)
    total, decoded, _parts = generator_step(generator, images, tokens, style, kl_weight=1e-4)
    total.backward()
    assert decoded.shape == images.shape
    assert unknown_chars("ab!", alphabet) == ["!"]

    sequence = torch.randn(2, 6, 3)
    decoder = StrokeDecoder(vocab=4, style_dim=32, hidden=32, max_len=8)
    inputs, targets = teacher_force(sequence)
    predicted = decoder(inputs, torch.randn(2, 32), torch.tensor([[1, 2, 0, 0], [1, 0, 0, 0]]))
    loss = stroke_loss(predicted, targets, None)
    loss.backward()
    saved = json.dumps({"ok": True})
    assert "ok" in saved
