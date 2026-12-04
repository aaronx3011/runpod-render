"""MiniMax-H3-Image worker: input validation, the composed model directory, output encoding and the handler."""
import base64
import io
import json
import re

import pytest
from PIL import Image

from runpod_render.h3image import handler as h

PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 16
JPEG = b"\xff\xd8\xff\xe0" + b"y" * 16


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def test_parse_t2i_defaults_and_exact_size():
    req = h.parse_input({"prompt": " a fox ", "size": "1024X768", "seed": 3}, "t2i")
    assert (req.task, req.prompt, req.size, req.width, req.height, req.seed) == ("t2i", " a fox ", "1024x768", 1024, 768, 3)
    assert req.images == () and req.min_generation_area is None
    assert h.parse_input({"prompt": "x"}, "t2i").size == "2048x2048"


def test_parse_edit_decodes_images_in_order_including_data_urls():
    req = h.parse_input({"task": "edit", "prompt": "<Picture 1>", "images": [b64(PNG), "data:image/jpeg;base64," + b64(JPEG)],
                         "min_generation_area": 1024}, "edit")
    assert req.images == (PNG, JPEG) and req.min_generation_area == 1024


@pytest.mark.parametrize(("job", "task", "reason"), [
    ([], "t2i", "input must be an object"),
    ({"task": "edit", "prompt": "x"}, "t2i", "this endpoint serves task 't2i', not 'edit'"),
    ({"prompt": "  "}, "t2i", "prompt is required"),
    ({"prompt": "x" * 32_001}, "t2i", "prompt is longer than 32000 characters"),
    ({"prompt": "x", "size": "1024"}, "t2i", "size must be WIDTHxHEIGHT"),
    ({"prompt": "x", "size": "8192x8192"}, "t2i", "is too large"),
    ({"prompt": "x", "seed": "7"}, "t2i", "seed must be an integer"),
    ({"prompt": "x", "min_generation_area": 10}, "t2i", "min_generation_area must be"),
    ({"prompt": "x", "images": [b64(PNG)]}, "t2i", "task t2i takes no images"),
    ({"prompt": "x"}, "edit", "task edit needs 1 to 16 images"),
    ({"prompt": "x", "images": [b64(PNG)] * 17}, "edit", "task edit needs 1 to 16 images"),
    ({"prompt": "x", "images": ["%%%"]}, "edit", "images[0] is not valid base64"),
    ({"prompt": "x", "images": [b64(b"GIF89a....")]}, "edit", "images[0] is not a PNG, JPEG or WebP image"),
])
def test_parse_refuses(job, task, reason):
    with pytest.raises(h.BadInput, match=re.escape(reason)):
        h.parse_input(job, task)


def make_snapshot(tmp_path, *, refs_main=True):
    repo = tmp_path / "hub" / "models--MiniMaxAI--MiniMax-H3-Image"
    snap = repo / "snapshots" / "abc123"
    for folder in ("transformer", "vae", "text_encoder", "tokenizer", "processor", "transformer_diffusers"):
        (snap / folder).mkdir(parents=True)
    (snap / "pdd_config.json").write_text("{}")
    index = {"_class_name": "MiniMaxH3ImagePipeline", "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration", {
        "type_hint": ["transformers", "Qwen3VLForConditionalGeneration"], "pretrained_model_name_or_path": "MiniMaxAI/MiniMax-H3",
        "subfolder": "text_encoder", "variant": None, "revision": None}]}
    (snap / "model_index.json").write_text(json.dumps(index))
    if refs_main:
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text("abc123\n")
    return snap


def test_find_snapshot(tmp_path):
    snap = make_snapshot(tmp_path)
    assert h.find_snapshot(h.MODEL_ID, tmp_path / "hub") == snap
    assert h.find_snapshot(h.MODEL_ID, tmp_path / "hub", "abc123") == snap
    with pytest.raises(h.SnapshotNotFound, match="revision zzz"):
        h.find_snapshot(h.MODEL_ID, tmp_path / "hub", "zzz")
    with pytest.raises(h.SnapshotNotFound, match="model field"):
        h.find_snapshot("Other/Model", tmp_path / "hub")


def test_compose_points_the_text_encoder_at_the_snapshot_and_skips_diffusers_copies(tmp_path):
    snap = make_snapshot(tmp_path, refs_main=False)
    assert h.find_snapshot(h.MODEL_ID, tmp_path / "hub") == snap
    dest = h.compose_model_dir(snap, tmp_path / "composed")
    h.compose_model_dir(snap, tmp_path / "composed")  # idempotent on a warm restart
    assert sorted(p.name for p in dest.iterdir()) == ["model_index.json", "pdd_config.json", "processor", "text_encoder",
                                                       "tokenizer", "transformer", "vae"]
    assert (dest / "transformer").resolve() == snap / "transformer"
    spec = json.loads((dest / "model_index.json").read_text())["text_encoder"][2]
    assert spec["pretrained_model_name_or_path"] == str(snap) and spec["subfolder"] == "text_encoder"
    assert json.loads((snap / "model_index.json").read_text())["text_encoder"][2]["pretrained_model_name_or_path"] == "MiniMaxAI/MiniMax-H3"


def png_bytes(width=64, height=32) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 80, 20)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_encode_output_keeps_png_until_too_large():
    png = png_bytes()
    assert h.encode_output(png, 10_000_000) == (b64(png), "image/png")
    data, mime = h.encode_output(png, 10)
    assert mime == "image/jpeg" and base64.b64decode(data).startswith(b"\xff\xd8")


class FakeServer:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.requests = result, error, []

    def render(self, req, timeout_s):
        self.requests.append(req)
        if self.error:
            raise self.error
        return self.result


def test_handler_returns_the_image_or_the_refusal():
    png = png_bytes()
    server = FakeServer(result=png)
    handle = h.make_handler(server, "edit", 10_000_000, 60)
    out = handle({"input": {"prompt": "make <Picture 1> red", "size": "64x32", "seed": 1, "images": [b64(PNG)]}})
    assert out["image"] == b64(png) and out["mime"] == "image/png" and (out["width"], out["height"]) == (64, 32)
    assert server.requests[0].images == (PNG,)
    assert handle({"input": {"prompt": "x"}}) == {"error": "task edit needs 1 to 16 images"}
    refused = h.make_handler(FakeServer(error=h.BadInput("SGLang refused the request (400): bad size")), "t2i", 1, 60)
    assert refused({"input": {"prompt": "x"}}) == {"error": "SGLang refused the request (400): bad size"}
