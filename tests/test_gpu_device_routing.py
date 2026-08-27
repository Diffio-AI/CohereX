import argparse
import sys
import types

import numpy as np
import torch

from coherex.alignment import _resolve_device
from coherex.asr import _resolve_device as resolve_asr_device
from coherex.asr import _resolve_dtype
from coherex.__main__ import _default_device
from coherex.transcribe import transcribe_task


def test_alignment_resolves_cuda_device_index():
    assert str(_resolve_device("cuda", device_index=1)) == "cuda:1"
    assert str(_resolve_device("cuda:1", device_index=0)) == "cuda:1"


def test_devices_resolve_xpu_device_index():
    assert str(_resolve_device("xpu", device_index=1)) == "xpu:1"
    assert str(_resolve_device("xpu:1", device_index=0)) == "xpu:1"


def test_default_compute_type_uses_float16_for_cuda_and_xpu():
    assert _resolve_dtype("default", resolve_asr_device("cuda", 0)) == torch.float16
    assert _resolve_dtype("default", resolve_asr_device("xpu", 0)) == torch.float16


def test_default_device_prefers_cuda_then_xpu(monkeypatch):
    import coherex.__main__ as main

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        xpu=types.SimpleNamespace(is_available=lambda: True),
    )
    monkeypatch.setattr(main, "torch", fake_torch)
    assert _default_device() == "xpu"

    fake_torch.cuda.is_available = lambda: True
    assert _default_device() == "cuda"


def test_transcribe_task_passes_device_index_to_alignment(monkeypatch, tmp_path):
    calls = {"load_align_model": [], "align": []}

    class FakeModel:
        def transcribe(self, audio, batch_size, chunk_size, print_progress, verbose):
            return {
                "segments": [{"start": 0.0, "end": 0.5, "text": "hello"}],
                "language": "en",
            }

    def fake_load_model(*args, **kwargs):
        return FakeModel()

    def fake_load_audio(path):
        return np.zeros(16000, dtype=np.float32)

    def fake_get_writer(output_format, output_dir):
        def writer(result, audio_path, writer_args):
            return None

        return writer

    def fake_load_align_model(language_code, device, **kwargs):
        calls["load_align_model"].append(
            {
                "language_code": language_code,
                "device": device,
                "device_index": kwargs.get("device_index"),
                "backend": kwargs.get("backend"),
            }
        )
        return object(), {"language": language_code, "dictionary": {}, "type": "torchaudio"}

    def fake_align(transcript, model, align_model_metadata, audio, device, **kwargs):
        calls["align"].append(
            {
                "device": device,
                "device_index": kwargs.get("device_index"),
            }
        )
        return {"segments": transcript, "word_segments": []}

    fake_alignment_module = types.ModuleType("coherex.alignment")
    fake_alignment_module.load_align_model = fake_load_align_model
    fake_alignment_module.align = fake_align

    monkeypatch.setattr("coherex.transcribe.load_model", fake_load_model)
    monkeypatch.setattr("coherex.transcribe.load_audio", fake_load_audio)
    monkeypatch.setattr("coherex.transcribe.get_writer", fake_get_writer)
    monkeypatch.setitem(sys.modules, "coherex.alignment", fake_alignment_module)

    args = {
        "model": "CohereLabs/cohere-transcribe-03-2026",
        "batch_size": 1,
        "model_dir": None,
        "model_cache_only": True,
        "output_dir": str(tmp_path),
        "output_format": "json",
        "device": "cuda",
        "device_index": 1,
        "compute_type": "default",
        "verbose": False,
        "align_model": None,
        "align_backend": "qwen3",
        "interpolate_method": "nearest",
        "no_align": False,
        "return_char_alignments": False,
        "language": "en",
        "lid_method": "speechbrain",
        "lid_model": None,
        "lid_model_dir": None,
        "hf_token": None,
        "vad_method": "firered",
        "vad_model_dir": None,
        "vad_onset": 0.5,
        "vad_offset": 0.363,
        "chunk_size": 35.0,
        "suppress_numerals": False,
        "no_punctuation": False,
        "print_progress": False,
        "max_new_tokens": 128,
        "threads": 0,
        "highlight_words": False,
        "max_line_count": None,
        "max_line_width": None,
        "audio": ["fixture.wav"],
    }

    transcribe_task(args, argparse.ArgumentParser())

    assert calls["load_align_model"] == [
        {"language_code": "en", "device": "cuda", "device_index": 1, "backend": "qwen3"}
    ]
    assert calls["align"] == [
        {"device": "cuda", "device_index": 1}
    ]
