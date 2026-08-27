import sys
import types

import numpy as np
import pytest

from coherex.alignment import (
    QWEN3_FORCED_ALIGNER_MODEL,
    _split_qwen_aligned_segment,
    align,
    load_align_model,
)
from coherex.audio import SAMPLE_RATE
from coherex.quality import clean_transcript_segments


class _FakeAlignItem:
    def __init__(self, text, start_time, end_time):
        self.text = text
        self.start_time = start_time
        self.end_time = end_time


class _FakeAlignResult:
    def __init__(self, items):
        self.items = items

    def __iter__(self):
        return iter(self.items)


def test_load_align_model_qwen_backend(monkeypatch, tmp_path):
    calls = []

    class FakeQwen3ForcedAligner:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            calls.append((model_name, kwargs))
            model = cls()
            model.aligner_processor = types.SimpleNamespace(
                encode_timestamp=lambda text, language: (text.split(), text)
            )
            return model

    fake_module = types.ModuleType("qwen_asr")
    fake_module.Qwen3ForcedAligner = FakeQwen3ForcedAligner
    monkeypatch.setitem(sys.modules, "qwen_asr", fake_module)

    model, metadata = load_align_model(
        "en",
        "cpu",
        model_name=QWEN3_FORCED_ALIGNER_MODEL,
        model_dir=str(tmp_path),
        model_cache_only=True,
    )

    assert model is not None
    assert metadata == {
        "language": "en",
        "language_name": "English",
        "dictionary": None,
        "type": "qwen3",
    }
    assert calls == [
        (
            QWEN3_FORCED_ALIGNER_MODEL,
            {
                "cache_dir": str(tmp_path),
                "local_files_only": True,
                "device_map": "cpu",
            },
        )
    ]


def test_load_align_model_qwen_rejects_unsupported_language():
    with pytest.raises(ValueError, match="does not support language"):
        load_align_model("ar", "cpu", backend="qwen3")


def test_repetitive_asr_hallucination_text_is_compressed():
    repeated = " ".join(["token"] * 8)
    valid = " ".join(["a", "valid", "sentence"])
    transcript = [
        {"start": 0.0, "end": 5.0, "text": repeated},
        {"start": 5.0, "end": 8.0, "text": valid},
    ]

    result = clean_transcript_segments(transcript, "en")

    assert [segment["text"] for segment in result] == [valid]


def test_repeated_sentences_are_compressed_across_segments():
    repeated = " ".join(["alpha", "beta", "gamma"]) + "."
    following = " ".join(["delta", "epsilon"]) + "."
    transcript = [
        {"start": 0.0, "end": 2.0, "text": repeated},
        {"start": 2.0, "end": 4.0, "text": f"{repeated} {following}"},
    ]

    result = clean_transcript_segments(transcript, "en")

    assert [segment["text"] for segment in result] == [
        repeated,
        following,
    ]


def test_repeated_tokens_are_compressed_across_segments():
    transcript = [
        {"start": 0.0, "end": 2.0, "text": " ".join(["yes"] * 6)},
        {"start": 2.0, "end": 4.0, "text": "yes yes yes and valid"},
    ]

    result = clean_transcript_segments(transcript, "en")

    assert [segment["text"] for segment in result] == ["and valid"]


def test_filler_words_are_removed_before_sentence_alignment():
    transcript = [
        {"start": 0.0, "end": 2.0, "text": "Um, this is a test."},
        {"start": 2.0, "end": 4.0, "text": "嗯，这是测试。"},
    ]

    assert [segment["text"] for segment in clean_transcript_segments(transcript, "en")] == [
        "this is a test.",
        "嗯，这是测试。",
    ]
    assert [segment["text"] for segment in clean_transcript_segments(transcript[1:], "zh")] == [
        "这是测试。",
    ]


def test_qwen_aligned_segment_is_split_into_sentence_segments():
    segment = {
        "start": 0.0,
        "end": 3.0,
        "text": "Hello world. How are you?",
        "avg_logprob": -0.2,
        "words": [
            {"word": "Hello", "start": 0.1, "end": 0.4, "score": 1.0},
            {"word": "world", "start": 0.4, "end": 0.8, "score": 1.0},
            {"word": "How", "start": 1.2, "end": 1.5, "score": 1.0},
            {"word": "are", "start": 1.5, "end": 1.7, "score": 1.0},
            {"word": "you", "start": 1.7, "end": 2.0, "score": 1.0},
        ],
        "chars": None,
    }

    result = _split_qwen_aligned_segment(segment)

    assert [item["text"] for item in result] == ["Hello world.", "How are you?"]
    assert [(item["start"], item["end"]) for item in result] == [
        (0.1, 0.8),
        (1.2, 2.0),
    ]
    assert all(item["avg_logprob"] == -0.2 for item in result)


def test_qwen_aligned_segment_splits_chinese_without_spaces():
    segment = {
        "start": 0.0,
        "end": 2.0,
        "text": "你好。再见！",
        "words": [
            {"word": "你", "start": 0.1, "end": 0.2, "score": 1.0},
            {"word": "好", "start": 0.2, "end": 0.4, "score": 1.0},
            {"word": "再", "start": 0.8, "end": 1.0, "score": 1.0},
            {"word": "见", "start": 1.0, "end": 1.2, "score": 1.0},
        ],
        "chars": None,
    }

    result = _split_qwen_aligned_segment(segment)

    assert [item["text"] for item in result] == ["你好。", "再见！"]
    assert [item["start"] for item in result] == [0.1, 0.8]


def test_qwen_aligned_segment_splits_on_long_pause_without_punctuation():
    first = ["alpha", "beta", "gamma", "delta", "epsilon"]
    second = ["zeta", "eta", "theta"]
    segment = {
        "start": 0.0,
        "end": 3.0,
        "text": " ".join(first + second),
        "words": [
            {"word": word, "start": start, "end": end, "score": 1.0}
            for word, start, end in zip(
                first + second,
                [0.1, 0.3, 0.4, 0.5, 0.7, 1.5, 1.7, 1.9],
                [0.3, 0.4, 0.5, 0.7, 0.9, 1.7, 1.9, 2.2],
            )
        ],
        "chars": None,
    }

    result = _split_qwen_aligned_segment(segment)

    assert [item["text"] for item in result] == [
        " ".join(first),
        " ".join(second),
    ]
    assert [(item["start"], item["end"]) for item in result] == [
        (0.1, 0.9),
        (1.5, 2.2),
    ]


def test_qwen_punctuation_takes_priority_over_long_pause():
    segment = {
        "start": 0.0,
        "end": 3.0,
        "text": "Hello world. How are you?",
        "words": [
            {"word": "Hello", "start": 0.1, "end": 0.4, "score": 1.0},
            {"word": "world", "start": 0.4, "end": 0.8, "score": 1.0},
            {"word": "How", "start": 1.8, "end": 2.0, "score": 1.0},
            {"word": "are", "start": 2.0, "end": 2.2, "score": 1.0},
            {"word": "you", "start": 2.2, "end": 2.5, "score": 1.0},
        ],
        "chars": None,
    }

    result = _split_qwen_aligned_segment(segment)

    assert [item["text"] for item in result] == ["Hello world.", "How are you?"]


def test_qwen_alignment_chunks_and_offsets_windows():
    class FakeQwenModel:
        def __init__(self):
            self.aligner_processor = types.SimpleNamespace(
                encode_timestamp=lambda text, language: (text.split(), text)
            )
            self.calls = []

        def align(self, audio, text, language):
            self.calls.append(
                {
                    "duration": round(len(audio[0]) / SAMPLE_RATE, 3),
                    "text": text,
                    "language": language,
                }
            )
            outputs = {
                "hello world again there": [
                    _FakeAlignItem("hello", 0.1, 0.6),
                    _FakeAlignItem("world", 0.6, 1.0),
                    _FakeAlignItem("again", 150.2, 150.7),
                    _FakeAlignItem("there", 150.7, 151.0),
                ],
                "final bit": [
                    _FakeAlignItem("final", 0.2, 0.5),
                    _FakeAlignItem("bit", 0.5, 0.8),
                ],
            }
            return [_FakeAlignResult(outputs[text])]

    transcript = [
        {"start": 0.0, "end": 100.0, "text": "hello world", "avg_logprob": -0.1},
        {"start": 100.0, "end": 260.0, "text": "again there"},
        {"start": 260.0, "end": 320.0, "text": "final bit"},
    ]
    audio = np.zeros(int(321 * SAMPLE_RATE), dtype=np.float32)
    model = FakeQwenModel()

    result = align(
        transcript=transcript,
        model=model,
        align_model_metadata={
            "language": "en",
            "language_name": "English",
            "dictionary": None,
            "type": "qwen3",
        },
        audio=audio,
        device="cpu",
        return_char_alignments=True,
    )

    assert model.calls == [
        {"duration": 260.0, "text": "hello world again there", "language": "English"},
        {"duration": 60.0, "text": "final bit", "language": "English"},
    ]
    assert [segment["text"] for segment in result["segments"]] == [
        "hello world",
        "again there",
        "final bit",
    ]
    assert result["segments"][0]["start"] == pytest.approx(0.1)
    assert result["segments"][0]["end"] == pytest.approx(1.0)
    assert result["segments"][0]["avg_logprob"] == pytest.approx(-0.1)
    assert result["segments"][0]["chars"] == []
    assert result["segments"][1]["words"] == [
        {"word": "again", "start": 150.2, "end": 150.7, "score": 1.0},
        {"word": "there", "start": 150.7, "end": 151.0, "score": 1.0},
    ]
    assert result["segments"][2]["words"] == [
        {"word": "final", "start": 260.2, "end": 260.5, "score": 1.0},
        {"word": "bit", "start": 260.5, "end": 260.8, "score": 1.0},
    ]
    assert result["word_segments"][-2:] == [
        {"word": "final", "start": 260.2, "end": 260.5, "score": 1.0},
        {"word": "bit", "start": 260.5, "end": 260.8, "score": 1.0},
    ]
