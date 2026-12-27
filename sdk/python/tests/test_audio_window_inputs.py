"""Window length contract for both generations of Audio exports."""

import numpy as np
import pytest

from notsosafety.omni.model_audio import AudioFrontend


def audio_meta():
    return {
        "format": "notsosafety-audio-onnx/2",
        "sample_rate": 16000,
        "n_fft": 512,
        "hop_length": 160,
        "win_length": 512,
        "target_frames": 1008,
        "hop_frames": 504,
        "n_mels": 64,
        "top_db": 120,
        "f_min": 0,
        "f_max": 8000,
        "valid_frames": {
            "name": "valid_frames",
            "dtype": "int64",
            "shape": ["batch"],
            "minimum": 1,
            "maximum": 1008,
        },
    }


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (1, [1]),
        (159, [1]),
        (160, [2]),
        (256, [2]),
        (257, [2]),
        (32000, [201]),
        (161119, [1007]),
        (161120, [1008]),
        (161279, [1008]),
        (161280, [1008, 1008]),
        (368000, [1008] * 4),
    ],
)
def test_windows_carry_unpadded_counts(n, expected):
    front = AudioFrontend(audio_meta())
    pcm = np.zeros(n, dtype=np.float32)
    full = list(front.input_batches(pcm, 2))
    np.testing.assert_array_equal(np.concatenate([x["valid_frames"] for x, _ in full]), expected)
    for inputs, spans in full:
        assert inputs["valid_frames"].dtype == np.int64
        assert inputs["mel"].shape == (len(spans), 64, 1008)
        assert inputs["valid_frames"].shape == (len(spans),)
    assert full[-1][1][-1][1] == pytest.approx(n / 16000)


def test_legacy_has_no_lengths():
    meta = audio_meta()
    meta["format"] = "notsosafety-audio-onnx/1"
    with pytest.raises(ValueError):
        AudioFrontend(meta)
    del meta["valid_frames"]
    old = AudioFrontend(meta)
    pcm = np.random.default_rng(7).normal(0, 0.1, 9000)
    inputs, spans = next(old.input_batches(pcm, 1))
    assert set(inputs) == {"mel"}
    new, other = next(AudioFrontend(audio_meta()).input_batches(pcm, 1))
    np.testing.assert_array_equal(new["mel"], inputs["mel"])
    assert spans == other


@pytest.mark.parametrize(
    ("field", "value"),
    [("dtype", "int32"), ("maximum", 512), ("minimum", 0), ("shape", ["batch", 1]), ("name", "length")],
)
def test_disallows_mismatched_duration_metadata(field, value):
    meta = audio_meta()
    meta["valid_frames"][field] = value
    with pytest.raises(ValueError, match="valid-frame"):
        AudioFrontend(meta)
