"""Tests for the shared TTS engine."""

import queue
import threading
import time
import wave
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pyloudnorm as pyln
import pytest
from scipy.signal import resample_poly

from src.tts import (
    DEFAULT_CONFIG_PATH,
    AudioPlayer,
    AudioSettings,
    PlaybackJob,
    StreamingPlaybackJob,
    VoxtralEngine,
    audio_worker,
    boost_gain,
    clean_text,
    config_env_var,
    discover_models,
    generate_chunks,
    iter_stream_chunks,
    load_config,
    make_output_path,
    normalize_chunks,
    normalize_stream,
    play_audio,
    play_chunks,
    play_stream,
    resolve_config_path,
    save_audio,
    simplify_punctuation,
    start_output_device_change_watcher,
)

_SR = 24000
_TEST_METER = pyln.Meter(float(_SR))


def _drain(q: "queue.Queue[np.ndarray | None]") -> list[np.ndarray | None]:
    """Drain all currently-queued items from a queue without blocking."""
    items: list[np.ndarray | None] = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            return items


def _audio_settings(*, stream: bool = False, normalize_audio: bool = False) -> AudioSettings:
    """Build AudioSettings for worker tests (defaults: buffered, normalization off)."""
    return AudioSettings(
        sample_rate=_SR,
        lead_silence_ms=200,
        normalize_audio=normalize_audio,
        target_lufs=-20.0,
        true_peak_ceiling_db=-1.0,
        min_duration_seconds=0.5,
        meter=_TEST_METER,
        stream=stream,
        streaming_interval=1.0,
        streaming_warmup_seconds=2.0,
    )


def _worker_args(
    work_queue: queue.Queue[str | None],
    model: MagicMock,
    voice: str,
    output_path: Path | None,
) -> tuple[queue.Queue[str | None], VoxtralEngine, MagicMock, str, Path | None, AudioSettings]:
    """Build the positional args tuple for audio_worker (buffered mode, normalization disabled)."""
    return (work_queue, VoxtralEngine(), model, voice, output_path, _audio_settings())


def _make_sine(duration_s: float, freq_hz: float, amplitude: float, sample_rate: int = _SR) -> np.ndarray:
    n = int(duration_s * sample_rate)
    t = np.arange(n, dtype=np.float32) / sample_rate
    return (np.sin(2.0 * np.pi * freq_hz * t) * amplitude).astype(np.float32)


class TestLoadConfig:
    """Tests for the load_config function."""

    def test_raises_if_config_missing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(config_env_var(), str(tmp_path / "nonexistent.yaml"))
        try:
            load_config()
            raise AssertionError("Expected FileNotFoundError")
        except FileNotFoundError:
            pass

    def test_loads_valid_config(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        config_file = tmp_path / "config.yaml"
        config_file.write_text("models_dir: /some/path\n")
        monkeypatch.setenv(config_env_var(), str(config_file))

        config = load_config()
        assert config["models_dir"] == "/some/path"


class TestResolveConfigPath:
    """Tests for config file location resolution."""

    def test_env_override_wins(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        override = tmp_path / "custom.yaml"
        monkeypatch.setenv(config_env_var(), str(override))
        # XDG dir also has a file, but the explicit override must win.
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        (tmp_path / "xdg" / "tts-mcp").mkdir(parents=True)
        (tmp_path / "xdg" / "tts-mcp" / "config.yaml").write_text("x: 1\n")
        assert resolve_config_path() == override

    def test_xdg_used_when_present_and_no_env(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(config_env_var(), raising=False)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        xdg_cfg = tmp_path / "xdg" / "tts-mcp" / "config.yaml"
        xdg_cfg.parent.mkdir(parents=True)
        xdg_cfg.write_text("x: 1\n")
        assert resolve_config_path() == xdg_cfg

    def test_falls_back_to_project_root(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(config_env_var(), raising=False)
        # Point XDG at an empty dir so no XDG config exists.
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "empty"))
        assert resolve_config_path() == DEFAULT_CONFIG_PATH


class TestDiscoverModels:
    """Tests for the discover_models function."""

    def test_discovers_models(self, tmp_path: Path) -> None:
        model_a = tmp_path / "model-a"
        model_a.mkdir()
        (model_a / "model.safetensors").write_bytes(b"fake")

        model_b = tmp_path / "model-b"
        model_b.mkdir()
        (model_b / "model.safetensors").write_bytes(b"fake")

        models = discover_models(tmp_path)
        names = [m.name for m in models]
        assert "model-a" in names
        assert "model-b" in names

    def test_raises_if_dir_missing(self, tmp_path: Path) -> None:
        try:
            discover_models(tmp_path / "nonexistent")
            raise AssertionError("Expected FileNotFoundError")
        except FileNotFoundError:
            pass

    def test_raises_if_no_models(self, tmp_path: Path) -> None:
        try:
            discover_models(tmp_path)
            raise AssertionError("Expected FileNotFoundError")
        except FileNotFoundError:
            pass


class TestVoxtralEngineDiscoverVoices:
    """Tests for VoxtralEngine.discover_voices."""

    def test_discovers_voices(self, tmp_path: Path) -> None:
        voice_dir = tmp_path / "voice_embedding"
        voice_dir.mkdir()
        (voice_dir / "casual_male.safetensors").write_bytes(b"fake")
        (voice_dir / "neutral_female.safetensors").write_bytes(b"fake")

        voices = VoxtralEngine().discover_voices(tmp_path)
        assert voices == ["casual_male", "neutral_female"]

    def test_raises_if_no_voice_dir(self, tmp_path: Path) -> None:
        try:
            VoxtralEngine().discover_voices(tmp_path)
            raise AssertionError("Expected FileNotFoundError")
        except FileNotFoundError:
            pass

    def test_raises_if_no_voices(self, tmp_path: Path) -> None:
        (tmp_path / "voice_embedding").mkdir()
        try:
            VoxtralEngine().discover_voices(tmp_path)
            raise AssertionError("Expected FileNotFoundError")
        except FileNotFoundError:
            pass


class TestPlayAudio:
    """Tests for the play_audio function."""

    @patch("src.tts.player.sd")
    def test_plays_audio_at_sample_rate(self, mock_sd: MagicMock) -> None:
        audio = np.zeros(1000, dtype=np.float32)
        play_audio(audio, 24000)

        mock_sd.play.assert_called_once()
        call_args = mock_sd.play.call_args
        np.testing.assert_array_equal(call_args[0][0], audio)
        assert call_args[0][1] == 24000
        mock_sd.wait.assert_called_once()


class TestSaveAudio:
    """Tests for the save_audio function."""

    def test_saves_wav_file(self, tmp_path: Path) -> None:
        audio = np.zeros(1000, dtype=np.float32)
        output_path = tmp_path / "test.wav"

        save_audio(audio, output_path, sample_rate=24000)

        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_creates_parent_directories(self, tmp_path: Path) -> None:
        audio = np.zeros(1000, dtype=np.float32)
        output_path = tmp_path / "nested" / "dir" / "test.wav"

        save_audio(audio, output_path, sample_rate=24000)

        assert output_path.exists()


class TestGenerateChunks:
    """Tests for the generate_chunks function."""

    def test_returns_list_of_arrays(self):
        mock_model = MagicMock()
        chunk = MagicMock()
        chunk.audio = np.ones(500, dtype=np.float32)
        mock_model.generate.return_value = [chunk]

        result = generate_chunks(VoxtralEngine(), mock_model, "hello", "casual_female", None, 1.0)

        assert len(result) == 1
        assert isinstance(result[0], np.ndarray)
        assert len(result[0]) == 500

    def test_returns_empty_list_when_model_yields_nothing(self):
        mock_model = MagicMock()
        mock_model.generate.return_value = []

        result = generate_chunks(VoxtralEngine(), mock_model, "hello", "casual_female", None, 1.0)

        assert result == []

    def test_passes_text_and_voice_to_model(self):
        mock_model = MagicMock()
        mock_model.generate.return_value = []

        generate_chunks(VoxtralEngine(), mock_model, "test text", "neutral_male", None, 1.0)

        mock_model.generate.assert_called_once_with(text="test text", voice="neutral_male")


class TestIterStreamChunks:
    """Tests for the iter_stream_chunks streaming generator."""

    def test_yields_chunks_and_requests_streaming(self) -> None:
        mock_model = MagicMock()
        c1 = MagicMock(audio=np.ones(100, dtype=np.float32))
        c2 = MagicMock(audio=np.ones(200, dtype=np.float32))
        mock_model.generate.return_value = [c1, c2]

        result = list(iter_stream_chunks(VoxtralEngine(), mock_model, "hello", "casual_female", None, 1.5))

        assert [len(c) for c in result] == [100, 200]
        assert all(c.dtype == np.float32 for c in result)
        mock_model.generate.assert_called_once_with(text="hello", voice="casual_female", stream=True, streaming_interval=1.5)

    def test_skips_zero_length_final_marker(self) -> None:
        mock_model = MagicMock()
        c1 = MagicMock(audio=np.ones(100, dtype=np.float32))
        empty = MagicMock(audio=np.zeros(0, dtype=np.float32))
        mock_model.generate.return_value = [c1, empty]

        result = list(iter_stream_chunks(VoxtralEngine(), mock_model, "hello", "de_male", None, 1.0))

        assert len(result) == 1
        assert len(result[0]) == 100


class TestBoostGain:
    """Tests for the boost_gain helper."""

    def test_returns_one_for_short_audio(self) -> None:
        audio = _make_sine(0.1, 220.0, 0.1)  # shorter than min_duration 0.4s
        assert boost_gain(audio, _SR, -14.0, -1.0, 0.4, _TEST_METER) == 1.0

    def test_returns_one_for_silence(self) -> None:
        audio = np.zeros(_SR, dtype=np.float32)
        assert boost_gain(audio, _SR, -14.0, -1.0, 0.4, _TEST_METER) == 1.0

    def test_boosts_quiet_audio(self) -> None:
        audio = _make_sine(1.0, 220.0, 0.02)  # very quiet
        assert boost_gain(audio, _SR, -14.0, -1.0, 0.4, _TEST_METER) > 1.0

    def test_no_boost_when_already_loud(self) -> None:
        audio = _make_sine(1.0, 220.0, 0.9)  # already above a very low target
        assert boost_gain(audio, _SR, -40.0, -1.0, 0.4, _TEST_METER) == 1.0


class TestNormalizeStream:
    """Tests for warm-up-window streaming normalization."""

    def test_applies_single_gain_from_warmup_to_all_chunks(self) -> None:
        quiet = _make_sine(0.5, 220.0, 0.02)
        chunks = [quiet.copy() for _ in range(6)]  # 3s total; warmup 1.0s fills after 2 chunks

        out = list(
            normalize_stream(
                iter(chunks),
                _SR,
                target_lufs=-14.0,
                true_peak_ceiling_db=-1.0,
                min_duration_seconds=0.4,
                warmup_seconds=1.0,
                meter=_TEST_METER,
            )
        )

        assert len(out) == 6
        base_peak = float(np.max(np.abs(quiet)))
        ratios = [float(np.max(np.abs(o))) / base_peak for o in out]
        assert ratios[0] > 1.0  # boosted
        # One gain measured on the warm-up window, applied uniformly to every chunk.
        assert all(abs(r - ratios[0]) < 1e-3 for r in ratios)

    def test_passthrough_when_no_boost_needed(self) -> None:
        loud = _make_sine(0.5, 220.0, 0.9)
        chunks = [loud.copy() for _ in range(4)]

        out = list(
            normalize_stream(
                iter(chunks),
                _SR,
                target_lufs=-40.0,  # already above → no boost
                true_peak_ceiling_db=-1.0,
                min_duration_seconds=0.4,
                warmup_seconds=1.0,
                meter=_TEST_METER,
            )
        )

        # gain == 1.0 → chunks passed through as the same objects, untouched.
        for produced, original in zip(out, chunks, strict=True):
            assert produced is original

    def test_short_utterance_measures_on_available_audio(self) -> None:
        quiet = _make_sine(0.5, 220.0, 0.02)
        chunks = [quiet.copy()]  # only 0.5s, never fills the 2s warm-up window

        out = list(
            normalize_stream(
                iter(chunks),
                _SR,
                target_lufs=-14.0,
                true_peak_ceiling_db=-1.0,
                min_duration_seconds=0.4,
                warmup_seconds=2.0,
                meter=_TEST_METER,
            )
        )

        assert len(out) == 1
        assert float(np.max(np.abs(out[0]))) > float(np.max(np.abs(quiet)))  # still boosted


class TestPlayStream:
    """Tests for the play_stream producer helper."""

    def test_feeds_chunks_then_sentinel(self) -> None:
        submitted: list[StreamingPlaybackJob] = []
        player = MagicMock()
        player.submit_stream.side_effect = submitted.append

        chunks = [np.ones(3, dtype=np.float32), np.ones(4, dtype=np.float32)]
        play_stream(player, iter(chunks), None, None, None)

        assert len(submitted) == 1
        drained = _drain(submitted[0].chunk_source)
        assert [None if c is None else len(c) for c in drained] == [3, 4, None]

    def test_sends_sentinel_even_when_generation_raises(self) -> None:
        submitted: list[StreamingPlaybackJob] = []
        player = MagicMock()
        player.submit_stream.side_effect = submitted.append

        def _boom() -> "Iterator[np.ndarray]":
            yield np.ones(2, dtype=np.float32)
            raise RuntimeError("gen failed")

        with pytest.raises(RuntimeError, match="gen failed"):
            play_stream(player, _boom(), None, None, None)

        drained = _drain(submitted[0].chunk_source)
        assert drained[-1] is None


class TestPlayStreamCancel:
    """Tests for cancelling generation from play_stream."""

    def test_stops_generating_when_cancelled(self) -> None:
        submitted: list[StreamingPlaybackJob] = []
        player = MagicMock()
        player.submit_stream.side_effect = submitted.append
        cancel = threading.Event()
        generated = 0

        def _endless() -> "Iterator[np.ndarray]":
            nonlocal generated
            while True:
                generated += 1
                if generated == 2:
                    cancel.set()
                yield np.ones(3, dtype=np.float32)

        play_stream(player, _endless(), None, None, None, cancel=cancel)

        # Generation stops at the chunk boundary after the event; the chunk in
        # flight is dropped rather than queued, since nothing will play it.
        assert generated == 2
        drained = _drain(submitted[0].chunk_source)
        assert [None if c is None else len(c) for c in drained] == [3, None]

    def test_passes_cancel_and_on_cancel_to_the_job(self) -> None:
        submitted: list[StreamingPlaybackJob] = []
        player = MagicMock()
        player.submit_stream.side_effect = submitted.append
        cancel = threading.Event()

        def _on_cancel() -> None:
            return

        play_stream(player, iter([]), None, None, None, on_cancel=_on_cancel, cancel=cancel)

        assert submitted[0].cancel is cancel
        assert submitted[0].on_cancel is _on_cancel


class TestAudioPlayerCancel:
    """Tests for cancelling a job the player is already playing."""

    @pytest.fixture(autouse=True)
    def _stable_default_device(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("src.tts.default_output_device_id", lambda: 1)

    @patch("src.tts.player.sd")
    def test_buffered_job_stops_mid_utterance(self, mock_sd: MagicMock, tmp_path: Path) -> None:
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=0)
        cancel = threading.Event()

        # Each chunk is one 100ms write slice at this sample rate, so the event
        # set during the first chunk stops playback before the second.
        mock_stream.write.side_effect = lambda _frames: cancel.set()

        cancelled: list[bool] = []
        completed: list[Path | None] = []
        output_path = tmp_path / "cancelled.wav"
        player.submit(
            PlaybackJob(
                chunks=[np.ones(100, dtype=np.float32)] * 4,
                output_path=output_path,
                on_complete=completed.append,
                on_cancel=lambda: cancelled.append(True),
                cancel=cancel,
            )
        )
        player.close()

        assert cancelled == [True]
        assert completed == []
        assert not output_path.exists()
        assert mock_stream.write.call_count == 1

    @patch("src.tts.player.sd")
    def test_streaming_job_stops_and_saves_nothing(self, mock_sd: MagicMock, tmp_path: Path) -> None:
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=0)
        cancel = threading.Event()
        cancel.set()

        source: queue.Queue[np.ndarray | None] = queue.Queue()
        source.put(np.ones(100, dtype=np.float32))
        source.put(None)

        cancelled: list[bool] = []
        output_path = tmp_path / "cancelled-stream.wav"
        player.submit_stream(
            StreamingPlaybackJob(
                chunk_source=source,
                output_path=output_path,
                on_complete=lambda _path: pytest.fail("cancelled job reported completion"),
                on_cancel=lambda: cancelled.append(True),
                cancel=cancel,
            )
        )
        player.close()

        assert cancelled == [True]
        assert not output_path.exists()
        assert mock_stream.write.call_count == 0

    @patch("src.tts.player.sd")
    def test_cancel_set_after_the_last_chunk_still_completes(self, mock_sd: MagicMock) -> None:
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=0)
        cancel = threading.Event()

        # Cancel lands while the final slice is being written: the audio was
        # played in full, so this is a completion, not a cancellation.
        mock_stream.write.side_effect = lambda _frames: cancel.set()

        completed: list[Path | None] = []
        player.submit(
            PlaybackJob(
                chunks=[np.ones(50, dtype=np.float32)],
                output_path=None,
                on_complete=completed.append,
                on_cancel=lambda: pytest.fail("fully played job reported cancellation"),
                cancel=cancel,
            )
        )
        player.close()

        assert completed == [None]

    @patch("src.tts.player.sd")
    def test_cancelled_job_without_on_cancel_reports_completion(self, mock_sd: MagicMock) -> None:
        mock_sd.OutputStream.return_value = MagicMock()
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=0)
        cancel = threading.Event()
        cancel.set()

        completed: list[Path | None] = []
        player.submit(
            PlaybackJob(
                chunks=[np.ones(100, dtype=np.float32)],
                output_path=None,
                on_complete=completed.append,
                cancel=cancel,
            )
        )
        player.close()

        assert completed == [None]

    @patch("src.tts.player.sd")
    def test_next_job_plays_after_a_cancelled_one(self, mock_sd: MagicMock) -> None:
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=0)
        cancel = threading.Event()
        cancel.set()

        completed: list[Path | None] = []
        player.submit(PlaybackJob(chunks=[np.ones(100, dtype=np.float32)], output_path=None, cancel=cancel))
        player.submit(PlaybackJob(chunks=[np.ones(100, dtype=np.float32)], output_path=None, on_complete=completed.append))
        player.close()

        # The cancelled job wrote nothing; the following one played in full.
        assert mock_stream.write.call_count == 1
        assert completed == [None]


class TestAudioPlayerPause:
    """Tests for pausing a job the player is already playing."""

    @pytest.fixture(autouse=True)
    def _stable_default_device(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("src.tts.default_output_device_id", lambda: 1)

    @patch("src.tts.player.sd")
    def test_buffered_job_holds_while_paused_and_resumes(self, mock_sd: MagicMock) -> None:
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=0)
        pause = threading.Event()

        # The first write sets pause; the player must stop at the next slice
        # boundary instead of continuing through the remaining chunks.
        writes = {"count": 0}

        def _pause_after_first_write(_frames: np.ndarray) -> None:
            writes["count"] += 1
            if writes["count"] == 1:
                pause.set()

        mock_stream.write.side_effect = _pause_after_first_write

        completed: list[Path | None] = []
        player.submit(
            PlaybackJob(
                chunks=[np.ones(100, dtype=np.float32)] * 4,
                output_path=None,
                on_complete=completed.append,
                pause=pause,
            )
        )

        # Give the player a moment to hit the pause wait, then resume.
        deadline = time.monotonic() + 2.0
        while mock_stream.write.call_count < 1 and time.monotonic() < deadline:
            time.sleep(0.01)

        pause.clear()
        player.close()

        assert completed == [None]
        # All four slices played, none lost to the pause.
        assert mock_stream.write.call_count == 4

    @patch("src.tts.player.sd")
    def test_buffered_job_does_not_advance_while_paused(self, mock_sd: MagicMock) -> None:
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=0)
        pause = threading.Event()

        writes = {"count": 0}

        def _pause_after_first_write(_frames: np.ndarray) -> None:
            writes["count"] += 1
            if writes["count"] == 1:
                pause.set()

        mock_stream.write.side_effect = _pause_after_first_write

        player.submit(
            PlaybackJob(
                chunks=[np.ones(100, dtype=np.float32)] * 4,
                output_path=None,
                pause=pause,
            )
        )

        deadline = time.monotonic() + 2.0
        while mock_stream.write.call_count < 1 and time.monotonic() < deadline:
            time.sleep(0.01)

        # While paused, no further slices are written even with time passing.
        time.sleep(0.2)
        assert mock_stream.write.call_count == 1

        pause.clear()
        player.close()

    @patch("src.tts.player.sd")
    def test_cancel_interrupts_a_paused_job(self, mock_sd: MagicMock, tmp_path: Path) -> None:
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=0)
        pause = threading.Event()
        cancel = threading.Event()

        # Pause before any write; then cancel lands while paused and must still
        # stop the job (pause never blocks cancel).
        pause.set()

        cancelled: list[bool] = []
        output_path = tmp_path / "cancelled-while-paused.wav"
        player.submit(
            PlaybackJob(
                chunks=[np.ones(100, dtype=np.float32)] * 4,
                output_path=output_path,
                on_complete=lambda _path: pytest.fail("cancelled job reported completion"),
                on_cancel=lambda: cancelled.append(True),
                cancel=cancel,
                pause=pause,
            )
        )
        time.sleep(0.2)
        cancel.set()
        player.close()

        assert cancelled == [True]
        assert not output_path.exists()
        assert mock_stream.write.call_count == 0

    @patch("src.tts.player.sd")
    def test_streaming_job_holds_while_paused_and_resumes(self, mock_sd: MagicMock) -> None:
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=0)
        pause = threading.Event()

        writes = {"count": 0}

        def _pause_after_first_write(_frames: np.ndarray) -> None:
            writes["count"] += 1
            if writes["count"] == 1:
                pause.set()

        mock_stream.write.side_effect = _pause_after_first_write

        source: queue.Queue[np.ndarray | None] = queue.Queue()
        for _ in range(4):
            source.put(np.ones(100, dtype=np.float32))
        source.put(None)

        completed: list[Path | None] = []
        player.submit_stream(
            StreamingPlaybackJob(
                chunk_source=source,
                output_path=None,
                on_complete=completed.append,
                pause=pause,
            )
        )

        deadline = time.monotonic() + 2.0
        while mock_stream.write.call_count < 1 and time.monotonic() < deadline:
            time.sleep(0.01)

        pause.clear()
        player.close()

        assert completed == [None]
        assert mock_stream.write.call_count == 4


class TestAudioPlayerStreaming:
    """Tests for AudioPlayer streaming playback jobs."""

    @pytest.fixture(autouse=True)
    def _stable_default_device(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("src.tts.default_output_device_id", lambda: 1)

    @patch("src.tts.player.sd")
    def test_writes_streamed_chunks_and_saves(self, mock_sd: MagicMock, tmp_path: Path) -> None:
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=200)

        source: queue.Queue[np.ndarray | None] = queue.Queue()
        for chunk in (np.ones(3, dtype=np.float32), np.ones(4, dtype=np.float32)):
            source.put(chunk)
        source.put(None)

        completed: list[Path | None] = []
        output_path = tmp_path / "stream.wav"
        player.submit_stream(StreamingPlaybackJob(chunk_source=source, output_path=output_path, on_complete=completed.append))
        player.close()

        # Lead silence (1) + two streamed chunks = 3 writes.
        assert mock_stream.write.call_count == 3
        assert completed == [output_path]
        assert output_path.exists()

    @patch("src.tts.player.sd")
    def test_streaming_job_reports_error(self, mock_sd: MagicMock) -> None:
        mock_stream = MagicMock()
        mock_stream.write.side_effect = [None, RuntimeError("device lost")]
        mock_sd.OutputStream.return_value = mock_stream
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=200)

        source: queue.Queue[np.ndarray | None] = queue.Queue()
        source.put(np.ones(3, dtype=np.float32))
        source.put(None)

        errors: list[Exception] = []
        player.submit_stream(StreamingPlaybackJob(chunk_source=source, output_path=None, on_error=errors.append))
        player.close()

        assert len(errors) == 1
        assert "device lost" in str(errors[0])


class TestAudioPlayerSpeed:
    """Tests for the playback speed applied by the AudioPlayer.

    These drive the player with synthetic audio rather than a model, so the
    length ratio they assert is the player's own doing and not the TTS model's
    run-to-run variance.
    """

    @pytest.fixture(autouse=True)
    def _stable_default_device(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("src.tts.default_output_device_id", lambda: 1)

    @staticmethod
    def _tone(samples: int, sample_rate: int = 24000) -> np.ndarray:
        t = np.arange(samples, dtype=np.float32) / sample_rate
        return np.sin(2.0 * np.pi * 200.0 * t).astype(np.float32)

    @staticmethod
    def _written_samples(output_path: Path) -> int:
        with wave.open(str(output_path)) as wf:
            return int(wf.getnframes())

    @patch("src.tts.player.sd")
    def test_buffered_playback_is_stretched(self, mock_sd: MagicMock, tmp_path: Path) -> None:
        mock_sd.OutputStream.return_value = MagicMock()
        player = AudioPlayer(sample_rate=24000, lead_silence_ms=0, speed=1.5)

        output_path = tmp_path / "buffered.wav"
        chunks = list(np.array_split(self._tone(24000), 4))
        player.submit(PlaybackJob(chunks=chunks, output_path=output_path))
        player.close()

        assert self._written_samples(output_path) == pytest.approx(24000 / 1.5, rel=0.05)

    @patch("src.tts.player.sd")
    def test_streaming_playback_is_stretched(self, mock_sd: MagicMock, tmp_path: Path) -> None:
        mock_sd.OutputStream.return_value = MagicMock()
        player = AudioPlayer(sample_rate=24000, lead_silence_ms=0, speed=1.5)

        source: queue.Queue[np.ndarray | None] = queue.Queue()
        for chunk in np.array_split(self._tone(24000), 10):
            source.put(chunk)
        source.put(None)

        output_path = tmp_path / "streamed.wav"
        player.submit_stream(StreamingPlaybackJob(chunk_source=source, output_path=output_path))
        player.close()

        assert self._written_samples(output_path) == pytest.approx(24000 / 1.5, rel=0.05)

    @patch("src.tts.player.sd")
    def test_streaming_and_buffered_agree_on_length(self, mock_sd: MagicMock, tmp_path: Path) -> None:
        """Both playback paths must stretch the same audio to the same length."""
        mock_sd.OutputStream.return_value = MagicMock()
        tone = self._tone(24000)

        buffered_path = tmp_path / "buffered.wav"
        player = AudioPlayer(sample_rate=24000, lead_silence_ms=0, speed=1.5)
        player.submit(PlaybackJob(chunks=list(np.array_split(tone, 4)), output_path=buffered_path))
        player.close()

        streamed_path = tmp_path / "streamed.wav"
        player = AudioPlayer(sample_rate=24000, lead_silence_ms=0, speed=1.5)
        source: queue.Queue[np.ndarray | None] = queue.Queue()
        for chunk in np.array_split(tone, 10):
            source.put(chunk)
        source.put(None)
        player.submit_stream(StreamingPlaybackJob(chunk_source=source, output_path=streamed_path))
        player.close()

        assert self._written_samples(buffered_path) == pytest.approx(self._written_samples(streamed_path), rel=0.02)

    @patch("src.tts.player.sd")
    def test_speed_one_leaves_audio_untouched(self, mock_sd: MagicMock, tmp_path: Path) -> None:
        mock_sd.OutputStream.return_value = MagicMock()
        player = AudioPlayer(sample_rate=24000, lead_silence_ms=0, speed=1.0)

        output_path = tmp_path / "normal.wav"
        chunks = list(np.array_split(self._tone(24000), 4))
        player.submit(PlaybackJob(chunks=chunks, output_path=output_path))
        player.close()

        assert self._written_samples(output_path) == 24000

    def test_out_of_range_speed_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="speed must be between"):
            AudioPlayer(sample_rate=24000, lead_silence_ms=0, speed=99.0)


class TestPlayChunks:
    """Tests for the play_chunks function."""

    @patch("src.tts.player.sd")
    def test_streams_chunks_and_saves_file(self, mock_sd: MagicMock, tmp_path: Path) -> None:
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value.__enter__ = MagicMock(return_value=mock_stream)
        mock_sd.OutputStream.return_value.__exit__ = MagicMock(return_value=False)

        chunks = [np.ones(100, dtype=np.float32), np.ones(200, dtype=np.float32)]
        output_path = tmp_path / "out.wav"

        play_chunks(chunks, output_path, sample_rate=24000, lead_silence_ms=200)

        assert mock_stream.write.call_count == 3
        silence = mock_stream.write.call_args_list[0].args[0]
        assert silence.shape == (4800, 1)
        assert float(np.max(np.abs(silence))) == 0.0
        assert output_path.exists()

    @patch("src.tts.player.sd")
    def test_streams_chunks_without_saving_when_output_path_is_none(self, mock_sd: MagicMock) -> None:
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value.__enter__ = MagicMock(return_value=mock_stream)
        mock_sd.OutputStream.return_value.__exit__ = MagicMock(return_value=False)

        chunks = [np.ones(100, dtype=np.float32), np.ones(200, dtype=np.float32)]

        play_chunks(chunks, None, sample_rate=24000, lead_silence_ms=0)

        assert mock_stream.write.call_count == 2


class TestAudioPlayer:
    """Tests for the warm-stream AudioPlayer."""

    @pytest.fixture(autouse=True)
    def _stable_default_device(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Default output device never changes unless a test overrides this.
        monkeypatch.setattr("src.tts.default_output_device_id", lambda: 1)

    @patch("src.tts.player.sd")
    def test_reuses_warm_stream_across_jobs(self, mock_sd: MagicMock) -> None:
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=200)

        player.submit(PlaybackJob(chunks=[np.ones(3, dtype=np.float32)], output_path=None))
        player.submit(PlaybackJob(chunks=[np.ones(4, dtype=np.float32)], output_path=None))
        player.close()

        # One warm stream is reused across both jobs while the default device is unchanged.
        mock_sd.OutputStream.assert_called_once_with(samplerate=1000, channels=1, dtype="float32")
        assert mock_stream.start.call_count == 1
        # Lead silence written once at open, then one chunk per job = 3 writes total.
        assert mock_stream.write.call_count == 3
        silence = mock_stream.write.call_args_list[0].args[0]
        assert silence.shape == (200, 1)
        assert float(np.max(np.abs(silence))) == 0.0

    @patch("src.tts.player.sd")
    def test_keeps_warm_stream_across_transient_device_id_blips(self, mock_sd: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
        # The HAL can report transient/aggregate device ids mid-playback; the warm
        # stream must NOT reopen on them. Device switches are handled out-of-band by
        # the process-restart watcher, not by per-utterance reopen.
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream
        ids = iter([1, 99, 2, 1])  # bouncing values that must be ignored by playback
        monkeypatch.setattr("src.tts.default_output_device_id", lambda: next(ids, 1))
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=200)

        player.submit(PlaybackJob(chunks=[np.ones(3, dtype=np.float32)], output_path=None))
        player.submit(PlaybackJob(chunks=[np.ones(4, dtype=np.float32)], output_path=None))
        player.close()

        # One warm stream, opened and started once, reused across both jobs despite
        # bouncing device ids — no per-utterance reopen. (The single close is normal
        # player-shutdown teardown, not a device-change reopen.)
        mock_sd.OutputStream.assert_called_once_with(samplerate=1000, channels=1, dtype="float32")
        assert mock_stream.start.call_count == 1
        assert mock_stream.close.call_count == 1

    @patch("src.tts.player.sd")
    def test_reopens_and_rewarms_after_stream_write_error(self, mock_sd: MagicMock) -> None:
        first_stream = MagicMock()
        second_stream = MagicMock()
        first_stream.write.side_effect = [None, RuntimeError("device lost")]
        mock_sd.OutputStream.side_effect = [first_stream, second_stream]

        errors: list[Exception] = []
        completed: list[Path | None] = []
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=200)

        player.submit(
            PlaybackJob(
                chunks=[np.ones(3, dtype=np.float32)],
                output_path=None,
                on_error=errors.append,
            )
        )
        player.submit(
            PlaybackJob(
                chunks=[np.ones(4, dtype=np.float32)],
                output_path=None,
                on_complete=completed.append,
            )
        )
        player.close()

        assert mock_sd.OutputStream.call_count == 2
        assert len(errors) == 1
        assert "device lost" in str(errors[0])
        assert completed == [None]
        first_silence = first_stream.write.call_args_list[0].args[0]
        second_silence = second_stream.write.call_args_list[0].args[0]
        assert first_silence.shape == (200, 1)
        assert second_silence.shape == (200, 1)

    @patch("src.tts.player.sd")
    def test_close_raises_unhandled_playback_error(self, mock_sd: MagicMock) -> None:
        mock_stream = MagicMock()
        mock_stream.write.side_effect = [None, RuntimeError("device lost")]
        mock_sd.OutputStream.return_value = mock_stream
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=200)

        player.submit(PlaybackJob(chunks=[np.ones(3, dtype=np.float32)], output_path=None))

        with pytest.raises(RuntimeError, match="device lost"):
            player.close()

    @patch("src.tts.player.sd")
    def test_refreshes_audio_devices_before_opening_stream(self, mock_sd: MagicMock) -> None:
        mock_sd.OutputStream.return_value = MagicMock()
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=200)

        player.submit(PlaybackJob(chunks=[np.ones(3, dtype=np.float32)], output_path=None))
        player.close()

        assert mock_sd._terminate.call_count == 1
        assert mock_sd._initialize.call_count == 1
        names = [call[0] for call in mock_sd.mock_calls]
        assert names.index("_terminate") < names.index("_initialize") < names.index("OutputStream")

    @patch("src.tts.player.sd")
    def test_refreshes_audio_devices_again_when_reopening_after_error(self, mock_sd: MagicMock) -> None:
        first_stream = MagicMock()
        second_stream = MagicMock()
        first_stream.write.side_effect = [None, RuntimeError("device lost")]
        mock_sd.OutputStream.side_effect = [first_stream, second_stream]

        errors: list[Exception] = []
        player = AudioPlayer(sample_rate=1000, lead_silence_ms=200)

        player.submit(PlaybackJob(chunks=[np.ones(3, dtype=np.float32)], output_path=None, on_error=errors.append))
        player.submit(PlaybackJob(chunks=[np.ones(4, dtype=np.float32)], output_path=None))
        player.close()

        assert mock_sd.OutputStream.call_count == 2
        assert mock_sd._terminate.call_count == 2
        assert mock_sd._initialize.call_count == 2
        assert len(errors) == 1


class TestAudioWorker:
    """Tests for the audio_worker function."""

    @patch("src.tts.player.sd")
    def test_processes_text_and_signals_done(self, mock_sd: MagicMock, tmp_path: Path) -> None:
        mock_model = MagicMock()
        chunk = MagicMock()
        chunk.audio = np.ones(100, dtype=np.float32)
        mock_model.generate.return_value = [chunk]
        mock_sd.OutputStream.return_value = MagicMock()

        work_queue: queue.Queue[str | None] = queue.Queue()
        work_queue.put("hello world")
        work_queue.put(None)

        t = threading.Thread(
            target=audio_worker,
            args=_worker_args(work_queue, mock_model, "casual_female", tmp_path / "out.wav"),
        )
        t.start()
        t.join(timeout=5)

        assert not t.is_alive()
        mock_model.generate.assert_called_once_with(text="hello world", voice="casual_female")

    @patch("src.tts.player.sd")
    def test_processes_multiple_items(self, mock_sd: MagicMock, tmp_path: Path) -> None:
        mock_model = MagicMock()
        chunk = MagicMock()
        chunk.audio = np.ones(100, dtype=np.float32)
        mock_model.generate.return_value = [chunk]
        mock_sd.OutputStream.return_value = MagicMock()

        work_queue: queue.Queue[str | None] = queue.Queue()
        work_queue.put("first")
        work_queue.put("second")
        work_queue.put(None)

        t = threading.Thread(
            target=audio_worker,
            args=_worker_args(work_queue, mock_model, "neutral_male", tmp_path / "out.wav"),
        )
        t.start()
        t.join(timeout=5)

        assert not t.is_alive()
        assert mock_model.generate.call_count == 2

    @patch("src.tts.player.sd")
    def test_shuts_down_on_none_sentinel(self, mock_sd: MagicMock, tmp_path: Path) -> None:
        mock_model = MagicMock()

        work_queue: queue.Queue[str | None] = queue.Queue()
        work_queue.put(None)

        t = threading.Thread(
            target=audio_worker,
            args=_worker_args(work_queue, mock_model, "casual_female", tmp_path / "out.wav"),
        )
        t.start()
        t.join(timeout=5)

        assert not t.is_alive()
        mock_model.generate.assert_not_called()
        mock_sd.OutputStream.assert_not_called()

    @patch("src.tts.player.sd")
    def test_processes_text_with_no_save(self, mock_sd: MagicMock) -> None:
        mock_model = MagicMock()
        chunk = MagicMock()
        chunk.audio = np.ones(100, dtype=np.float32)
        mock_model.generate.return_value = [chunk]
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream

        work_queue: queue.Queue[str | None] = queue.Queue()
        work_queue.put("hello world")
        work_queue.put(None)

        t = threading.Thread(
            target=audio_worker,
            args=_worker_args(work_queue, mock_model, "casual_female", None),
        )
        t.start()
        t.join(timeout=5)

        assert not t.is_alive()
        mock_model.generate.assert_called_once_with(text="hello world", voice="casual_female")
        assert mock_stream.write.call_count == 2

    @patch("src.tts.player.sd")
    def test_streaming_mode_plays_chunks_as_generated(self, mock_sd: MagicMock, tmp_path: Path) -> None:
        mock_model = MagicMock()
        c1 = MagicMock(audio=np.ones(100, dtype=np.float32))
        c2 = MagicMock(audio=np.ones(200, dtype=np.float32))
        mock_model.generate.return_value = [c1, c2]
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream

        work_queue: queue.Queue[str | None] = queue.Queue()
        work_queue.put("hello world")
        work_queue.put(None)

        args = (
            work_queue,
            VoxtralEngine(),
            mock_model,
            "casual_female",
            tmp_path / "out.wav",
            _audio_settings(stream=True),
        )
        t = threading.Thread(target=audio_worker, args=args)
        t.start()
        t.join(timeout=5)

        assert not t.is_alive()
        mock_model.generate.assert_called_once_with(text="hello world", voice="casual_female", stream=True, streaming_interval=1.0)
        # Lead silence (1) + two streamed chunks = 3 writes.
        assert mock_stream.write.call_count == 3
        assert (tmp_path / "out.wav").exists()


class TestMakeOutputPath:
    """Tests for the make_output_path function."""

    def test_returns_path_in_output_dir(self, tmp_path: Path) -> None:
        result = make_output_path(tmp_path)

        assert result.parent == tmp_path
        assert result.name.startswith("speech_")
        assert result.suffix == ".wav"

    def test_includes_timestamp(self, tmp_path: Path) -> None:
        result = make_output_path(tmp_path)

        parts = result.stem.split("_")
        assert len(parts) == 3
        assert parts[0] == "speech"
        assert len(parts[1]) == 8
        assert len(parts[2]) == 6


class TestCleanText:
    """Tests for the clean_text function."""

    def test_strips_and_collapses_spaces(self):
        assert clean_text("  hello   world  ") == "hello world"

    def test_collapses_newlines(self):
        assert clean_text("line1\n\n\nline2") == "line1\nline2"

    def test_whitespace_only_returns_empty(self):
        assert clean_text("   ") == ""

    def test_already_clean_unchanged(self):
        assert clean_text("hello") == "hello"

    def test_tabs_collapsed_to_space(self):
        assert clean_text("\t\thello\t\tworld") == "hello world"

    def test_mixed_whitespace(self):
        assert clean_text("  hello \t world \n\n next  ") == "hello world \n next"


class TestSimplifyPunctuation:
    """Tests for the simplify_punctuation function."""

    def test_comma_removed_exclamation_to_period(self):
        assert simplify_punctuation("Hello, world!") == "Hello world."

    def test_ellipsis_and_question_mark(self):
        assert simplify_punctuation("Wait... what?") == "Wait. what."

    def test_brackets_to_periods(self):
        assert simplify_punctuation("(yes) [no] {maybe}") == "yes. no. maybe."

    def test_quotes_and_comma(self):
        assert simplify_punctuation('He said, "really?"') == "He said. really."

    def test_colon_to_period_preserves_decimal(self):
        assert simplify_punctuation("Price: $5.00") == "Price. $5.00"

    def test_em_dash_to_period(self):
        assert simplify_punctuation("Hello—world") == "Hello. world"

    def test_periods_with_spaces_collapsed(self):
        assert simplify_punctuation("A. . .B") == "A. B"

    def test_already_simplified_unchanged(self):
        assert simplify_punctuation("No change needed.") == "No change needed."

    def test_fullwidth_comma_removed(self):
        assert simplify_punctuation("Hello， world") == "Hello world"

    def test_smart_quotes_to_period(self):
        assert simplify_punctuation("“Hello”") == "Hello."

    def test_en_dash_to_period(self):
        assert simplify_punctuation("A–B") == "A. B"

    def test_ellipsis_character(self):
        assert simplify_punctuation("Wait… what") == "Wait. what"

    def test_semicolon_to_period(self):
        assert simplify_punctuation("first; second") == "first. second"


class TestNormalizeChunks:
    """Tests for the normalize_chunks function."""

    def test_passthrough_when_already_loud_enough(self):
        chunk = _make_sine(duration_s=1.0, freq_hz=440.0, amplitude=0.5)
        chunks = [chunk]

        result = normalize_chunks(
            chunks,
            sample_rate=_SR,
            target_lufs=-20.0,
            true_peak_ceiling_db=-1.0,
            min_duration_seconds=0.5,
            meter=_TEST_METER,
        )

        assert len(result) == 1
        assert np.array_equal(result[0], chunk)
        assert result[0] is chunk  # passthrough returns the exact original list

    def test_boost_applied_when_quiet(self):
        quiet = _make_sine(duration_s=2.0, freq_hz=440.0, amplitude=0.01)
        chunks = [quiet]

        result = normalize_chunks(
            chunks,
            sample_rate=_SR,
            target_lufs=-20.0,
            true_peak_ceiling_db=-1.0,
            min_duration_seconds=0.5,
            meter=_TEST_METER,
        )

        assert len(result) == 1
        assert result[0].shape == quiet.shape

        input_peak = float(np.max(np.abs(quiet)))
        output_peak = float(np.max(np.abs(result[0])))
        assert output_peak > input_peak  # was boosted

        fresh_meter = pyln.Meter(float(_SR))
        measured = float(fresh_meter.integrated_loudness(np.concatenate(result)))
        # Either we hit the target, or we were gain-capped by true-peak headroom.
        ceiling_linear = 10.0 ** (-1.0 / 20.0)
        assert output_peak <= ceiling_linear + 1e-6
        assert measured <= -20.0 + 1.0  # not overshooting target by more than 1 LU

    def test_gain_capped_by_true_peak_headroom(self):
        # Input amplitude 0.5 -> TP around -6 dBFS, leaving ~5 dB of boost headroom
        # before the -1 dBTP ceiling. Target of 0.0 LUFS is unreachable and would
        # require far more than 5 dB of gain, so the true-peak cap must engage
        # and the output TP must not exceed the ceiling.
        medium = _make_sine(duration_s=2.0, freq_hz=440.0, amplitude=0.5)
        chunks = [medium]

        result = normalize_chunks(
            chunks,
            sample_rate=_SR,
            target_lufs=0.0,  # unreachable without clipping
            true_peak_ceiling_db=-1.0,
            min_duration_seconds=0.5,
            meter=_TEST_METER,
        )

        concatenated = np.concatenate(result)
        oversampled = resample_poly(concatenated, up=4, down=1)
        output_tp = float(np.max(np.abs(oversampled)))
        ceiling_linear = 10.0 ** (-1.0 / 20.0)
        assert output_tp <= ceiling_linear + 1e-6  # ceiling never exceeded
        # And the cap actually kicked in: output is meaningfully louder than input.
        assert output_tp > 0.5 * 1.5  # input peak was ~0.5; gain was applied

    def test_short_audio_passthrough(self):
        short = _make_sine(duration_s=0.3, freq_hz=440.0, amplitude=0.01)
        chunks = [short]

        result = normalize_chunks(
            chunks,
            sample_rate=_SR,
            target_lufs=-20.0,
            true_peak_ceiling_db=-1.0,
            min_duration_seconds=0.5,
            meter=_TEST_METER,
        )

        assert result is chunks
        assert np.array_equal(result[0], short)

    def test_silent_audio_passthrough(self):
        silent = np.zeros(int(2.0 * _SR), dtype=np.float32)
        chunks = [silent]

        result = normalize_chunks(
            chunks,
            sample_rate=_SR,
            target_lufs=-20.0,
            true_peak_ceiling_db=-1.0,
            min_duration_seconds=0.5,
            meter=_TEST_METER,
        )

        assert result is chunks
        assert np.array_equal(result[0], silent)

    def test_chunk_boundaries_preserved(self):
        full = _make_sine(duration_s=20000 / _SR, freq_hz=440.0, amplitude=0.01)
        assert len(full) == 20000
        chunks = [full[:5000].copy(), full[5000:17000].copy(), full[17000:].copy()]
        original_lens = [len(c) for c in chunks]

        result = normalize_chunks(
            chunks,
            sample_rate=_SR,
            target_lufs=-20.0,
            true_peak_ceiling_db=-1.0,
            min_duration_seconds=0.5,
            meter=_TEST_METER,
        )

        assert [len(c) for c in result] == original_lens
        assert np.concatenate(result).shape == (20000,)

    def test_float32_dtype_preserved(self):
        quiet = _make_sine(duration_s=2.0, freq_hz=440.0, amplitude=0.01)
        chunks = [quiet]

        result = normalize_chunks(
            chunks,
            sample_rate=_SR,
            target_lufs=-20.0,
            true_peak_ceiling_db=-1.0,
            min_duration_seconds=0.5,
            meter=_TEST_METER,
        )

        for c in result:
            assert c.dtype == np.float32


def test_output_device_change_watcher_fires_on_change() -> None:
    """A sustained default-output-device change calls on_change with the new device id."""
    devices = [1, 1, 2, 2, 2]
    idx = {"i": 0}

    def fake_get_device() -> int | None:
        i = idx["i"]
        idx["i"] = min(i + 1, len(devices) - 1)
        return devices[i]

    fired = threading.Event()
    seen: dict[str, int] = {}

    def on_change(new_device: int) -> None:
        seen["device"] = new_device
        fired.set()

    stop = threading.Event()
    thread = start_output_device_change_watcher(
        poll_interval_s=0.01,
        get_device=fake_get_device,
        on_change=on_change,
        stop_event=stop,
        flap_grace_s=0.0,
    )
    assert fired.wait(2.0), "watcher did not fire on a sustained device change"
    assert seen["device"] == 2
    stop.set()
    thread.join(timeout=1.0)


def test_output_device_change_watcher_stable_no_fire() -> None:
    """A stable default device never triggers on_change."""
    fired = threading.Event()
    stop = threading.Event()
    thread = start_output_device_change_watcher(
        poll_interval_s=0.01,
        get_device=lambda: 7,
        on_change=lambda _dev: fired.set(),
        stop_event=stop,
    )
    assert not fired.wait(0.1)
    stop.set()
    thread.join(timeout=1.0)


def test_output_device_change_watcher_ignores_single_poll_blip() -> None:
    """A one-poll excursion to another device id does not restart the process.

    The HAL reports transient device ids mid-playback. Acting on the first
    differing poll restarted the process hundreds of times, so the watcher must
    wait for the same new device on consecutive polls.
    """
    devices = [1, 2, 1, 1, 1]
    idx = {"i": 0}

    def fake_get_device() -> int | None:
        i = idx["i"]
        idx["i"] = min(i + 1, len(devices) - 1)
        return devices[i]

    fired = threading.Event()
    stop = threading.Event()
    thread = start_output_device_change_watcher(
        poll_interval_s=0.01,
        get_device=fake_get_device,
        on_change=lambda _dev: fired.set(),
        stop_event=stop,
    )
    assert not fired.wait(0.3), "watcher fired on a one-poll blip"
    stop.set()
    thread.join(timeout=1.0)


def test_output_device_change_watcher_ignores_bouncing_blips() -> None:
    """A blip that bounces through different ids never reaches a sustained streak.

    This is the observed production pattern (170 -> 126, 125 -> 1543, 125 -> 202,
    ...), where each poll reports a different non-boot id.
    """
    devices = [1, 170, 126, 125, 202, 670, 168, 1]
    idx = {"i": 0}

    def fake_get_device() -> int | None:
        i = idx["i"]
        idx["i"] = min(i + 1, len(devices) - 1)
        return devices[i]

    fired = threading.Event()
    stop = threading.Event()
    thread = start_output_device_change_watcher(
        poll_interval_s=0.01,
        get_device=fake_get_device,
        on_change=lambda _dev: fired.set(),
        stop_event=stop,
    )
    assert not fired.wait(0.4), "watcher fired on bouncing transient blips"
    stop.set()
    thread.join(timeout=1.0)


def test_output_device_change_watcher_requires_consecutive_polls() -> None:
    """The same new device must be seen sustained_polls times before firing."""
    devices = [1, 2, 2, 2]
    idx = {"i": 0}

    def fake_get_device() -> int | None:
        i = idx["i"]
        idx["i"] = min(i + 1, len(devices) - 1)
        return devices[i]

    fired = threading.Event()
    stop = threading.Event()
    thread = start_output_device_change_watcher(
        poll_interval_s=0.01,
        get_device=fake_get_device,
        on_change=lambda _dev: fired.set(),
        stop_event=stop,
        sustained_polls=3,
        flap_grace_s=0.0,
    )
    assert fired.wait(2.0), "watcher did not fire after 3 consecutive differing polls"
    stop.set()
    thread.join(timeout=1.0)


def test_output_device_change_watcher_rejects_invalid_sustained_polls() -> None:
    """A sustained_polls below 1 is a programming error, not a silent default."""
    with pytest.raises(ValueError, match="sustained_polls must be >= 1"):
        start_output_device_change_watcher(
            poll_interval_s=0.01,
            get_device=lambda: 1,
            on_change=lambda _dev: None,
            stop_event=threading.Event(),
            sustained_polls=0,
        )


def test_output_device_change_watcher_rejects_negative_flap_grace() -> None:
    """A negative flap grace is a programming error, not a silent default."""
    with pytest.raises(ValueError, match="flap_grace_s must be >= 0"):
        start_output_device_change_watcher(
            poll_interval_s=0.01,
            get_device=lambda: 1,
            on_change=lambda _dev: None,
            stop_event=threading.Event(),
            flap_grace_s=-1.0,
        )


def test_output_device_change_watcher_ignores_change_that_reverts_inside_grace(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A device that leaves and returns inside the flap grace does not restart the process.

    This is the observed production pattern (2026-12-08): the Audeze Maxwell USB
    dongle dropped to the built-in speakers and returned ~32s later, so a plain
    sustain debounce restarted the process on the way out and again on the way
    back — dropping every connected MCP client twice.
    """
    devices = [1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1]
    idx = {"i": 0}

    def fake_get_device() -> int | None:
        i = idx["i"]
        idx["i"] = min(i + 1, len(devices) - 1)
        return devices[i]

    fired = threading.Event()
    stop = threading.Event()
    thread = start_output_device_change_watcher(
        poll_interval_s=0.01,
        get_device=fake_get_device,
        on_change=lambda _dev: fired.set(),
        stop_event=stop,
        flap_grace_s=5.0,
    )
    assert not fired.wait(0.5), "watcher restarted the process for a device that reverted"
    stop.set()
    thread.join(timeout=1.0)
    assert "returned to 1 inside the 5s flap grace; not restarting" in capsys.readouterr().err


def test_output_device_change_watcher_fires_after_grace_when_change_persists() -> None:
    """A change still in place when the flap grace closes does restart the process."""
    devices = [1, 2, 2, 2, 2, 2, 2, 2, 2, 2]
    idx = {"i": 0}

    def fake_get_device() -> int | None:
        i = idx["i"]
        idx["i"] = min(i + 1, len(devices) - 1)
        return devices[i]

    fired = threading.Event()
    stop = threading.Event()
    thread = start_output_device_change_watcher(
        poll_interval_s=0.01,
        get_device=fake_get_device,
        on_change=lambda _dev: fired.set(),
        stop_event=stop,
        flap_grace_s=0.05,
    )
    assert fired.wait(2.0), "watcher did not fire after the flap grace closed"
    stop.set()
    thread.join(timeout=1.0)


def test_output_device_change_watcher_grace_restarts_candidate_on_further_change() -> None:
    """A second device inside the grace restarts the grace for the new device.

    Without this, a flapping pair could keep one candidate's deadline alive and
    restart the process for a device that is no longer the default.
    """
    devices = [1, 2, 2, 2, 3, 3, 3, 3, 3, 3]
    idx = {"i": 0}

    def fake_get_device() -> int | None:
        i = idx["i"]
        idx["i"] = min(i + 1, len(devices) - 1)
        return devices[i]

    fired = threading.Event()
    seen: dict[str, int] = {}

    def on_change(new_device: int) -> None:
        seen["device"] = new_device
        fired.set()

    stop = threading.Event()
    thread = start_output_device_change_watcher(
        poll_interval_s=0.01,
        get_device=fake_get_device,
        on_change=on_change,
        stop_event=stop,
        flap_grace_s=0.05,
    )
    assert fired.wait(2.0), "watcher did not fire for the device that persisted"
    assert seen["device"] == 3
    stop.set()
    thread.join(timeout=1.0)
