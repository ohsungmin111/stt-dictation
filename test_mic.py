"""마이크 감시 테스트 (검토서 1~4번 재현): python -m pytest test_mic.py

가짜 마이크(FakeStream)로 F9 누름(_start) → 오디오 콜백 → F9 뗌(_stop) 흐름을 그대로 돌린다.
시간 설정은 짧게 줄였다 (콜백 끊김 0.3초, 무음 안내 0.3초).
"""
import time
from collections import deque

import numpy as np
import pytest

from conftest import FakeStream
from micwatch import GIVE_UP, HEARD, OK, QUIET, RECONNECT, MicWatch


def wait_until(cond, timeout=2.0):
  end = time.monotonic() + timeout
  while time.monotonic() < end:
    if cond():
      return True
    time.sleep(0.02)
  return cond()


# ---------- 1번: 콜백이 끊기면 영원히 기다림 ----------
def test_no_callbacks_after_f9_triggers_reconnect(make_app):
  """장치는 활성인데 F9 이후 콜백이 0회 → 샘플 수가 아니라 '콜백 없는 시간'으로 재연결한다."""
  d = make_app(plan=["dead", "loud"])
  d._start()
  assert wait_until(lambda: len(FakeStream.opened) >= 2, 2.0), "콜백이 안 오는데 재연결하지 않음"
  time.sleep(0.3)
  d._stop()
  assert d.jobs.qsize() == 1, "재연결 뒤 들어온 말이 인식으로 넘어가야 함"


def test_no_callbacks_until_release_reports_device_error(make_app):
  """재연결해도 계속 콜백이 없으면 장치 오류를 표시하고, 키를 떼도 '너무 짧음'으로 조용히 끝내지 않는다."""
  d = make_app(plan=["dead"] * 6)
  d._start()
  time.sleep(1.5)
  d._stop()
  shown = d.overlay.texts()
  assert "장치 오류" in shown, shown
  assert "마이크 신호가 오지 않았어요" in shown, shown
  assert d.jobs.qsize() == 0


# ---------- 2번: 첫 소리 뒤 감시 종료 / 사전 녹음 클릭음 ----------
def test_preroll_click_does_not_hide_silent_recording(make_app):
  """F9 직전 0.3초에 클릭음, F9 이후 0만 들어옴 → 무음 녹음으로 판단해야 한다 (클릭음으로 통과 금지)."""
  d = make_app(plan=["zero", "loud"])
  d.preroll = deque([np.full(1600, 0.5, dtype=np.float32)], maxlen=3)
  d._start()
  time.sleep(0.6)
  d._stop()
  assert d.jobs.qsize() == 0, "클릭음 때문에 무음 녹음이 인식으로 넘어감"
  assert "말이 녹음되지 않았어요" in d.overlay.texts()


def test_monitoring_continues_after_first_sound(make_app):
  """잠깐 소리가 들어온 뒤 콜백이 끊겨도 감시가 계속돼 재연결한다."""
  d = make_app(plan=["talk_then_dead", "loud"])
  d._start()
  assert wait_until(lambda: len(FakeStream.opened) >= 2, 2.0), "첫 소리 뒤 감시가 끝나 재연결하지 않음"
  d._stop()


# ---------- 3번: 정상 마이크에서 조용히 기다리면 스트림을 닫음 ----------
def test_quiet_but_alive_stream_is_not_reconnected(make_app):
  """콜백은 정상이고 소리만 작음(생각 중) → 스트림을 닫지 않고 안내만 한다."""
  d = make_app(plan=["quiet", "loud"])
  d.ensure_stream()
  d._start()
  time.sleep(1.0)
  assert len(FakeStream.opened) == 1, "낮은 음량만으로 스트림을 다시 열었음"
  assert FakeStream.opened[0].active
  assert "아직 소리가 안 들려요" in d.overlay.texts()
  d._stop()


def test_think_then_speak_keeps_first_syllable(make_app):
  """조용히 0.6초 생각한 뒤 말하기 시작 → 재연결 없이 같은 스트림에서 말이 그대로 녹음된다."""
  d = make_app(plan=["quiet_then_loud"])
  d.ensure_stream()
  d._start()
  time.sleep(1.2)
  assert len(FakeStream.opened) == 1
  frames = list(d.buffer)
  d._stop()
  assert d.jobs.qsize() == 1
  levels = [float(np.max(np.abs(f))) for f in frames]
  first_loud = next(i for i, lv in enumerate(levels) if lv >= 0.3)
  assert first_loud > 0 and all(lv < 0.001 for lv in levels[:first_loud])  # 끊김 없이 이어짐


# ---------- 4번: 상시 마이크를 꺼도 무음 녹음 뒤 장치가 열린 채 남음 ----------
def test_silent_stop_without_keep_mic_open_leaves_device_closed(make_app):
  d = make_app(plan=["zero", "loud"], keep_mic_open=False)
  d._start()
  time.sleep(0.6)
  d._stop()
  assert d.stream is None, "상시 마이크를 끈 모드인데 무음 뒤 장치를 다시 열었음"
  assert all(not s.active for s in FakeStream.opened)
  assert "다음에 F9를 누르면" in d.overlay.texts()


def test_silent_stop_with_keep_mic_open_reopens(make_app):
  """상시 마이크 모드에서는 무음 녹음 뒤(F9를 뗀 뒤) 바로 다시 열어 다음 누름이 들리게 한다."""
  d = make_app(plan=["zero", "loud"])
  d.ensure_stream()
  d._start()
  time.sleep(0.6)
  d._stop()
  assert d.stream is not None and d.stream.active and len(FakeStream.opened) == 2


# ---------- 판단 로직 단위 테스트 ----------
def test_micwatch_decisions():
  w = MicWatch(0.0, threshold=0.001, stall_seconds=1.0, quiet_seconds=2.0, max_retries=2)
  assert w.check(0.5, True) == (OK, None)
  assert w.check(1.0, True)[0] == RECONNECT  # 콜백 0회로 1초
  w.reconnected(1.1)
  assert w.check(1.5, True) == (OK, None)
  assert w.check(1.5, False)[0] == RECONNECT  # 스트림 비활성
  w.reconnected(1.6)
  assert w.check(2.7, True)[0] == GIVE_UP  # 재시도 소진
  assert w.check(3.0, True) == (OK, None)  # 장치 오류 표시는 한 번만


def test_micwatch_quiet_only_notifies():
  w = MicWatch(0.0, threshold=0.001, stall_seconds=1.0, quiet_seconds=2.0)
  t = 0.0
  results = []
  while t < 3.0:
    w.on_audio(t, np.full(1600, 0.0002, dtype=np.float32))
    results.append(w.check(t, True)[0])
    t += 0.1
  assert RECONNECT not in results and results.count(QUIET) == 1
  w.on_audio(3.1, np.full(1600, 0.2, dtype=np.float32))
  assert w.check(3.1, True)[0] == HEARD


@pytest.mark.parametrize("level", [0.0, 0.0001, 0.0003])
def test_micwatch_never_reconnects_on_low_level_alone(level):
  """헤드셋 절전 기록(최대 0.0000~0.0003)과 조용한 방을 음량만으로는 구분할 수 없으므로 재연결하지 않는다."""
  w = MicWatch(0.0, threshold=0.001, stall_seconds=1.0, quiet_seconds=2.0)
  for i in range(100):
    w.on_audio(i * 0.1, np.full(1600, level, dtype=np.float32))
    assert w.check(i * 0.1, True)[0] != RECONNECT


if __name__ == "__main__":
  raise SystemExit(pytest.main([__file__, "-q"]))
