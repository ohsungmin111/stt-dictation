"""pytest 공용 준비물.

app.py는 import할 때 stt.log에 로그 파일 핸들러를 붙이므로, 테스트에서는 루트 로거에 먼저 핸들러를 달아
logging.basicConfig가 아무것도 하지 않게 한다 (테스트가 실제 stt.log를 더럽히지 않도록).
"""
import json
import logging
import threading
import time
from pathlib import Path

logging.getLogger().addHandler(logging.NullHandler())

import numpy as np  # noqa: E402
import pytest  # noqa: E402

BASE = Path(__file__).resolve().parent


class FakeOverlay:
  """미리보기 창 대신 표시 내용을 기록."""

  def __init__(self, enabled=True):
    self.shown = []  # (text, status, phase)
    self.hidden = []

  def show(self, text, status, session, phase, target_hwnd=None):
    self.shown.append((text, status, phase))

  def hide(self, session, delay_ms=0):
    self.hidden.append(session)

  def texts(self):
    return " | ".join(f"{s}: {t}" for t, s, _ in self.shown)


class FakeStream:
  """sounddevice.InputStream 대신. 열릴 때마다 plan에서 동작을 하나씩 꺼낸다.

  loud: 말소리 / quiet: 조용한 방(콜백 정상, 아주 작은 음량) / zero: 0만 들어옴 /
  dead: 활성 상태인데 콜백이 한 번도 안 옴 / talk_then_dead: 잠깐 말소리 뒤 콜백 끊김 /
  quiet_then_loud: 0.6초 조용하다가 말소리
  """
  plan = []
  opened = []
  LEVEL = {"loud": 0.3, "quiet": 0.0001, "zero": 0.0}

  def __init__(self, samplerate=16000, channels=1, dtype="float32", blocksize=1600, device=None,
               callback=None, **kw):
    self.callback = callback
    self.blocksize = blocksize
    self.mode = FakeStream.plan.pop(0) if FakeStream.plan else "loud"
    self.active = False
    self._stop = threading.Event()
    FakeStream.opened.append(self)

  def start(self):
    self.active = True
    if self.mode != "dead":
      threading.Thread(target=self._run, daemon=True).start()

  def _block(self, level):
    return np.full((self.blocksize, 1), level, dtype=np.float32)

  def _run(self):
    t0 = time.monotonic()
    n = 0
    while not self._stop.is_set():
      if self.mode == "talk_then_dead":
        if n >= 5:
          return  # 활성 상태 그대로 콜백만 끊김
        level = 0.3
      elif self.mode == "quiet_then_loud":
        level = 0.0001 if time.monotonic() - t0 < 0.6 else 0.3
      else:
        level = self.LEVEL[self.mode]
      self.callback(self._block(level), self.blocksize, None, None)
      n += 1
      time.sleep(0.02)

  def stop(self):
    self._stop.set()
    self.active = False

  def close(self):
    self.stop()


TEST_DICT = {
  "마바쇼핑": ["마바쇼빙"],
  "다라몰": ["따라몰"],
  "다라몰 계정": ["다라몰 개정"],
  "_보류_내용수정": {"실제": ["실버"]},
}


@pytest.fixture
def make_app(monkeypatch, tmp_path):
  """가짜 마이크·미리보기 창으로 Dictation을 만든다 (실제 장치·키보드는 쓰지 않음)."""
  import app

  FakeStream.plan = []
  FakeStream.opened = []
  monkeypatch.setattr(app, "Overlay", FakeOverlay)
  monkeypatch.setattr(app.sd, "InputStream", FakeStream)
  dict_path = tmp_path / "dictionary.json"
  dict_path.write_text(json.dumps(TEST_DICT, ensure_ascii=False), encoding="utf-8")
  monkeypatch.setattr(app, "DICT_PATH", dict_path)
  monkeypatch.setattr(app, "REVIEW_PATH", tmp_path / "review.jsonl")
  monkeypatch.setattr(app, "foreground_window", lambda: 111)
  made = []

  def _make(plan=(), **overrides):
    FakeStream.plan = list(plan)
    cfg = dict(app.DEFAULT_CONFIG)
    cfg.update(beep=False, live_preview=False, keep_mic_open=True, min_seconds=0.3, review_log=True,
               mic_stall_seconds=0.3, quiet_notice_seconds=0.3, silence_check_seconds=0.3)
    cfg.update(overrides)
    d = app.Dictation(cfg)
    d.model = object()  # 모델 없이 녹음 흐름만 검사
    made.append(d)
    return d

  yield _make
  for d in made:
    d.recording = False
    d.session += 1
    for s in FakeStream.opened:
      s.stop()
