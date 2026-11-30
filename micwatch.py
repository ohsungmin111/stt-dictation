"""
녹음 중 마이크 상태 판단 (장치와 무관한 순수 로직 — 테스트용으로 분리).

원칙
- 재연결은 '장치 문제'일 때만 한다: 오디오 콜백이 일정 시간 안 옴 / 스트림이 비활성 / 장치 오류.
- 콜백은 정상인데 소리만 작은 경우는 재연결하지 않는다. 사용자가 F9를 누르고 생각하다 말할 수 있으므로
  스트림을 닫으면 첫 음절을 놓친다. 이때는 안내만 하고, 재연결은 사용자가 F9를 뗐다 다시 누르는 것으로 고른다.
- 감시는 첫 소리가 들어온 뒤에도 녹음이 끝날 때까지 계속한다.
- 누르기 직전 사전 녹음(preroll)은 인식에는 쓰지만 감시에는 넣지 않는다 (클릭음 하나로 무음이 가려지지 않게).
"""
import numpy as np

OK, RECONNECT, GIVE_UP, QUIET, HEARD = "ok", "reconnect", "give_up", "quiet", "heard"


class MicWatch:
  def __init__(self, now, threshold, stall_seconds=1.0, quiet_seconds=2.0, max_retries=2):
    self.threshold = threshold
    self.stall_seconds = stall_seconds
    self.quiet_seconds = quiet_seconds
    self.max_retries = max_retries
    self.started = now  # F9를 누른 시각 (단조 시계)
    self.since = now  # 콜백 끊김을 재는 기준 (F9 또는 마지막 재연결 시각)
    self.last_audio = None  # 기준 시각 이후 마지막 콜백 시각
    self.blocks = 0  # F9 이후 받은 블록 수 (사전 녹음 제외)
    self.samples = 0
    self.peak = 0.0  # F9 이후 최대 음량 (사전 녹음 제외)
    self.recent_peak = 0.0  # 마지막 재연결 이후 최대 음량 ('다시 들림' 판단용)
    self.retries = 0
    self.noticed = False  # 무음 안내나 재연결 안내를 띄웠는지 (소리가 들어오면 원래 안내로 돌림)
    self.gave_up = False

  @property
  def heard(self):
    return self.peak >= self.threshold

  def on_audio(self, now, chunk):
    """오디오 콜백에서 F9 이후 블록마다 호출."""
    self.last_audio = now
    self.blocks += 1
    self.samples += len(chunk)
    if len(chunk):
      level = float(np.max(np.abs(chunk)))
      self.peak = max(self.peak, level)
      self.recent_peak = max(self.recent_peak, level)

  def opened(self, now):
    """스트림을 (다시) 연 직후 호출: 콜백 끊김을 이 시각부터 다시 잰다."""
    self.since = now
    self.last_audio = None

  def reconnected(self, now):
    self.retries += 1
    self.noticed = True
    self.recent_peak = 0.0
    self.opened(now)

  def check(self, now, stream_ok):
    """(행동, 이유) 반환. 행동: ok / reconnect / give_up / quiet / heard."""
    if self.gave_up:
      return OK, None
    problem = None
    if not stream_ok:
      problem = "장치 비활성"
    else:
      ref = self.last_audio if self.last_audio is not None else self.since
      if now - ref >= self.stall_seconds:
        problem = "콜백 끊김"
    if problem:
      if self.retries >= self.max_retries:
        self.gave_up = True
        return GIVE_UP, problem
      return RECONNECT, problem
    if self.recent_peak >= self.threshold:
      if self.noticed:
        self.noticed = False
        return HEARD, None
      return OK, None
    # 콜백은 오는데 소리가 작음: 재연결하지 않고 한 번만 안내
    if not self.noticed and not self.heard and self.blocks and now - self.started >= self.quiet_seconds:
      self.noticed = True
      return QUIET, None
    return OK, None
