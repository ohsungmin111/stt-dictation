"""
전역 음성 입력(STT) 상주 프로그램.

단축키를 누르고 말하면 faster-whisper로 인식한 텍스트를
현재 포커스된 창(텔레그램, 카톡, 메모장, 브라우저 등)의 커서 위치에 입력한다.

구조
- 키보드 훅 콜백: 이벤트를 큐에 넣고 즉시 반환 (Windows 훅 타임아웃 방지)
- 제어 스레드: 녹음 시작/종료를 순차 처리 (스트림 열기/닫기 경합 제거)
- 인식 스레드: 받아쓰기 후 녹음 시작 시점의 창에 입력
"""
import ctypes
import json
import logging
import os
import queue
import sys
import threading
import time
from collections import deque
from ctypes import wintypes
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
LOG_PATH = BASE_DIR / "stt.log"
REVIEW_PATH = BASE_DIR / "review.jsonl"  # 문장부호 점검용 기록 (이 PC에만 저장)

logging.basicConfig(
  level=logging.INFO,
  format="%(asctime)s [%(levelname)s] %(message)s",
  handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8")]
  + ([logging.StreamHandler(sys.stdout)] if sys.stdout else []),
)
NOISY_LOGGERS = ("httpx", "httpcore", "huggingface_hub", "faster_whisper")
for noisy in NOISY_LOGGERS:
  logging.getLogger(noisy).setLevel(logging.WARNING)


class _QuietFilter(logging.Filter):
  """외부 라이브러리의 INFO 통신 로그는 레벨 설정이 덮여도 걸러냄."""

  def filter(self, record):
    return record.levelno >= logging.WARNING or not record.name.startswith(NOISY_LOGGERS)


for _h in logging.getLogger().handlers:
  _h.addFilter(_QuietFilter())
log = logging.getLogger("stt")


def _log_thread_exception(args):
  """pythonw로 실행하면 스레드 예외가 아무 데도 안 보이므로 로그에 남긴다."""
  log.error("스레드 %s 예외로 종료", args.thread.name if args.thread else "?",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback))


threading.excepthook = _log_thread_exception

if len(str(BASE_DIR)) > 150:
  log.warning("설치 경로가 너무 깁니다(%d자). PortAudio DLL 로딩이 실패할 수 있으니 짧은 경로로 옮기세요.", len(str(BASE_DIR)))


def register_cuda_dlls():
  """pip로 설치한 nvidia-cublas/cudnn DLL을 ctranslate2가 찾을 수 있도록 경로 등록."""
  if os.name != "nt":
    return
  try:
    import nvidia
  except ImportError:
    return
  for root in getattr(nvidia, "__path__", []):
    for sub in ("cublas", "cudnn", "cuda_nvrtc"):
      bin_dir = Path(root) / sub / "bin"
      if not bin_dir.is_dir():
        continue
      try:
        os.add_dll_directory(str(bin_dir))
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
      except OSError as e:
        log.warning("DLL 경로 등록 실패 (%s): %s", bin_dir, e)


register_cuda_dlls()

import numpy as np  # noqa: E402
import sounddevice as sd  # noqa: E402
import keyboard  # noqa: E402
import pyperclip  # noqa: E402
import pystray  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from cleanup import clean_segments, clean_text  # noqa: E402
from overlay import Overlay  # noqa: E402
from vocab import Vocabulary  # noqa: E402
from learn import extract_pairs  # noqa: E402

DICT_PATH = BASE_DIR / "dictionary.json"

SAMPLE_RATE = 16000
BLOCK = 1600  # 0.1초 단위로 오디오를 받음
PREROLL_BLOCKS = 3  # 누르기 직전 0.3초를 녹음 앞에 붙임

# 무음/잡음에서 Whisper가 만들어내는 대표적인 환각 문구 (일상 표현은 넣지 않는다)
HALLUCINATIONS = {
  "시청해주셔서 감사합니다.",
  "시청해 주셔서 감사합니다.",
  "구독과 좋아요 부탁드립니다.",
  "MBC 뉴스 이덕영입니다.",
  "Thanks for watching!",
}

DEFAULT_CONFIG = {
  "hotkey": "f9",
  "mode": "hold",  # hold: 누르고 있는 동안 녹음 / toggle: 한 번 눌러 시작, 다시 눌러 종료
  "language": "ko",
  "model": "large-v3-turbo",
  "device": "auto",
  "compute_type": "auto",
  "output": "paste",  # paste: 클립보드 붙여넣기 / type: 유니코드 직접 입력
  "restore_clipboard": True,
  "restore_delay": 0.5,
  "trailing_space": True,
  "beep": True,
  "min_seconds": 0.3,
  "max_seconds": 120,
  "initial_prompt": "",
  "input_device": None,
  "log_text": False,  # True면 인식 원문을 로그에 남김 (진단용)
  "learn_hotkey": "f8",  # 입력창에서 고친 뒤 누르면 바뀐 단어를 단어장에 학습 ("" = 끔)
  "keep_mic_open": True,  # 마이크를 계속 열어 둠 (무선 헤드셋이 미사용으로 절전하는 것 방지)
  "silence_peak": 0.001,  # 녹음 최대 음량이 이보다 작으면 '마이크 입력 없음'으로 판단
  "live_preview": True,  # 말하는 동안 화면 하단에 실시간 받아쓰기 표시
  "live_interval": 0.8,  # 실시간 갱신 간격(초)
  "cleanup": True,  # 군말 제거·문장부호 정리
  "end_punctuation": True,  # 문장 끝 마침표/물음표 보정
  "comma_mode": "reduce",  # reduce: 말 멈춤마다 붙는 쉼표 줄이기 / keep: Whisper 쉼표 그대로
  "review_log": True,  # 원문·정돈 결과·F8 교정을 review.jsonl에 기록 (문장부호 점검용)
}

# ---------- Win32 헬퍼 ----------
user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetClipboardSequenceNumber.restype = wintypes.DWORD
user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
CF_BITMAP, CF_DIB, CF_HDROP, CF_DIBV5 = 2, 8, 15, 17


def foreground_window():
  return user32.GetForegroundWindow()


def clipboard_has_non_text():
  """이미지·파일 등 텍스트가 아닌 내용이 클립보드에 있는지."""
  return any(user32.IsClipboardFormatAvailable(f) for f in (CF_BITMAP, CF_DIB, CF_DIBV5, CF_HDROP))


def clipboard_seq():
  return user32.GetClipboardSequenceNumber()


def load_config():
  cfg = dict(DEFAULT_CONFIG)
  if CONFIG_PATH.exists():
    try:
      cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    except Exception as e:
      log.error("config.json 읽기 실패, 기본값 사용: %s", e)
  return cfg


def beep(kind):
  """알림음 (메인 흐름을 막지 않도록 별도 스레드)."""
  try:
    import winsound
  except ImportError:
    return
  tones = {
    "start": [(880, 70)],
    "stop": [(660, 70)],
    "error": [(300, 200)],
    "moved": [(500, 80), (500, 80)],
  }

  def _play():
    for freq, dur in tones.get(kind, []):
      winsound.Beep(freq, dur)

  threading.Thread(target=_play, daemon=True).start()


def make_icon(color):
  img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
  d = ImageDraw.Draw(img)
  d.ellipse((6, 6, 58, 58), fill=color)
  # 마이크 모양
  d.rounded_rectangle((25, 14, 39, 38), radius=7, fill="white")
  d.arc((19, 24, 45, 46), start=0, end=180, fill="white", width=3)
  d.line((32, 46, 32, 52), fill="white", width=3)
  return img


ICONS = {
  "loading": make_icon((128, 128, 128, 255)),
  "idle": make_icon((40, 120, 220, 255)),
  "recording": make_icon((220, 40, 40, 255)),
  "transcribing": make_icon((230, 160, 20, 255)),
  "error": make_icon((90, 0, 0, 255)),
}


class HotkeyBinding:
  """단축키 하나("f9", "ctrl+shift+space")의 눌림 상태 추적. 훅 스레드에서만 호출."""

  def __init__(self, name, spec):
    parts = [p.strip() for p in spec.lower().split("+") if p.strip()]
    if not parts:
      raise ValueError(f"{name} 단축키가 비어 있습니다")
    self.name = name
    self.trigger = set(keyboard.key_to_scan_codes(parts[-1]))
    self.modifiers = [set(keyboard.key_to_scan_codes(p)) for p in parts[:-1]]
    self.codes = set(self.trigger).union(*self.modifiers) if self.modifiers else set(self.trigger)
    self.trigger_down = False
    self.active = False

  def handle(self, code, is_down, pressed):
    """(통과 여부, 이벤트 'down'/'up'/None) 반환."""
    if code in self.trigger:
      if is_down:
        if self.trigger_down:
          return False, None  # 자동 반복 입력은 무시하고 억제
        if not all(pressed & g for g in self.modifiers):
          return True, None  # 단축키 조합이 아니면 원래 키로 통과
        self.trigger_down = True
        self.active = True
        return False, "down"
      if self.trigger_down:
        self.trigger_down = False
        if self.active:
          self.active = False
          return False, "up"
        return False, None
      return True, None
    # 수정키 해제: 조합 중 어느 키든 먼저 떼면 종료
    if not is_down and self.active:
      self.active = False
      return True, "up"
    return True, None


class Dictation:
  def __init__(self, cfg):
    self.cfg = cfg
    self.model = None
    self.icon = None
    self.error = ""
    self.device_label = ""
    self.overlay = Overlay(cfg["live_preview"])
    # 힌트 문구가 결과에 그대로 새어 나온 경우 걸러내기 위한 문장 목록
    prompt = cfg["initial_prompt"] or ""
    self.prompt_sentences = {
      s.strip() for s in prompt.replace("?", ".").split(".") if len(s.strip()) >= 6
    }
    self.vocab = Vocabulary(DICT_PATH)

    # 제어 스레드 전용 상태
    self.events = queue.Queue()
    self.stream = None
    self.stream_lock = threading.Lock()
    self.preroll = deque(maxlen=PREROLL_BLOCKS)
    self.session = 0
    self.target_hwnd = None

    # 오디오 콜백과 공유하는 상태 (session 번호로 녹음 구분)
    self.recording = False
    self.buffer = []
    self.samples = 0
    self.auto_stop_sent = False
    self.max_samples = int(cfg["max_seconds"] * SAMPLE_RATE)

    # 인식 작업
    self.jobs = queue.Queue()
    self.pending = 0
    self.pending_lock = threading.Lock()

    # 단축키
    self.bindings = []  # [HotkeyBinding]
    self.all_codes = set()
    self.pressed = set()

    # 교정 학습용: 마지막으로 입력한 문장과 대상 창
    self.last_output = None  # (text, hwnd, time)
    self.learning = False
    self.last_raw = ""
    self.review_id = None
    self.review_lock = threading.Lock()

  # ---------- 상태 표시 ----------
  def current_state(self):
    if self.error:
      return "error"
    if self.model is None:
      return "loading"
    if self.recording:
      return "recording"
    if self.pending > 0:
      return "transcribing"
    return "idle"

  def refresh_ui(self, note=""):
    if not self.icon:
      return
    state = self.current_state()
    mode_text = "누르고 말하기" if self.cfg["mode"] == "hold" else "눌러서 시작/종료"
    label = {
      "loading": "모델 로딩 중",
      "idle": f"대기 중 [{self.cfg['hotkey']} {mode_text}] {self.device_label}",
      "recording": "녹음 중...",
      "transcribing": "인식 중...",
      "error": f"오류: {self.error}",
    }[state]
    try:
      self.icon.icon = ICONS[state]
      self.icon.title = ("음성 입력 - " + label + (f" / {note}" if note else ""))[:127]
      self.icon.update_menu()
    except Exception as e:
      log.debug("트레이 갱신 실패: %s", e)

  # ---------- 모델 ----------
  def load_model(self):
    try:
      from faster_whisper import WhisperModel
    except Exception as e:
      log.exception("faster_whisper import 실패")
      self.error = f"라이브러리 로딩 실패: {e}"[:80]
      self.refresh_ui()
      return

    device = self.cfg["device"]
    compute = self.cfg["compute_type"]
    candidates = []
    if device in ("auto", "cuda"):
      candidates.append(("cuda", "float16" if compute == "auto" else compute))
    if device in ("auto", "cpu"):
      candidates.append(("cpu", "int8" if compute == "auto" else compute))

    last_err = None
    for dev, ct in candidates:
      try:
        log.info("모델 로딩: %s (%s, %s)", self.cfg["model"], dev, ct)
        model = WhisperModel(self.cfg["model"], device=dev, compute_type=ct)
        # 워밍업: 지연 실행되는 추론과 CUDA DLL 오류를 미리 드러냄
        list(model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language=self.cfg["language"])[0])
        self.model = model
        self.device_label = dev.upper()
        log.info("모델 준비 완료 (%s)", dev)
        self.refresh_ui()
        return
      except Exception as e:
        last_err = e
        log.warning("%s 로딩 실패: %s", dev, e)
    log.error("모델 로딩 최종 실패: %s", last_err)
    self.error = f"모델 로딩 실패: {last_err}"[:80]
    self.refresh_ui()

  # ---------- 단축키 (훅 스레드: 빠르게 반환만) ----------
  def parse_hotkey(self):
    self.bindings = [HotkeyBinding("talk", self.cfg["hotkey"])]
    if self.cfg.get("learn_hotkey"):
      self.bindings.append(HotkeyBinding("learn", self.cfg["learn_hotkey"]))
    self.all_codes = set()
    for b in self.bindings:
      self.all_codes |= b.codes

  def on_key_event(self, e):
    """keyboard 블로킹 훅. True=통과, False=억제. 무거운 작업 금지."""
    code = e.scan_code
    if code not in self.all_codes:
      return True
    is_down = e.event_type == keyboard.KEY_DOWN
    if is_down:
      self.pressed.add(code)
    else:
      self.pressed.discard(code)

    allow = True
    for b in self.bindings:
      if code not in b.codes:
        continue
      result, event = b.handle(code, is_down, self.pressed)
      if event:
        self.events.put((f"{b.name}_{event}", None))
      allow = allow and result
    return allow

  def register_hotkey(self):
    try:
      self.parse_hotkey()
      keyboard.hook(self.on_key_event, suppress=True)
      log.info("단축키 등록: %s (%s 모드), 교정 학습: %s",
               self.cfg["hotkey"], self.cfg["mode"], self.cfg.get("learn_hotkey") or "끔")
    except Exception as e:
      log.exception("단축키 등록 실패")
      self.error = f"단축키 등록 실패: {e}"[:80]
      self.refresh_ui()

  # ---------- 녹음 (제어 스레드) ----------
  # ---------- 마이크 스트림 ----------
  def _open_stream(self):
    """마이크 스트림 열기. 실패하면 장치 목록을 새로 읽고 한 번 더 시도."""
    for attempt in range(2):
      try:
        stream = sd.InputStream(
          samplerate=SAMPLE_RATE,
          channels=1,
          dtype="float32",
          blocksize=BLOCK,
          device=self.cfg["input_device"],
          callback=self._audio_callback,
        )
        stream.start()
        return stream
      except Exception as e:
        log.warning("마이크 열기 실패 (%d회차): %s", attempt + 1, e)
        if attempt == 0:
          # 헤드셋이 다시 연결되면 PortAudio 장치 목록을 새로 읽어야 함
          try:
            sd._terminate()
            sd._initialize()
          except Exception:
            pass
    return None

  def _close_stream(self):
    stream, self.stream = self.stream, None
    try:
      if stream:
        stream.stop()
        stream.close()
    except Exception as e:
      log.warning("스트림 종료 오류: %s", e)

  def ensure_stream(self):
    """마이크가 열려 있고 동작 중인지 확인, 아니면 다시 연다."""
    with self.stream_lock:
      if self.stream is not None and self.stream.active:
        return True
      if self.stream is not None:
        log.warning("마이크 스트림이 멈춰 있어 다시 엽니다 (헤드셋 재연결 등)")
        self._close_stream()
      self.stream = self._open_stream()
      if self.stream:
        log.info("마이크 열림")
      return self.stream is not None

  def mic_watchdog(self):
    """마이크를 계속 열어 두는 모드: 헤드셋이 '미사용'으로 절전하지 않게 하고, 끊기면 다시 연다."""
    while True:
      try:
        if not self.recording:
          self.ensure_stream()
      except Exception:
        log.exception("마이크 감시 오류")
      time.sleep(5)

  def _audio_callback(self, indata, frames, time_info, status):
    chunk = indata[:, 0].copy()
    if not self.recording:
      self.preroll.append(chunk)  # 누르기 직전 소리 (첫 음절 잘림 방지)
      return
    self.buffer.append(chunk)
    self.samples += frames
    if self.samples >= self.max_samples and not self.auto_stop_sent:
      self.auto_stop_sent = True
      self.events.put(("auto_stop", self.session))

  def controller(self):
    while True:
      kind, arg = self.events.get()
      try:
        if kind == "talk_down":
          if self.cfg["mode"] == "toggle" and self.recording:
            self._stop()
          elif not self.recording:
            self._start()
        elif kind == "talk_up":
          if self.cfg["mode"] == "hold" and self.recording:
            self._stop()
        elif kind == "learn_down":
          if not self.recording and not self.learning:
            self.learning = True
            threading.Thread(target=self.learn_from_field, daemon=True).start()
        elif kind == "auto_stop":
          if self.recording and arg == self.session:
            log.info("최대 녹음 시간 도달, 자동 종료")
            self._stop()
      except Exception:
        log.exception("제어 처리 오류")

  def _start(self):
    if self.model is None:
      if self.cfg["beep"]:
        beep("error")
      return
    self.session += 1
    # 버퍼를 먼저 준비한 뒤 recording을 켠다 (콜백이 새 버퍼에만 쓰도록)
    self.buffer = list(self.preroll) if self.cfg["keep_mic_open"] else []
    self.preroll.clear()
    self.samples = sum(len(c) for c in self.buffer)
    self.auto_stop_sent = False
    self.target_hwnd = foreground_window()
    self.recording = True  # 스트림 확인 전에 켜서 첫 블록 누락 방지
    if not self.ensure_stream():
      self.recording = False
      log.error("마이크를 열 수 없습니다")
      if self.cfg["beep"]:
        beep("error")
      self.refresh_ui("마이크 열기 실패")
      self.overlay.show("헤드셋이 연결돼 있는지 확인해 주세요", "⚠ 마이크를 열 수 없어요",
                        self.session, "done", self.target_hwnd)
      self.overlay.hide(self.session, 3000)
      return
    if self.cfg["beep"]:
      beep("start")
    self.refresh_ui()
    if self.cfg["live_preview"]:
      self.overlay.show("", "● 듣는 중", self.session, "listen", self.target_hwnd)
      threading.Thread(target=self.live_loop, args=(self.session, self.buffer), daemon=True).start()

  def live_loop(self, session, buffer):
    """녹음 중 주기적으로 최근 오디오를 빠르게 인식해 미리보기 창에 표시.

    buffer는 이 녹음 전용 리스트 참조라 다음 녹음과 섞이지 않는다.
    """
    interval = self.cfg["live_interval"]
    tail_samples = 30 * SAMPLE_RATE
    stats = {"갱신": 0, "양보": 0, "오류": 0}
    yield_since = None
    started = time.time()
    while self.recording and self.session == session:
      time.sleep(interval)
      if not (self.recording and self.session == session):
        break
      # 이전 발화의 최종 인식이 GPU를 쓰는 중이면 양보. 단 3초 넘게는 쉬지 않음 (카운터가 꼬여도 멈추지 않도록)
      if self.pending > 0:
        yield_since = yield_since or time.time()
        if time.time() - yield_since < 3:
          stats["양보"] += 1
          continue
      else:
        yield_since = None
      try:
        # 끝에서부터 30초 분량의 블록만 골라 연결
        picked, total = [], 0
        for chunk in reversed(list(buffer)):
          picked.append(chunk)
          total += len(chunk)
          if total >= tail_samples:
            break
        if total < SAMPLE_RATE // 2:
          continue
        audio = np.concatenate(picked[::-1])[-tail_samples:]
        texts = self._run_model(audio, fast=True)
        preview = self._postprocess(texts, final=False)
        if self.recording and self.session == session:
          self.overlay.show(preview, "● 듣는 중", session, "listen")
          stats["갱신"] += 1
      except Exception:
        # 예외로 이 스레드가 죽으면 그 녹음 동안 미리보기가 멈추므로 기록만 하고 계속
        stats["오류"] += 1
        if stats["오류"] <= 2:
          log.exception("실시간 미리보기 오류")
    log.info("미리보기 %.1fs: 갱신 %d회, 양보 %d회, 오류 %d회 (대기 작업 %d)",
             time.time() - started, stats["갱신"], stats["양보"], stats["오류"], self.pending)

  def _stop(self):
    self.recording = False
    if not self.cfg["keep_mic_open"]:
      with self.stream_lock:
        self._close_stream()  # 다음 녹음 전에 완전히 닫음
    frames, self.buffer = self.buffer, []
    if self.cfg["beep"]:
      beep("stop")

    duration = sum(len(f) for f in frames) / SAMPLE_RATE
    if duration < self.cfg["min_seconds"]:
      log.info("녹음이 너무 짧아 무시 (%.2fs)", duration)
      self.overlay.hide(self.session)
      self.refresh_ui()
      return
    audio = np.concatenate(frames)
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio ** 2)))
    log.info("입력 레벨: 최대 %.4f, 평균 %.5f (%.1fs)", peak, rms, duration)
    if peak < self.cfg["silence_peak"]:
      # 소리가 전혀 안 들어옴: 헤드셋 절전·음소거·연결 끊김
      log.warning("마이크 입력 없음 — 헤드셋 절전/음소거/연결 상태 확인 필요")
      self.overlay.show("헤드셋 음소거나 절전 상태를 확인해 주세요", "⚠ 마이크 입력이 없어요",
                        self.session, "done")
      self.overlay.hide(self.session, 3500)
      with self.stream_lock:
        self._close_stream()  # 다음 녹음 때 새로 열어 장치를 다시 잡음
      self.refresh_ui("마이크 입력 없음")
      return
    self.overlay.show(None, "◌ 정리 중", self.session, "process")
    with self.pending_lock:
      self.pending += 1
    self.jobs.put((audio, self.target_hwnd, self.session))
    self.refresh_ui()

  # ---------- 인식 & 입력 (인식 스레드) ----------
  def worker(self):
    while True:
      audio, hwnd, session = self.jobs.get()
      try:
        text = self.transcribe(audio)
        # 오버레이는 세션 번호로 지난 녹음의 명령을 버리므로 새 녹음 중에도 안전
        if text:
          self.deliver(text, hwnd)
          self.review_id = self.write_review(
            "dictation", raw=self.last_raw, final=text, seconds=round(len(audio) / SAMPLE_RATE, 2))
          self.overlay.show(text, "✓ 입력됨", session, "done")
          self.overlay.hide(session, 1500)
        else:
          self.overlay.hide(session)
      except Exception:
        log.exception("인식 처리 오류")
        self.overlay.hide(session)
        if self.cfg["beep"]:
          beep("error")
      finally:
        with self.pending_lock:
          self.pending -= 1
        self.refresh_ui()

  def _run_model(self, audio, fast=False):
    """Whisper 실행 후 환각·저신뢰 구간을 걸러낸 세그먼트 텍스트 목록 반환."""
    segments, _info = self.model.transcribe(
      audio,
      language=self.cfg["language"],
      beam_size=1 if fast else 5,
      vad_filter=True,
      vad_parameters={"min_silence_duration_ms": 500},
      condition_on_previous_text=False,
      without_timestamps=fast,
      # 짧은 중간 오디오에서는 힌트 문구가 결과로 새어 나오므로 미리보기엔 쓰지 않음
      initial_prompt=None if fast else self._final_prompt(),
    )
    parts = []
    for s in segments:
      t = s.text.strip()
      if not t or t in HALLUCINATIONS:
        continue
      # 힌트 문장이 세그먼트 전체로 그대로 나오고 신뢰도도 낮을 때만 누출로 보고 버림
      # (실제로 같은 말을 했을 수 있으므로 부분 삭제는 하지 않음)
      if (not fast and t.rstrip(".?!") in self.prompt_sentences
          and (s.no_speech_prob > 0.3 or s.avg_logprob < -0.8)):
        log.info("힌트 문구 누출로 보이는 구간 제거")
        continue
      # 말소리가 없다고 판단되고 신뢰도도 낮은 구간은 환각으로 보고 버림
      if s.no_speech_prob > 0.6 and s.avg_logprob < -1.0:
        if not fast:
          log.info("저신뢰 구간 제거 (no_speech=%.2f, logprob=%.2f)", s.no_speech_prob, s.avg_logprob)
        continue
      parts.append(t)
    return parts

  def _final_prompt(self):
    """설정의 힌트 문장 + 단어장 단어 목록."""
    hint = self.vocab.prompt_hint()
    if hint:
      self.prompt_sentences.add(hint)  # 단어 목록이 그대로 새어 나오면 누출 필터가 잡도록
    prompt = " ".join(p for p in (self.cfg["initial_prompt"], hint) if p)
    return prompt or None

  def _postprocess(self, parts, final=True):
    # 단어장 치환은 정돈보다 먼저 (치환된 단어도 띄어쓰기·부호 정리를 받도록)
    parts = [self.vocab.apply(p) for p in parts]
    if not self.cfg["cleanup"]:
      return " ".join(parts).strip()
    if final:
      return clean_segments(parts, self.cfg["end_punctuation"], self.cfg["comma_mode"])
    # 미리보기는 아직 말하는 중이라 문장 끝 보정 없이 군말만 정리
    return clean_text(" ".join(parts), end_punctuation=False, comma_mode=self.cfg["comma_mode"])

  def transcribe(self, audio):
    t0 = time.time()
    self.vocab.reload_if_changed()  # 단어장을 저장했으면 재시작 없이 반영
    parts = self._run_model(audio)
    self.last_raw = " ".join(parts)  # 점검 기록용 Whisper 원문
    text = self._postprocess(parts)
    log.info(
      "인식 완료: 오디오 %.2fs → 처리 %.2fs, %d자%s",
      len(audio) / SAMPLE_RATE, time.time() - t0, len(text),
      f" | {text}" if self.cfg["log_text"] else "",
    )
    return text

  def wait_keys_released(self, timeout=2.0):
    """수정키·단축키가 물리적으로 풀릴 때까지 대기 (Ctrl+V가 Ctrl+Shift+V로 바뀌는 것 방지)."""
    modifiers = ("ctrl", "shift", "alt", "left windows", "right windows")
    end = time.time() + timeout
    while time.time() < end:
      if not any(keyboard.is_pressed(m) for m in modifiers):
        return
      time.sleep(0.02)
    log.warning("키가 계속 눌려 있어 그대로 입력합니다")

  def deliver(self, text, hwnd):
    if self.cfg["trailing_space"]:
      text += " "
    self.wait_keys_released()

    # 녹음 시작 때와 다른 창이면 엉뚱한 곳에 입력하지 않고 클립보드에만 둠
    if hwnd and foreground_window() != hwnd:
      pyperclip.copy(text)
      log.info("창이 바뀌어 자동 입력 대신 클립보드에 복사")
      if self.cfg["beep"]:
        beep("moved")
      self.refresh_ui("창이 바뀌어 클립보드에 복사함 (Ctrl+V)")
      return

    if self.cfg["output"] == "type" or clipboard_has_non_text():
      # 이미지·파일이 복사돼 있으면 클립보드를 건드리지 않고 직접 입력
      keyboard.write(text, delay=0.003)
    else:
      self.paste(text)
    self.last_output = (text.strip(), hwnd, time.time())

  # ---------- 점검 기록 ----------
  def write_review(self, kind, **fields):
    """문장부호 점검용 기록을 한 줄(JSON)씩 추가. 이 PC 밖으로 보내지 않는다."""
    if not self.cfg["review_log"]:
      return None
    rid = f"{int(time.time() * 1000)}"
    record = {"id": rid, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, **fields}
    try:
      with self.review_lock, open(REVIEW_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
      log.warning("점검 기록 저장 실패: %s", e)
    return rid

  # ---------- 교정 학습 (F8) ----------
  def _notify(self, message, status="📚 교정 학습", ms=2500):
    self.overlay.show(message, status, self.session, "done")
    self.overlay.hide(self.session, ms)

  def read_focused_field(self):
    """현재 입력창 내용을 Ctrl+A, Ctrl+C로 읽고 클립보드·커서를 원래대로 돌려놓는다."""
    if clipboard_has_non_text():
      return None, "클립보드에 이미지/파일이 있어 읽지 않았어요"
    try:
      previous = pyperclip.paste()
    except Exception:
      previous = None
    pyperclip.copy("")
    seq = clipboard_seq()
    keyboard.send("ctrl+a")
    time.sleep(0.05)
    keyboard.send("ctrl+c")
    # 복사가 반영될 때까지 잠깐 대기
    end = time.time() + 0.6
    while time.time() < end and clipboard_seq() == seq:
      time.sleep(0.02)
    field = pyperclip.paste() if clipboard_seq() != seq else ""
    keyboard.send("ctrl+end")  # 전체 선택 해제, 커서를 끝으로
    if previous is not None:
      try:
        pyperclip.copy(previous)
      except Exception:
        pass
    return field, None

  def learn_from_field(self):
    try:
      if not self.last_output or time.time() - self.last_output[2] > 600:
        self._notify("학습할 최근 받아쓰기가 없어요 (10분 이내)")
        return
      original, hwnd, _ = self.last_output
      self.wait_keys_released()
      if hwnd and foreground_window() != hwnd:
        self._notify("받아쓴 창에서 F8을 눌러 주세요")
        return
      field, err = self.read_focused_field()
      if err:
        self._notify(err)
        return
      if not field.strip():
        self._notify("입력창이 비어 있어요. 전송하기 전에 F8을 눌러 주세요")
        return
      pairs = extract_pairs(original, field)
      added = [(w, r) for w, r in pairs if self.vocab.add(w, r)]
      # 사용자가 고친 문장은 문장부호 점검의 정답 데이터
      self.write_review("correction", ref=self.review_id, before=original, corrected=field.strip(),
                        learned=[list(p) for p in pairs])
      # 같은 내용을 다시 F8 해도 중복 학습하지 않도록 기준 문장 갱신
      self.last_output = (field.strip(), hwnd, time.time())
      if added:
        msg = ", ".join(f"{w} → {r}" for w, r in added)
        log.info("교정 학습 %d건 추가", len(added))
        if self.cfg["log_text"]:
          log.info("교정 학습 내용: %s", msg)
        self._notify(msg, "📚 단어장에 추가됨", 3500)
      elif pairs:
        self._notify("이미 단어장에 있는 교정이에요")
      else:
        self._notify("바뀐 단어를 찾지 못했어요")
    except Exception:
      log.exception("교정 학습 오류")
      self._notify("교정 학습 중 오류가 났어요 (로그 확인)")
    finally:
      self.learning = False

  def paste(self, text):
    try:
      previous = pyperclip.paste()
    except Exception:
      previous = None
    pyperclip.copy(text)
    my_seq = clipboard_seq()
    time.sleep(0.03)
    keyboard.send("ctrl+v")
    if not self.cfg["restore_clipboard"] or previous is None:
      return
    time.sleep(self.cfg["restore_delay"])
    # 그 사이 사용자가 새로 복사했다면 복원하지 않음
    if clipboard_seq() == my_seq:
      try:
        pyperclip.copy(previous)
      except Exception:
        pass

  # ---------- 트레이 ----------
  def run(self):
    def status_text(item):
      return {
        "loading": "상태: 모델 로딩 중",
        "idle": f"상태: 대기 중 ({self.device_label})",
        "recording": "상태: 녹음 중",
        "transcribing": "상태: 인식 중",
        "error": f"상태: 오류 - {self.error}",
      }[self.current_state()]

    def on_open_config(icon, item):
      os.startfile(CONFIG_PATH)

    def on_open_log(icon, item):
      os.startfile(LOG_PATH)

    def on_open_dict(icon, item):
      os.startfile(DICT_PATH)

    def on_quit(icon, item):
      keyboard.unhook_all()
      icon.stop()

    menu = pystray.Menu(
      pystray.MenuItem(status_text, None, enabled=False),
      pystray.MenuItem("설정 열기 (저장 후 재시작)", on_open_config),
      pystray.MenuItem("단어장 열기 (저장하면 바로 반영)", on_open_dict),
      pystray.MenuItem("로그 열기", on_open_log),
      pystray.MenuItem("종료", on_quit),
    )
    self.icon = pystray.Icon("stt-dictation", ICONS["loading"], "음성 입력 - 모델 로딩 중", menu)

    def setup(icon):
      icon.visible = True
      threading.Thread(target=self.load_model, daemon=True).start()
      threading.Thread(target=self.controller, daemon=True).start()
      threading.Thread(target=self.worker, daemon=True).start()
      if self.cfg["keep_mic_open"]:
        threading.Thread(target=self.mic_watchdog, daemon=True).start()
      self.register_hotkey()

    self.icon.run(setup=setup)


def main():
  cfg = load_config()
  log.info("시작 - 설정: %s", {k: v for k, v in cfg.items() if k != "initial_prompt"})
  Dictation(cfg).run()


if __name__ == "__main__":
  main()
