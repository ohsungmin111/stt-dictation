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
from vocab import Vocabulary, build_prompt  # noqa: E402
from learn import extract_candidates  # noqa: E402
from micwatch import GIVE_UP, HEARD, QUIET, RECONNECT, MicWatch  # noqa: E402

DICT_PATH = BASE_DIR / "dictionary.json"

SAMPLE_RATE = 16000
BLOCK = 1600  # 0.1초 단위로 오디오를 받음
PREROLL_BLOCKS = 3  # 누르기 직전 0.3초를 녹음 앞에 붙임
PROMPT_BUDGET = 200  # Whisper 힌트 토큰 상한 (223을 넘으면 faster-whisper가 앞부분을 잘라 버림)
LISTEN_STATUS = "● 듣는 중"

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
  "mic_stall_seconds": 1.0,  # 녹음 중 오디오 콜백이 이만큼 안 오면(장치 멈춤) 녹음 중에 마이크를 다시 연다
  "quiet_notice_seconds": 2.0,  # 콜백은 오는데 이만큼 소리가 없으면 안내만 한다 (재연결 안 함)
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


class GUITHREADINFO(ctypes.Structure):
  _fields_ = [("cbSize", wintypes.DWORD), ("flags", wintypes.DWORD), ("hwndActive", wintypes.HWND),
              ("hwndFocus", wintypes.HWND), ("hwndCapture", wintypes.HWND), ("hwndMenuOwner", wintypes.HWND),
              ("hwndMoveSize", wintypes.HWND), ("hwndCaret", wintypes.HWND), ("rcCaret", wintypes.RECT)]


user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.c_void_p]
user32.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ctypes.POINTER(GUITHREADINFO)]


def focused_control(hwnd):
  """창 안에서 키보드 포커스를 가진 컨트롤(입력란) 핸들. 알 수 없으면 None.
  (브라우저·일렉트론 앱은 입력란이 달라도 같은 값일 수 있어 내용 비교로 한 번 더 거른다)"""
  if not hwnd:
    return None
  try:
    info = GUITHREADINFO(cbSize=ctypes.sizeof(GUITHREADINFO))
    tid = user32.GetWindowThreadProcessId(hwnd, None)
    if tid and user32.GetGUIThreadInfo(tid, ctypes.byref(info)):
      return info.hwndFocus or None
  except Exception:
    pass
  return None


def utf8_token_bound(text):
  """Whisper 토크나이저(바이트 단위 BPE)는 토큰마다 최소 1바이트이므로 UTF-8 바이트 수가 토큰 수의 상한."""
  return len((" " + text).encode("utf-8"))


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
    self.live_status = LISTEN_STATUS  # 미리보기 상태 문구 (마이크 재연결 안내로 바뀔 수 있음)
    self.buffer = []
    self.samples = 0
    self.watch = None  # 이 녹음의 마이크 감시 상태 (MicWatch)
    self.preroll_count = 0  # buffer 앞쪽의 사전 녹음 블록 수 (무음 판단에서 뺌)
    self.rec_started = 0.0  # F9를 누른 시각 (단조 시계)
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
    self.last_output = None  # (text, hwnd, time, 입력란 핸들)
    self.learning = False
    self.pending_confirm = None  # 확인 기다리는 학습 후보 ([(wrong, right)], 만료 시각)
    self.token_counter = None  # 시작 때 검증한 토크나이저 (없으면 UTF-8 바이트 수 상한)
    self.token_error_logged = False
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
        self.token_counter = self._make_token_counter(model)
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
    watch = self.watch
    if watch is not None:
      watch.on_audio(time.monotonic(), chunk)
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
    self.preroll_count = len(self.buffer)  # 사전 녹음은 인식에는 쓰지만 마이크 감시·무음 판단에서는 뺀다
    self.samples = sum(len(c) for c in self.buffer)
    self.auto_stop_sent = False
    self.target_hwnd = foreground_window()
    self.rec_started = time.monotonic()
    self.watch = MicWatch(self.rec_started, self.cfg["silence_peak"], self.cfg["mic_stall_seconds"],
                          self.cfg["quiet_notice_seconds"])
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
    if self.watch.last_audio is None:
      self.watch.opened(time.monotonic())  # 스트림을 여는 데 걸린 시간은 콜백 끊김으로 세지 않음
    if self.cfg["beep"]:
      beep("start")
    self.refresh_ui()
    self.live_status = LISTEN_STATUS
    if self.cfg["live_preview"]:
      self.overlay.show("", LISTEN_STATUS, self.session, "listen", self.target_hwnd)
      threading.Thread(target=self.live_loop, args=(self.session, self.buffer), daemon=True).start()
    threading.Thread(target=self.mic_monitor, args=(self.session, self.watch), daemon=True).start()

  def _stream_ok(self):
    stream = self.stream
    try:
      return stream is not None and bool(stream.active)
    except Exception:
      return False

  def mic_monitor(self, session, watch):
    """녹음이 끝날 때까지 마이크 상태를 본다 (원칙은 micwatch.py 참고).

    - 콜백이 안 옴·스트림 비활성·장치 오류 → 녹음은 끊지 않고 마이크를 다시 연다 (최대 2회, 이후 장치 오류 표시)
    - 콜백은 오는데 소리만 작음 → 다시 열지 않고 안내만 (생각하다 말하는 경우 첫 음절을 놓치지 않게)
    """
    def alive():
      return self.recording and self.session == session

    while alive():
      time.sleep(0.1)
      if not alive():
        return
      action, reason = watch.check(time.monotonic(), self._stream_ok())
      if action == HEARD:
        self.live_status = LISTEN_STATUS
        self.overlay.show(None, "● 들려요 — 계속 말씀하세요", session, "listen")
      elif action == QUIET:
        log.info("녹음 중 소리 없음 (콜백 정상) — 재연결하지 않고 안내만")
        self.live_status = "● 듣는 중 · 아직 소리가 안 들려요"
        self.overlay.show("계속 안 들리면 F9를 뗐다가 다시 눌러 주세요 (마이크를 다시 연결해요)",
                          self.live_status, session, "listen")
      elif action == GIVE_UP:
        log.error("녹음 중 마이크 복구 실패 (%s, %d회 재연결 후)", reason, watch.retries)
        self.live_status = "⚠ 마이크 장치 오류"
        self.overlay.show("헤드셋 연결·전원을 확인해 주세요", self.live_status, session, "listen")
        self.refresh_ui("마이크 장치 오류")
        return
      elif action == RECONNECT:
        log.warning("녹음 중 마이크 이상 (%s, %.1fs 경과) — 마이크 다시 연결 (%d회차)",
                    reason, time.monotonic() - watch.started, watch.retries + 1)
        self.live_status = "⚠ 마이크 다시 연결 중 — 잠깐만요"
        self.overlay.show("마이크 신호가 끊겨 다시 연결하고 있어요", self.live_status, session, "listen")
        with self.stream_lock:
          if not alive():
            return
          self._close_stream()
          self.stream = self._open_stream()
        watch.reconnected(time.monotonic())
        if not alive():
          return
        if self.stream is None:
          log.error("녹음 중 마이크 재연결 실패")
          self.live_status = "⚠ 마이크를 열 수 없어요"
          self.overlay.show("헤드셋이 연결돼 있는지 확인해 주세요", self.live_status, session, "listen")
          continue  # 다음 확인에서 다시 시도하고, 횟수를 넘기면 장치 오류로 끝냄
        log.info("마이크 열림 (녹음 중 재연결)")
        self.live_status = "● 다시 연결됨 — 지금 다시 말해 주세요"
        self.overlay.show("", self.live_status, session, "listen")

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
          self.overlay.show(preview, self.live_status, session, "listen")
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
    post = frames[self.preroll_count:]  # F9 이후 블록 (사전 녹음 제외)
    held = time.monotonic() - self.rec_started
    if self.cfg["beep"]:
      beep("stop")

    duration = sum(len(f) for f in frames) / SAMPLE_RATE
    post_seconds = sum(len(f) for f in post) / SAMPLE_RATE
    # 누르고 있던 시간에 비해 오디오가 거의 안 옴 → 짧은 녹음이 아니라 장치(콜백) 문제
    if held >= self.cfg["mic_stall_seconds"] and post_seconds < held * 0.25:
      log.warning("마이크 콜백 없음 — %.1fs 누르는 동안 오디오 %.2fs만 들어옴", held, post_seconds)
      self._report_no_input("⚠ 마이크 신호가 오지 않았어요")
      return
    if duration < self.cfg["min_seconds"]:
      log.info("녹음이 너무 짧아 무시 (%.2fs)", duration)
      self.overlay.hide(self.session)
      self.refresh_ui()
      return
    audio = np.concatenate(frames)
    post_peak = max((float(np.max(np.abs(f))) for f in post if len(f)), default=0.0)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    log.info("입력 레벨: 최대 %.4f (누른 뒤 %.4f), 평균 %.5f (%.1fs)",
             float(np.max(np.abs(audio))), post_peak, rms, duration)
    if post_peak < self.cfg["silence_peak"]:
      # 누른 뒤로 소리가 전혀 안 들어옴: 헤드셋 절전·음소거·연결 끊김 (누르기 직전 클릭음은 따지지 않음)
      log.warning("마이크 입력 없음 — 헤드셋 절전/음소거/연결 상태 확인 필요")
      self._report_no_input("⚠ 말이 녹음되지 않았어요")
      return
    self.overlay.show(None, "◌ 정리 중", self.session, "process")
    with self.pending_lock:
      self.pending += 1
    self.jobs.put((audio, self.target_hwnd, self.session))
    self.refresh_ui()

  def _report_no_input(self, status):
    """녹음에 말이 안 들어왔을 때 안내. 상시 마이크 모드에서만 바로 다시 연다 (F9를 뗀 뒤라 말을 놓치지 않음)."""
    if self.cfg["keep_mic_open"]:
      # 감시 스레드가 5초 뒤에 열 때까지 기다리지 않고 바로 다시 열어, 다음 누름은 바로 들리게 함
      with self.stream_lock:
        self._close_stream()
        self.stream = self._open_stream()
      if self.stream is not None:
        log.info("마이크 열림 (무음 후 바로 재연결)")
        body = "마이크를 다시 연결했어요. F9를 누르고 한 번 더 말해 주세요"
      else:
        body = "헤드셋 전원·음소거·연결 상태를 확인해 주세요"
    else:
      # 상시 마이크를 끈 모드: 닫은 채 두고 다음 F9에서 새로 연다
      body = "다음에 F9를 누르면 마이크를 새로 열어요. 헤드셋 전원·음소거도 확인해 주세요"
    self.overlay.show(body, status, self.session, "done")
    self.overlay.hide(self.session, 4500)
    if self.cfg["beep"]:
      beep("error")
    self.refresh_ui("마이크 입력 없음")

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

  def _make_token_counter(self, model):
    """모델이 쓰는 토크나이저를 시작 때 한 번 검증. 못 쓰면 오류를 한 번만 남기고 None (UTF-8 바이트 상한 사용)."""
    def count(text):
      return len(model.hf_tokenizer.encode(" " + text, add_special_tokens=False).ids)
    try:
      sample = "가나상점 다라몰 계정 확인해 줘. Claude Code"
      n = count(sample)
      if not 0 < n <= utf8_token_bound(sample):
        raise ValueError(f"토큰 수가 이상함 ({n})")
      return count
    except Exception as e:
      log.error("Whisper 토크나이저를 쓸 수 없어 힌트 길이를 UTF-8 바이트 수로 보수적으로 잽니다: %s", e)
      self.token_error_logged = True
      return None

  def _count_tokens(self, text):
    """힌트 토큰 수. 토크나이저가 없거나 실패하면 절대 모자라지 않는 UTF-8 바이트 수를 쓴다 (글자 수는 과소 추정)."""
    if self.token_counter is not None:
      try:
        return self.token_counter(text)
      except Exception as e:
        if not self.token_error_logged:
          self.token_error_logged = True
          log.error("토크나이저 오류 — 이후 힌트 길이를 UTF-8 바이트 수로 잽니다: %s", e)
        self.token_counter = None
    return utf8_token_bound(text)

  def _final_prompt(self):
    """설정의 힌트 문장 + 단어장 단어 목록 (토큰 예산 안에서, 설정 문장 우선)."""
    prompt = build_prompt(self.cfg["initial_prompt"], self.vocab.words, self._count_tokens, PROMPT_BUDGET)
    if prompt:
      hint = prompt[len((self.cfg["initial_prompt"] or "").strip()):].strip()
      if hint:
        self.prompt_sentences.add(hint)  # 단어 목록이 그대로 새어 나오면 누출 필터가 잡도록
    return prompt

  def _postprocess(self, parts, final=True):
    # 단어장 치환은 정돈보다 먼저 (치환된 단어도 띄어쓰기·부호 정리를 받도록)
    # 구간 경계를 넘는 단어장 규칙(["다라몰", "개정"] → "다라몰 계정")도 적용하고 경계는 보존
    parts = self.vocab.apply_segments(parts)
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
    self.last_output = (text.strip(), hwnd, time.time(), focused_control(hwnd))
    self.pending_confirm = None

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

  SKIP_REASONS = {
    "duplicate": "이미 단어장에 있음",
    "conflict": "단어장의 정답 단어를 바꾸는 규칙이라 저장 안 함",
    "held": "보류 칸에 있는 규칙이라 저장 안 함",
    "suspicious": "어미·내용 수정이라 저장 안 함",
    "read_error": "단어장을 읽지 못해 저장 못 함",
    "write_error": "단어장 저장 실패",
  }
  CONFIRM_SECONDS = 15

  def learn_from_field(self):
    try:
      # 확인을 기다리던 후보가 있으면 이번 F8은 '저장해 주세요'라는 뜻
      pending, self.pending_confirm = self.pending_confirm, None
      same_window = not self.last_output or not self.last_output[1] or foreground_window() == self.last_output[1]
      if pending and time.time() <= pending[1] and same_window:
        self._save_learned(pending[0], pending[2], confirmed=True)
        return
      if not self.last_output or time.time() - self.last_output[2] > 600:
        self._notify("학습할 최근 받아쓰기가 없어요 (10분 이내)")
        return
      original, hwnd = self.last_output[0], self.last_output[1]
      focus = self.last_output[3] if len(self.last_output) > 3 else None
      self.wait_keys_released()
      if hwnd and foreground_window() != hwnd:
        self._notify("받아쓴 창에서 F8을 눌러 주세요")
        return
      # 같은 창이라도 다른 입력란이면 비교하지 않음 (입력란 핸들을 알 수 있는 앱에서만)
      now_focus = focused_control(hwnd)
      if focus and now_focus and now_focus != focus:
        self._notify("받아쓴 입력란에서 F8을 눌러 주세요")
        return
      field, err = self.read_focused_field()
      if err:
        self._notify(err)
        return
      if not field.strip():
        self._notify("입력창이 비어 있어요. 전송하기 전에 F8을 눌러 주세요")
        return
      candidates = extract_candidates(original, field)
      # 같은 내용을 다시 F8 해도 중복 학습하지 않도록 기준 문장 갱신
      self.last_output = (field.strip(), hwnd, time.time(), focus)
      ctx = {"before": original, "corrected": field.strip()}
      sure = [(w, r) for w, r, confirm in candidates if not confirm]
      unsure = [(w, r) for w, r, confirm in candidates if confirm]
      if unsure:
        # 공통 문맥이 없고 발음도 다른 짧은 교정: 다른 입력란의 다른 글일 수 있으니 확인받는다
        self.pending_confirm = (unsure, time.time() + self.CONFIRM_SECONDS, ctx)
        pairs = ", ".join(f"{w} → {r}" for w, r in unsure)
        self._notify(f"{pairs}  — 맞으면 {self.CONFIRM_SECONDS}초 안에 F8을 한 번 더 눌러 주세요",
                     "📚 이 교정을 저장할까요?", self.CONFIRM_SECONDS * 1000)
        if sure:
          self._save_learned(sure, ctx, quiet=True)
        return
      self._save_learned(sure, ctx)
    except Exception:
      log.exception("교정 학습 오류")
      self._notify("교정 학습 중 오류가 났어요 (로그 확인)")
    finally:
      self.learning = False

  def _save_learned(self, pairs, ctx, confirmed=False, quiet=False):
    """후보를 단어장에 저장하고 실제 결과대로 기록·안내한다 (저장 안 된 쌍은 learned에 넣지 않음)."""
    added, skipped = [], []
    for w, r in pairs:
      status = self.vocab.add_rule(w, r)
      if status == "added":
        added.append((w, r))
      else:
        skipped.append((w, r, status))
    # 사용자가 고친 문장은 문장부호 점검의 정답 데이터
    self.write_review("correction", ref=self.review_id, before=ctx["before"], corrected=ctx["corrected"],
                      learned=[list(p) for p in added],
                      skipped=[[w, r, st] for w, r, st in skipped], confirmed=confirmed)
    if added:
      log.info("교정 학습 %d건 추가%s", len(added), " (사용자 확인)" if confirmed else "")
    if skipped:
      log.info("교정 학습 저장 안 함 %d건: %s", len(skipped), ", ".join(st for _, _, st in skipped))
    if self.cfg["log_text"] and (added or skipped):
      log.info("교정 학습 내용: 추가 %s / 저장 안 함 %s", added, skipped)
    if quiet:
      return
    if added:
      msg = ", ".join(f"{w} → {r}" for w, r in added)
      if skipped:
        msg += " (그 외 " + ", ".join(f"{w} → {r}: {self.SKIP_REASONS.get(st, st)}" for w, r, st in skipped) + ")"
      self._notify(msg, "📚 단어장에 추가됨", 3500)
    elif skipped:
      msg = ", ".join(f"{w} → {r}: {self.SKIP_REASONS.get(st, st)}" for w, r, st in skipped)
      self._notify(msg, "📚 단어장에 저장하지 않았어요", 4000)
    else:
      self._notify("바뀐 단어를 찾지 못했어요")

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


_instance_mutex = None
ERROR_ALREADY_EXISTS = 183


def already_running():
  """중복 실행 확인. 처음 실행이면 False, 이미 실행 중이면 True.

  뮤텍스를 만들지 못하면(핸들 NULL — 권한 등) 다른 인스턴스가 있는지 알 수 없으므로
  오류 번호를 남기고 RuntimeError를 낸다 (키보드 훅·마이크가 겹쳐 동작하지 않도록 시작 중단).
  """
  global _instance_mutex
  kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
  kernel32.CreateMutexW.restype = wintypes.HANDLE
  kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
  handle = kernel32.CreateMutexW(None, False, "Local\\sst-dictation-single-instance")
  err = ctypes.get_last_error()  # 바로 읽어야 다른 호출에 덮이지 않음
  if not handle:
    raise RuntimeError(f"중복 실행 확인용 뮤텍스를 만들지 못함 (Windows 오류 {err})")
  if err == ERROR_ALREADY_EXISTS:
    kernel32.CloseHandle(handle)  # 기존 인스턴스의 뮤텍스를 붙잡고 있지 않게 닫음
    return True
  _instance_mutex = handle  # 프로세스가 끝날 때까지 보관
  return False


def main():
  try:
    running = already_running()
  except Exception as e:
    log.error("시작 중단: %s", e)
    return
  if running:
    log.info("이미 실행 중이라 새로 띄우지 않음")
    return
  cfg = load_config()
  log.info("시작 - 설정: %s", {k: v for k, v in cfg.items() if k != "initial_prompt"})
  Dictation(cfg).run()


if __name__ == "__main__":
  main()
