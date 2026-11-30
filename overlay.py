"""
실시간 받아쓰기 미리보기 창.

포커스를 빼앗지 않는(WS_EX_NOACTIVATE) 반투명 창을 입력 대상 창이 있는 모니터 하단에 띄운다.
tkinter는 자기 스레드에서만 다뤄야 하므로 전용 스레드 + 명령 큐로 동작한다.
모든 명령에는 녹음 세션 번호와 단계가 붙고, 지난 세션·이전 단계의 늦은 명령은 버린다.
"""
import ctypes
import logging
import queue
import threading
from ctypes import wintypes

GWL_EXSTYLE = -20
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020  # 마우스 클릭 통과
WS_EX_TOOLWINDOW = 0x00000080  # 작업 표시줄에 안 보이게
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000
SW_HIDE = 0
SW_SHOWNOACTIVATE = 4
HWND_TOPMOST = -1
SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE = 0x0001, 0x0002, 0x0010
MONITOR_DEFAULTTONEAREST = 2

log = logging.getLogger("stt")

# 단계 순서: 같은 세션 안에서는 뒤 단계만 앞 단계를 덮을 수 있음
PHASES = {"listen": 0, "process": 1, "done": 2}

user32 = ctypes.windll.user32
user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
user32.SetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
user32.MonitorFromWindow.restype = wintypes.HMONITOR
user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]


class MONITORINFO(ctypes.Structure):
  _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
              ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]


def work_area(hwnd):
  """대상 창이 있는 모니터의 작업 영역 (작업 표시줄 제외)."""
  try:
    mon = user32.MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
    info = MONITORINFO()
    info.cbSize = ctypes.sizeof(MONITORINFO)
    if mon and user32.GetMonitorInfoW(mon, ctypes.byref(info)):
      r = info.rcWork
      return r.left, r.top, r.right, r.bottom
  except Exception:
    pass
  return None


class Overlay:
  def __init__(self, enabled=True):
    self.enabled = enabled
    self.cmds = queue.Queue()
    self.ready = threading.Event()
    if enabled:
      threading.Thread(target=self._run, daemon=True).start()

  # ---------- 외부에서 호출 (아무 스레드) ----------
  def show(self, text, status, session, phase, target_hwnd=None):
    """text가 None이면 직전 문장을 유지하고 상태만 바꾼다."""
    if self.enabled:
      self.cmds.put(("show", session, phase, (text, status, target_hwnd)))

  def hide(self, session, delay_ms=0):
    if self.enabled:
      self.cmds.put(("hide", session, None, delay_ms))

  # ---------- tkinter 스레드 ----------
  def _run(self):
    import os
    import tkinter as tk

    previous_fg = user32.GetForegroundWindow()
    root = tk.Tk()
    # tk 콜백 예외도 로그에 남김 (pythonw에서는 화면에 안 보임)
    root.report_callback_exception = lambda *exc: log.error("미리보기 창 콜백 오류", exc_info=exc)
    root.withdraw()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.88)
    root.configure(bg="#1e1e1e")

    self.status_var = tk.StringVar()
    self.text_var = tk.StringVar()
    tk.Label(root, textvariable=self.status_var, fg="#ff6b6b", bg="#1e1e1e",
             font=("Malgun Gothic", 9, "bold"), anchor="w").pack(fill="x", padx=14, pady=(8, 0))
    self.text_label = tk.Label(root, textvariable=self.text_var, fg="white", bg="#1e1e1e",
                               font=("Malgun Gothic", 13), justify="left", anchor="w", wraplength=640)
    self.text_label.pack(fill="both", padx=14, pady=(2, 10))

    root.update_idletasks()
    self.hwnd = int(root.wm_frame(), 16)
    style = user32.GetWindowLongPtrW(self.hwnd, GWL_EXSTYLE)
    style |= WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_LAYERED
    user32.SetWindowLongPtrW(self.hwnd, GWL_EXSTYLE, style)
    user32.ShowWindow(self.hwnd, SW_HIDE)
    # tk 창 생성 시 포커스를 한 번 가져갈 수 있음 → 지금 전경 창이 우리 프로세스 것일 때만 원래 창으로 돌려줌
    fg = user32.GetForegroundWindow()
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(fg, ctypes.byref(pid))
    if previous_fg and fg != previous_fg and pid.value == os.getpid():
      if not user32.SetForegroundWindow(previous_fg):
        pass  # Windows가 거절할 수 있음 (사용자가 직접 클릭하면 됨)

    self.root = root
    self.session = 0
    self.phase = -1
    self.target_hwnd = None
    self.hide_job = None
    self.ready.set()
    root.after(30, self._poll)
    root.mainloop()

  def _place(self):
    root = self.root
    root.update_idletasks()
    w = max(360, min(680, self.text_label.winfo_reqwidth() + 28))
    h = root.winfo_reqheight()
    area = work_area(self.target_hwnd) if self.target_hwnd else None
    if area:
      left, top, right, bottom = area
    else:
      left, top, right, bottom = 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()
    x = left + (right - left - w) // 2
    y = bottom - h - 40
    root.geometry(f"{w}x{h}+{x}+{y}")
    # tk는 창을 '숨김' 상태로 알고 있어 geometry가 실제 창에 적용되지 않으므로 Windows API로 직접 배치
    user32.SetWindowPos(self.hwnd, HWND_TOPMOST, x, y, w, h, SWP_NOACTIVATE)

  def _hide_now(self, session):
    if session == self.session:
      user32.ShowWindow(self.hwnd, SW_HIDE)

  def _poll(self):
    try:
      self._drain()
    except Exception:
      # 여기서 예외가 나면 다음 _poll 예약이 사라져 미리보기가 영영 멈추므로 반드시 잡는다
      log.exception("미리보기 창 처리 오류")
    self.root.after(30, self._poll)

  def _drain(self):
    try:
      while True:
        cmd, session, phase, payload = self.cmds.get_nowait()
        if session < self.session:
          continue  # 지난 녹음의 늦은 명령
        if cmd == "show":
          rank = PHASES[phase]
          if session == self.session and rank < self.phase:
            continue  # 같은 녹음의 이전 단계 명령 ("정리 중" 뒤의 늦은 "듣는 중")
          text, status, target = payload
          if session != self.session:
            self.text_var.set("")
          self.session, self.phase = session, rank
          if target:
            self.target_hwnd = target
          if self.hide_job:
            self.root.after_cancel(self.hide_job)
            self.hide_job = None
          if text is not None:
            self.text_var.set(text or "…")
          self.status_var.set(status)
          # deiconify()는 창을 활성화하므로 쓰지 않고 비활성 표시
          user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)
          self._place()
        elif cmd == "hide":
          if self.hide_job:
            self.root.after_cancel(self.hide_job)
            self.hide_job = None
          if payload:
            self.hide_job = self.root.after(payload, lambda s=session: self._hide_now(s))
          else:
            self._hide_now(session)
    except queue.Empty:
      pass
