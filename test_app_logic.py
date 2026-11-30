"""앱 흐름 테스트 (검토서 7·8·9·12·13번 재현): python -m pytest test_app_logic.py"""
import glob
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import app
from cleanup import clean_segments
from vocab import Vocabulary, build_prompt

BASE = Path(__file__).resolve().parent


def _initial_prompt():
  """개인 설정(config.json)이 있으면 그 힌트 문장을, 없으면 저장소의 예시 설정 문장을 쓴다."""
  path = BASE / "config.json"
  if not path.exists():
    path = BASE / "config.example.json"
  return json.loads(path.read_text(encoding="utf-8"))["initial_prompt"]


@pytest.fixture
def real_vocab(tmp_path):
  path = tmp_path / "dictionary.json"
  path.write_text((BASE / "dictionary.example.json").read_text(encoding="utf-8"), encoding="utf-8")
  return Vocabulary(path)


# ---------- 7번: 인식 구간 경계에서 여러 어절 규칙이 끊김 ----------
def test_rule_across_segment_boundary(real_vocab):
  ns = SimpleNamespace(cfg=dict(app.DEFAULT_CONFIG), vocab=real_vocab)
  one = app.Dictation._postprocess(ns, ["다라몰 개정 확인해 줘"])
  two = app.Dictation._postprocess(ns, ["다라몰", "개정 확인해 줘"])
  assert "다라몰 계정" in one
  assert two == one, f"구간이 나뉘면 결과가 달라짐: {two!r} / {one!r}"


def test_segment_boundaries_are_kept(real_vocab):
  """정돈이 쓰는 구간 경계는 그대로 남아야 한다 (어절 수가 같은 치환)."""
  assert real_vocab.apply_segments(["그거 했어", "다라몰", "개정 확인"]) == ["그거 했어", "다라몰", "계정 확인"]
  assert real_vocab.apply_segments(["다라몰 개정"]) == ["다라몰 계정"]
  # 경계가 있는 원문과 없는 원문의 최종 결과가 같음
  a = clean_segments(real_vocab.apply_segments(["주문 확인했어", "쇼핑몰", "개정 추가해 줘"]), True, "reduce")
  b = clean_segments(real_vocab.apply_segments(["주문 확인했어", "쇼핑몰 개정 추가해 줘"]), True, "reduce")
  assert a == b and "쇼핑몰 계정 추가" in a


# ---------- 8·9번: F8 학습 ----------
@pytest.fixture
def learner(make_app, monkeypatch):
  d = make_app()
  focus = {"value": 7}
  field = {"value": ""}
  monkeypatch.setattr(app, "focused_control", lambda hwnd: focus["value"], raising=False)
  monkeypatch.setattr(app, "clipboard_has_non_text", lambda: False)
  d.paste = lambda text: None
  d.wait_keys_released = lambda timeout=2.0: None
  d.read_focused_field = lambda: (field["value"], None)
  d.focus, d.field = focus, field

  def rules():
    data = json.loads(app.DICT_PATH.read_text(encoding="utf-8"))
    return {(v, k) for k, vs in data.items() if not k.startswith("_") and isinstance(vs, list) for v in vs}

  def reviews():
    if not app.REVIEW_PATH.exists():
      return []
    return [json.loads(x) for x in app.REVIEW_PATH.read_text(encoding="utf-8").splitlines() if x]

  d.rules, d.reviews = rules, reviews
  return d


def test_unrelated_short_text_in_other_field_needs_confirmation(learner):
  """'사과'를 받아쓴 뒤 같은 창의 다른 입력란에 '창문'을 적고 F8 → 바로 저장하지 않고 확인을 받는다."""
  learner.deliver("사과", 111)
  learner.field["value"] = "창문"
  learner.learn_from_field()
  assert ("사과", "창문") not in learner.rules(), "공통 문맥 없는 짧은 글이 바로 영구 규칙이 됨"
  assert "저장할까요" in learner.overlay.texts()
  # 사용자가 맞다고 F8을 한 번 더 누르면 저장
  learner.learn_from_field()
  assert ("사과", "창문") in learner.rules()


def test_other_input_control_is_refused(learner):
  """입력란 핸들을 알 수 있는 앱에서 다른 입력란으로 옮겨 F8 → 비교하지 않는다."""
  learner.deliver("일단 마바소핑에서 주문 확인해 줘", 111)
  before = learner.rules()
  learner.focus["value"] = 8
  learner.field["value"] = "일단 마바쇼핑에서 주문 확인해 줘"
  learner.learn_from_field()
  assert learner.rules() == before, "다른 입력란의 글로 학습함"
  assert "받아쓴 입력란" in learner.overlay.texts()


def test_same_field_real_correction_still_learned(learner):
  learner.deliver("일단 마바소핑에서 주문 확인해 줘", 111)
  learner.field["value"] = "일단 마바쇼핑에서 주문 확인해 줘"
  learner.learn_from_field()
  assert ("마바소핑", "마바쇼핑") in learner.rules()
  assert learner.reviews()[-1]["learned"] == [["마바소핑", "마바쇼핑"]]


def test_held_rule_is_not_relearned(learner):
  """보류 칸으로 옮긴 '실버 → 실제'는 F8로 다시 들어오지 않는다."""
  learner.deliver("실버 색상 주문 확인해 줘", 111)
  learner.field["value"] = "실제 색상 주문 확인해 줘"
  learner.learn_from_field()
  assert ("실버", "실제") not in learner.rules()
  assert learner.reviews()[-1]["learned"] == []


def test_rejected_correction_is_not_recorded_as_learned(learner):
  """9번: 정답 단어 '마바쇼핑'을 '마바쇼펑'으로 고침 → 저장 거절. 기록의 learned는 비고, 안내도 실제 이유를 말한다."""
  learner.deliver("마바쇼핑 주문 확인해 줘", 111)
  learner.field["value"] = "마바쇼펑 주문 확인해 줘"
  learner.learn_from_field()
  assert ("마바쇼핑", "마바쇼펑") not in learner.rules()
  rec = learner.reviews()[-1]
  assert rec["learned"] == [], rec
  shown = learner.overlay.texts()
  assert "이미 단어장에 있는 교정" not in shown
  assert "정답 단어" in shown, shown


# ---------- 12번: 토크나이저 오류 시 글자 수로 계산 ----------
class _BrokenTokenizer:
  def encode(self, *a, **k):
    raise RuntimeError("토크나이저 고장")


def _broken_ns():
  model = SimpleNamespace(hf_tokenizer=_BrokenTokenizer())
  return SimpleNamespace(model=model, token_counter=lambda t: model.hf_tokenizer.encode(t), token_error_logged=False)


@pytest.mark.parametrize("text", ["가나상점 다라몰 계정", "🙂🙂🙂 마바쇼핑 Seller", "ㄱㄴㄷ 도우미"])
def test_token_count_fallback_is_upper_bound(text):
  """토크나이저가 실패하면 글자 수(과소 추정)가 아니라 UTF-8 바이트 수(토큰 수의 확실한 상한)를 쓴다."""
  n = app.Dictation._count_tokens(_broken_ns(), text)
  assert n >= len(text.encode("utf-8")), f"글자 수({len(text)})로 계산함: {n}"


def test_broken_tokenizer_detected_at_start(caplog):
  ns = SimpleNamespace(token_error_logged=False)
  assert app.Dictation._make_token_counter(ns, SimpleNamespace(hf_tokenizer=_BrokenTokenizer())) is None
  assert ns.token_error_logged


def _real_tokenizer():
  hub = os.path.expanduser("~/.cache/huggingface/hub")
  found = glob.glob(os.path.join(hub, "models--*faster-whisper-large-v3-turbo", "snapshots", "*", "tokenizer.json"))
  if not found:
    pytest.skip("Whisper 토크나이저 파일 없음")
  import tokenizers
  return tokenizers.Tokenizer.from_file(found[0])


def test_utf8_bound_holds_for_real_whisper_tokenizer():
  """보수적 상한(UTF-8 바이트 수)이 실제 Whisper 토크나이저로 재도 항상 토큰 수 이상인지 검증."""
  tok = _real_tokenizer()
  texts = [_initial_prompt()]
  review = BASE / "review.jsonl"
  if review.exists():
    for line in review.read_text(encoding="utf-8").splitlines():
      try:
        rec = json.loads(line)
      except ValueError:
        continue
      if rec.get("raw"):
        texts.append(rec["raw"])
  for t in texts:
    real = len(tok.encode(" " + t, add_special_tokens=False).ids)
    assert real <= app.utf8_token_bound(t), t[:20]


def test_final_prompt_fits_budget_with_real_tokenizer(real_vocab):
  tok = _real_tokenizer()
  count = lambda t: len(tok.encode(" " + t, add_special_tokens=False).ids)  # noqa: E731
  base = _initial_prompt()
  prompt = build_prompt(base, real_vocab.words, count, app.PROMPT_BUDGET)
  assert count(prompt) <= app.PROMPT_BUDGET
  assert prompt.startswith(base)
  # 토크나이저가 고장 나 바이트 상한으로 계산해도 예산을 넘지 않음
  safe = build_prompt(base, real_vocab.words, app.utf8_token_bound, app.PROMPT_BUDGET)
  assert count(safe) <= app.PROMPT_BUDGET


# ---------- 13번: 뮤텍스 생성 실패를 최초 실행으로 처리 ----------
class _Fn:
  def __init__(self, result):
    self.result = result
    self.calls = []

  def __call__(self, *args):
    self.calls.append(args)
    return self.result


def _patch_mutex(monkeypatch, handle, last_error):
  kernel32 = SimpleNamespace(CreateMutexW=_Fn(handle), CloseHandle=_Fn(1))
  monkeypatch.setattr(app.ctypes, "WinDLL", lambda *a, **k: kernel32)
  monkeypatch.setattr(app.ctypes, "get_last_error", lambda: last_error)
  started = []
  monkeypatch.setattr(app, "Dictation", lambda cfg: started.append(cfg) or SimpleNamespace(run=lambda: None))
  monkeypatch.setattr(app, "_instance_mutex", None)
  return kernel32, started


def test_mutex_creation_failure_stops_start(monkeypatch):
  """CreateMutexW가 NULL·오류 5 → 최초 실행으로 보지 않고 시작을 중단한다."""
  _, started = _patch_mutex(monkeypatch, None, 5)
  app.main()
  assert not started, "뮤텍스를 못 만들었는데 앱이 시작됨"


def test_mutex_existing_instance_exits(monkeypatch):
  kernel32, started = _patch_mutex(monkeypatch, 1234, 183)
  app.main()
  assert not started


def test_mutex_first_instance_starts_and_keeps_handle(monkeypatch):
  _, started = _patch_mutex(monkeypatch, 1234, 0)
  app.main()
  assert len(started) == 1
  assert app._instance_mutex == 1234


if __name__ == "__main__":
  raise SystemExit(pytest.main([__file__, "-q"]))
