"""받아쓰기 기록(review.jsonl)의 Whisper 원문으로 돌리는 회귀 테스트: python -m pytest test_review_regression.py

지켜야 할 약속
1) 정돈(cleanup)은 군말 제거·문장부호·띄어쓰기만 한다. 원문에 없는 글자를 넣거나 어미를 바꾸지 않는다.
   (예외: 업무 단어 뒤 '권' → '건' 교정)
2) 단어장(dictionary.json)까지 거친 최종 문장에 새로 생긴 낱말은 '원문에 실제로 있던 오인식 표현'에서
   나온 것이어야 한다. 결과가 단어장 정답 단어이기만 하면 통과하던 구멍을 막는다 (검토서 6번).
   → 261201 사고("근데" → "같아. 근데", "같고" → "같거든")가 다시 생기지 않게 막는다.
3) 그 자체로 정상 단어인 표현(규정·횟수·기피 등)을 맥락 없이 바꾸는 규칙이 없어야 하고,
   보존 문장("규정 위반", "재고정리이지" 등)은 단어장을 거쳐도 그대로여야 한다.

review.jsonl은 이 PC에만 있는 기록이라, 없으면 내장 예시만 검사한다.
"""
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from cleanup import clean_segments
from vocab import Vocabulary, _norm

BASE = Path(__file__).resolve().parent
REVIEW = BASE / "review.jsonl"
# 개인 단어장이 없으면(공개 저장소) 예시 단어장으로 같은 규칙 검사를 한다
DICT = BASE / "dictionary.json"
if not DICT.exists():
  DICT = BASE / "dictionary.example.json"

# 내장 예시 (261201 사고 문장을 짧게 줄인 것)
BUILTIN = [
  "어제 시작을 했어서 일단은 근데 이제 다시 볼게",
  "그걸 바꿨단 말이지 근데 그거는 아니야",
  "클릭이 안됐던 것 같고, 지금 바로 해 줘",
  "음 그러니까 그 그 파일 열어 줘",
  "반품권 처리했어 어, 그리고 주문 3권 남았어",
]
# 군말로 지워질 수 있는 글자 (음, 어, 아, 에, 그, 흠, 으음, 엄, 뭐랄까)
FILLER_CHARS = set("음어아에그흠으엄뭐랄까")
PUNCT = re.compile(r"[\s,.?!…]")


def _raws():
  raws = list(BUILTIN)
  if REVIEW.exists():
    for line in REVIEW.read_text(encoding="utf-8").splitlines():
      try:
        rec = json.loads(line)
      except ValueError:
        continue
      if rec.get("kind") == "dictation" and rec.get("raw"):
        raws.append(rec["raw"])
  return raws


RAWS = _raws()
IDS = [f"{i:03d}" for i in range(len(RAWS))]


def _chars(s):
  # '권'/'건'은 같은 글자로 본다 (업무 단어 뒤 '권' → '건' 교정은 허용)
  return PUNCT.sub("", s).replace("건", "권")


def _is_subsequence(small, big):
  it = iter(big)
  return all(ch in it for ch in small)


@pytest.mark.parametrize("raw", RAWS, ids=IDS)
def test_cleanup_adds_no_words(raw):
  """정돈 결과의 글자는 원문 글자를 순서대로 지우기만 해서 나와야 한다."""
  out = clean_segments([raw], True, "reduce")
  src, dst = _chars(raw), _chars(out)
  assert _is_subsequence(dst, src), f"정돈이 원문에 없는 글자를 만듦: {raw!r} → {out!r}"
  removed = Counter(src) - Counter(dst)
  assert set(removed) <= FILLER_CHARS, f"군말이 아닌 글자를 지움 {dict(removed)}: {raw!r} → {out!r}"


@pytest.fixture(scope="module")
def vocab(tmp_path_factory):
  if not DICT.exists():
    pytest.skip("단어장 파일 없음")
  # 단어장을 복사해서 사용 (테스트가 단어장 파일을 건드리지 않도록)
  path = tmp_path_factory.mktemp("dict") / "dictionary.json"
  path.write_text(DICT.read_text(encoding="utf-8"), encoding="utf-8")
  return Vocabulary(path)


def _cores(s):
  return [t.strip(",.?!…") for t in s.split() if t.strip(",.?!…")]


def _unexplained(raw, out, vocab):
  """out에서 새로 생긴 낱말 중, 원문에 있던 단어장 규칙의 '잘못된 표현'으로 설명되지 않는 것 목록."""
  raw_tokens = set(_cores(raw))
  raw_flat = _chars(raw).lower()
  raw_norm = _norm(_chars(raw)).lower()
  bad = []
  for tok in _cores(out):
    if tok in raw_tokens:
      continue
    flat = _chars(tok).lower()
    if flat in raw_flat:
      continue  # 띄어쓰기·대소문자만 바뀜 ("것같아" → "것 같아", "Stt" → "STT")
    t = _norm(tok).lower()
    explained = False
    for wrong, correct in vocab.pairs:
      if _norm(_chars(wrong)).lower() not in raw_norm:
        continue  # 이 규칙의 잘못된 표현이 원문에 없으면 이 규칙으로는 설명 못 함
      pieces = [_norm(correct).lower()] + [_norm(x).lower() for x in correct.split()]
      if any(pc and t.startswith(pc) for pc in pieces):
        explained = True
        break
    if not explained:
      bad.append(tok)
  return bad


@pytest.mark.parametrize("raw", RAWS, ids=IDS)
def test_full_pipeline_new_words_come_from_rules(raw, vocab):
  """단어장 + 정돈을 거친 뒤 새로 생긴 낱말은 원문의 오인식 표현 → 정답 규칙으로 설명돼야 한다."""
  out = clean_segments(vocab.apply_segments([raw]), True, "reduce")
  bad = _unexplained(raw, out, vocab)
  assert not bad, f"규칙으로 설명되지 않는 낱말 {bad} 생김: {raw!r} → {out!r}"


# 그 자체로 정상 단어라 맥락 없이(한 어절 규칙으로) 바꾸면 안 되는 표현
COMMON_WORDS = {
  "규정", "횟수", "기피", "초원", "스케일", "예수", "실버", "개정", "근데", "같고", "같아요", "거요",
  "변화하기", "되겠네", "회수", "교정", "깊이", "초안", "스킬", "실제", "아까", "승인",
}
# 단어장을 거쳐도 그대로여야 하는 문장 (검토서 5·6번 재현 + 사고 사례)
KEEP_AS_IS = [
  "규정 위반이야", "횟수 제한 있어?", "기피 대상이야", "초원에 가자", "스케일 업 해 줘", "예수님",
  "실버 색상으로 바꿔 줘", "법 개정 내용 봐 줘", "재고정리이지", "그건 재고정리이지?", "근데 이거 봐 줘",
  "될 것 같고, 지금 해 줘", "될 것 같아요", "변화하기 전에", "되겠네",
]


def _bare_common_word_rules(vocab):
  return [(w, c) for w, c in vocab.pairs if len(w.split()) == 1 and _norm(w) in COMMON_WORDS]


def _changed_keep_sentences(vocab):
  return [(s, vocab.apply(s)) for s in KEEP_AS_IS if vocab.apply(s) != s]


def test_no_bare_common_word_rules(vocab):
  """정상 단어를 단독으로 바꾸는 규칙은 보류 칸에 있어야 한다 (구절 단위 규칙만 허용)."""
  bad = _bare_common_word_rules(vocab)
  assert not bad, f"정상 단어를 맥락 없이 바꾸는 규칙: {bad}"


def test_keep_sentences_unchanged(vocab):
  bad = _changed_keep_sentences(vocab)
  assert not bad, f"보존해야 할 문장이 바뀜: {bad}"


# ---------- 검사 자체가 구멍을 잡는지 확인 (나쁜 단어장·나쁜 정돈을 일부러 넣어 봄) ----------
def _vocab_from(tmp_path, data):
  path = tmp_path / "dictionary.json"
  path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
  return Vocabulary(path)


def test_checker_catches_bare_common_word_rule(tmp_path):
  """1차 단어장의 '규정 → 교정' 같은 규칙을 넣으면 검사가 실패를 보고해야 한다."""
  bad = _vocab_from(tmp_path, {"교정": ["규정"], "재고정리": ["재고정리이"]})
  assert _bare_common_word_rules(bad)
  changed = dict(_changed_keep_sentences(bad))
  assert changed.get("규정 위반이야") == "교정 위반이야"


def test_checker_rejects_dictionary_word_without_rule(tmp_path):
  """정돈이 원문에 없던 단어장 정답 단어('교정')를 만들어 내면, 정답 단어라도 통과시키지 않는다."""
  v = _vocab_from(tmp_path, {"교정": [], "단어 교정": ["단어 규정"]})
  assert _unexplained("규정 위반이야", "교정 위반이야", v) == ["교정"]
  assert _unexplained("단어 규정이 안돼", "단어 교정이 안돼", v) == []


def test_dictionary_rules_do_not_change_endings(vocab):
  """단어장에 어미만 바꾸거나 말을 덧붙이는 규칙이 있어도 실제로는 적용되지 않아야 한다."""
  from vocab import suspicious_rule
  data = json.loads(DICT.read_text(encoding="utf-8"))
  bad = []
  for correct, variants in data.items():
    if correct.startswith("_") or not isinstance(variants, list):
      continue
    for v in variants:
      if suspicious_rule(v, correct) and vocab.apply(v) != v:
        bad.append((v, correct))
  assert not bad, f"어미·내용을 바꾸는 단어장 규칙이 적용됨: {bad}"


@pytest.mark.parametrize("raw", BUILTIN[:3])
def test_incident_sentences_keep_endings(raw, vocab):
  """261201 사고 문장: '같아'·'같거든'이 끼어들지 않는다."""
  out = clean_segments([vocab.apply(raw)], True, "reduce")
  assert "같아" not in out and "같거든" not in out, out
