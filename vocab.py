"""
사용자 단어장: 잘못 인식되는 표현을 원하는 단어로 바꾼다.

dictionary.json 형식
{
  "올바른 단어": ["잘못 인식되는 표현1", "잘못 인식되는 표현2"],
  ...
}
- 띄어쓰기는 무시하고 비교한다 ("클로드코드" = "클로드 코드").
- 영문은 대소문자를 무시한다.
- 파일을 저장하면 다음 발화부터 자동 반영된다 (재시작 불필요).
- 어미만 바꾸는 규칙("같고"→"같거든")이나 문장부호·말이 덧붙는 규칙("근데"→"같아.근데")은
  받아쓰기 오류 교정이 아니라 내용 수정이므로 불러올 때 무시한다 (suspicious_rule).
- "다라몰 개정"처럼 단어장 단어가 들어 있는 여러 어절 맥락 규칙은 단어 보호보다 먼저 적용한다.
  단어장 단어가 들어 있는 한 어절 규칙("재고정리이" → "재고정리")은 완전한 어절이거나 조사만 붙은
  경우에만 먼저 적용한다 ("재고정리이지"의 '이'를 먹지 않도록).
- "규정"처럼 그 자체로 정상 단어인 표현은 단독 규칙으로 두지 말고 "단어 규정" → "단어 교정"처럼
  오인식이 확인된 구절로 등록한다. 보류 칸(_보류_내용수정)의 규칙은 F8 학습으로도 다시 넣지 않는다.
"""
import json
import logging
import re
from pathlib import Path

log = logging.getLogger("stt")

EXAMPLE = {
  "_설명": "왼쪽에 원하는 단어, 오른쪽 목록에 잘못 인식되는 표현을 적으세요. '_'로 시작하는 항목은 무시됩니다.",
  "클로드 코드": ["클라우드 코드", "클로드코드", "글로드 코드"],
  "코덱스": ["코덱", "코덱 스"],
}

HELD_KEY = "_보류_내용수정"

# 어미로 쓰이는 조각. 앞부분이 같고 뒷부분이 이것들로만 바뀌면 '어미 수정'으로 본다.
# ("같고"/"같거든", "처리해보죠"/"처리해보자", "되겠네"/"되긴해", "같아요"/"같아")
ENDING_PIECES = sorted([
  "거든", "는데", "은데", "잖아", "니까", "습니", "니다", "구나", "던데", "더라",
  "겠", "긴", "았", "었", "였", "했", "시", "고", "죠", "자", "네", "해", "요", "야", "아", "어",
  "지", "다", "니", "까", "냐", "나", "데", "면", "서", "게", "래", "라", "든", "던", "군", "세", "봐",
], key=len, reverse=True)
INNER_PUNCT = re.compile(r"[.?!,…]")
# 어절 끝에 붙는 조사 (learn.py와 같이 씀)
JOSA = sorted(
  ["에서는", "으로는", "한테서", "에게서", "에서", "으로", "까지", "부터", "한테", "에게", "이랑",
   "처럼", "보다", "이나", "랑", "하고", "은", "는", "이", "가", "을", "를", "에", "의", "도", "로", "와", "과", "만"],
  key=len, reverse=True,
)
# 자리표시자 (사용 영역 문자라 실제 받아쓰기에 나오지 않음)
SLOT_OPEN, SLOT_CLOSE = "", ""
SLOT_RE = re.compile(SLOT_OPEN + r"(\d+)" + SLOT_CLOSE)


def _norm(s):
  return re.sub(r"\s", "", s).lower()


def _is_endings(s):
  """s가 어미 조각만으로 이루어졌는지 (빈 문자열 포함)."""
  if not s:
    return True
  return any(s.startswith(p) and _is_endings(s[len(p):]) for p in ENDING_PIECES)


def suspicious_rule(wrong, right):
  """잘못 인식된 표현 → 올바른 단어 규칙이 '내용 수정'이면 이유를, 괜찮으면 None을 돌려준다."""
  w, r = wrong.strip(), right.strip()
  if INNER_PUNCT.search(w) or INNER_PUNCT.search(r):
    return "문장부호 포함"
  nw, nr = _norm(w), _norm(r)
  if not nw or not nr or nw == nr:
    return None
  # 원래 어절 앞뒤에 다른 어절이 덧붙음 ("근데" → "같아 근데")
  tw, tr = w.split(), r.split()
  if len(tr) > len(tw) and any(tr[i:i + len(tw)] == tw for i in range(len(tr) - len(tw) + 1)):
    return "말 추가"
  prefix = 0
  while prefix < min(len(nw), len(nr)) and nw[prefix] == nr[prefix]:
    prefix += 1
  if prefix >= 1 and _is_endings(nw[prefix:]) and _is_endings(nr[prefix:]):
    return "어미만 바뀜"
  return None


def _truncate_to_budget(text, count_tokens, budget):
  """text를 앞에서부터 토큰 예산만큼만 남긴다 (글자 단위 이분 탐색)."""
  if count_tokens(text) <= budget:
    return text
  lo, hi = 0, len(text)  # text[:lo]는 예산 안, text[:hi]는 예산 초과
  while hi - lo > 1:
    mid = (lo + hi) // 2
    if count_tokens(text[:mid]) <= budget:
      lo = mid
    else:
      hi = mid
  return text[:lo].rstrip()


def build_prompt(base, words, count_tokens, budget=200):
  """Whisper 힌트 = 설정 문장 + 단어장 단어. faster-whisper는 223토큰을 넘으면 '앞부분'을 잘라 버리므로
  설정 문장을 먼저 같은 토크나이저로 재서 예산 안에 넣고, 남는 자리에만 단어를 붙인다.

  - 설정 문장만으로 예산을 넘으면 문장 앞에서부터 예산만큼만 남긴다 (단어는 들어갈 자리가 없음).
  - 단어 하나가 예산을 넘으면 그 단어만 건너뛰고 다음 단어를 계속 본다 (고른 단어끼리 등록 순서 유지).
  """
  base = (base or "").strip()
  if base:
    base = _truncate_to_budget(base, count_tokens, budget)
  seen = _norm(base)
  picked = []
  for w in words:
    if not w or _norm(w) in seen:
      continue  # 설정 문장에 이미 있는 단어는 다시 넣지 않음
    candidate = ", ".join(picked + [w])
    text = f"{base} {candidate}".strip()
    if count_tokens(text) > budget:
      continue  # 이 단어만 빼고 뒤의 짧은 단어는 계속 시도
    picked.append(w)
    seen += _norm(w)
  hint = ", ".join(picked)
  return " ".join(p for p in (base, hint) if p) or None


def _variant_pattern(variant):
  """띄어쓰기 무시 + 영문 대소문자 무시 정규식. 한글 단어 중간에서 잘못 잡히지 않게 앞쪽 경계를 둔다."""
  chars = [re.escape(c) for c in variant if not c.isspace()]
  body = r"\s*".join(chars)
  return re.compile(r"(?<![가-힣A-Za-z0-9])" + body, re.IGNORECASE)


_JOSA_ALT = "|".join(re.escape(j) for j in JOSA)


def _word_pattern(variant):
  """완전한 어절이거나 조사만 붙은 경우에만 맞는 패턴. ("재고정리이랑"은 맞고 "재고정리이지"는 안 맞음)"""
  body = _variant_pattern(variant).pattern
  return re.compile(body + r"(?=(?:" + _JOSA_ALT + r")?(?![가-힣A-Za-z0-9]))", re.IGNORECASE)


def _keep_breaks(matched, correct):
  """인식 구간 경계(줄바꿈)를 가로지른 치환이면 같은 위치의 띄어쓰기를 줄바꿈으로 되돌려 경계를 보존한다.
  어절 수가 달라 위치를 맞출 수 없으면 두 구간을 합친다."""
  if "\n" not in matched:
    return correct
  gaps = re.findall(r"\s+", matched)
  tokens = correct.split(" ")
  if len(gaps) != len(tokens) - 1:
    return correct
  out = tokens[0]
  for gap, tok in zip(gaps, tokens[1:]):
    out += ("\n" if "\n" in gap else " ") + tok
  return out


class Vocabulary:
  def __init__(self, path):
    self.path = Path(path)
    self.mtime = None
    self.rules = []  # [(compiled pattern, 올바른 단어)] 단어 보호 뒤에 적용
    self.phrase_rules = []  # 단어장 단어가 들어 있는 여러 어절 규칙 ("다라몰 개정") — 보호보다 먼저
    self.word_rules = []  # 단어장 단어가 들어 있는 한 어절 규칙 ("재고정리이") — 어절 경계에서만 먼저
    self.word_patterns = []
    self.words = []
    self.pairs = []  # 실제로 적용되는 (잘못된 표현, 올바른 단어)
    if not self.path.exists():
      self.path.write_text(json.dumps(EXAMPLE, ensure_ascii=False, indent=2), encoding="utf-8")
    self.reload_if_changed()

  @property
  def context_rules(self):
    return self.phrase_rules + self.word_rules

  def reload_if_changed(self):
    try:
      mtime = self.path.stat().st_mtime
    except OSError:
      return False
    if mtime == self.mtime:
      return False
    self.mtime = mtime
    try:
      data = json.loads(self.path.read_text(encoding="utf-8"))
    except Exception as e:
      log.error("단어장 읽기 실패 (기존 단어장 유지): %s", e)
      return False

    rules, words, skipped = [], [], 0
    for correct, variants in data.items():
      if correct.startswith("_") or not isinstance(variants, list):
        continue
      words.append(correct)
      for v in variants:
        if isinstance(v, str) and v.strip() and v.strip() != correct:
          reason = suspicious_rule(v, correct)
          if reason:
            skipped += 1
            log.warning("단어장 규칙 무시 (%s): %r → %r", reason, v, correct)
            continue
          rules.append((v, correct))
    # 긴 표현부터 바꿔야 "클라우드 코드"가 "클라우드"보다 먼저 적용됨
    rules.sort(key=lambda r: len(r[0].replace(" ", "")), reverse=True)
    keys = [_norm(w) for w in words]
    phrase, word, plain = [], [], []
    for v, c in rules:
      if not any(k and k in _norm(v) for k in keys):
        plain.append((_variant_pattern(v), c))
      elif len(v.split()) > 1:
        # "다라몰 개정" → "다라몰 계정": 보호 단계에서 "다라몰"이 먼저 묶이면 못 바꾸므로 먼저 적용
        phrase.append((_variant_pattern(v), c))
      else:
        # "재고정리이" → "재고정리": 정답 단어를 품은 한 어절 변형은 어절 끝·조사 앞에서만 먼저 적용
        word.append((_word_pattern(v), c))
    self.phrase_rules, self.word_rules, self.rules = phrase, word, plain
    self.words = words
    self.pairs = rules
    # 이미 올바르게 나온 단어 보호용 (긴 단어부터)
    self.word_patterns = [(_variant_pattern(w), w) for w in sorted(words, key=len, reverse=True)]
    log.info("단어장 로딩: 단어 %d개, 치환 규칙 %d개 (무시 %d개)", len(words), len(rules), skipped)
    return True

  def apply(self, text):
    if not text or not (self.rules or self.context_rules):
      return text
    slots = []

    def hold(word):
      slots.append(word)
      return f"{SLOT_OPEN}{len(slots) - 1}{SLOT_CLOSE}"

    def sub(pattern, correct, s, keep):
      return pattern.sub(lambda m: keep(_keep_breaks(m.group(0), correct)), s)

    # 0) 맥락 규칙 먼저 ("다라몰 개정" → "다라몰 계정"; 보호 단계에서 "다라몰"이 먼저 묶이면 못 바꿈)
    for pattern, correct in self.context_rules:
      text = sub(pattern, correct, text, hold)
    # 1) 이미 맞게 나온 단어는 자리표시자로 보호 ("코덱스"가 "코덱스스"가 되지 않도록)
    for pattern, word in self.word_patterns:
      text = sub(pattern, word, text, hold)
    # 2) 잘못 인식된 표현 치환 (치환 결과도 보호해서 다른 규칙이 다시 건드리지 않게)
    for pattern, correct in self.rules:
      text = sub(pattern, correct, text, hold)
    text = SLOT_RE.sub(lambda m: slots[int(m.group(1))], text)
    # 3) 앞 단계에서 고쳐진 단어로 맥락이 생긴 경우 ("따라몰 개정" → "다라몰 개정" → "다라몰 계정")
    for pattern, correct in self.context_rules:
      text = sub(pattern, correct, text, lambda x: x)
    return text

  def apply_segments(self, parts):
    """Whisper 인식 구간 목록에 단어장 적용. 구간 경계를 넘는 규칙(["다라몰", "개정"])도 적용하고,
    정돈(clean_segments)이 쓰는 구간 경계는 가능한 한 그대로 둔다."""
    parts = [p.replace("\n", " ") for p in parts]
    if len(parts) <= 1:
      return [self.apply(p) for p in parts]
    return self.apply("\n".join(parts)).split("\n")

  def add_rule(self, wrong, right):
    """학습한 교정을 단어장 파일에 추가하고 바로 반영. 결과를 문자열로 돌려준다.

    added: 저장함 / suspicious: 어미·내용 수정 / held: 보류 칸에 있는 규칙 / conflict: 정답 단어를 바꾸는 규칙
    duplicate: 이미 있음 / read_error: 단어장 읽기 실패 / write_error: 저장 실패
    """
    try:
      data = json.loads(self.path.read_text(encoding="utf-8"))
    except Exception as e:
      log.error("단어장 읽기 실패로 학습 내용을 저장하지 못함: %s", e)
      return "read_error"
    # 어미 수정·말 추가는 인식 오류가 아니므로 저장하지 않음
    if suspicious_rule(wrong, right):
      return "suspicious"
    # 보류 칸으로 옮긴 규칙("실버" → "실제")은 F8로 다시 들어오지 않게 함
    held = data.get(HELD_KEY)
    if isinstance(held, dict):
      for c, vs in held.items():
        if isinstance(vs, list) and _norm(c) == _norm(right) and any(
            isinstance(v, str) and _norm(v) == _norm(wrong) for v in vs):
          return "held"
    # 이미 등록된 '올바른 단어'를 다른 말로 바꾸는 규칙은 충돌하므로 만들지 않음
    if any(_norm(k) == _norm(wrong) for k in data if not k.startswith("_")):
      return "conflict"
    variants = data.setdefault(right, [])
    if not isinstance(variants, list):
      return "conflict"
    if any(isinstance(v, str) and _norm(v) == _norm(wrong) for v in variants):
      return "duplicate"
    variants.append(wrong)
    try:
      tmp = self.path.with_suffix(".tmp")
      tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
      tmp.replace(self.path)  # 저장 도중 끊겨도 단어장이 깨지지 않도록
    except Exception as e:
      log.error("단어장 저장 실패: %s", e)
      return "write_error"
    self.mtime = None
    self.reload_if_changed()
    return "added"

  def add(self, wrong, right):
    """추가했으면 True (예전 호출 방식 유지)."""
    return self.add_rule(wrong, right) == "added"

  def prompt_hint(self):
    """Whisper 힌트에 넣을 단어 목록 문장."""
    return ", ".join(self.words)
