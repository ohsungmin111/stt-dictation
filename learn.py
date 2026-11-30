"""
교정 학습: 받아쓴 원문과 사용자가 고친 문장을 비교해 '잘못 인식된 표현 → 올바른 단어' 쌍을 뽑는다.
"""
import difflib
import re

PUNCT = ",.?!…~\"'()[]"
MAX_SPAN = 3  # 한 번에 학습할 최대 어절 수
WINDOW_MIN = 0.55  # 앞뒤로 다른 글이 붙었을 때 같은 말로 볼 최소 발음 유사도
# 양쪽에 똑같이 붙은 조사는 떼고 단어만 학습 ("코덱한테"/"코덱스한테" → "코덱"/"코덱스")
JOSA = sorted(
  ["에서는", "으로는", "한테서", "에게서", "에서", "으로", "까지", "부터", "한테", "에게", "이랑",
   "처럼", "보다", "이나", "랑", "하고", "은", "는", "이", "가", "을", "를", "에", "의", "도", "로", "와", "과", "만"],
  key=len, reverse=True,
)


def _core(token):
  return token.strip(PUNCT)


def _norm(s):
  return re.sub(r"[\s" + re.escape(PUNCT) + r"]", "", s).lower()


def _strip_shared_josa(a, b):
  for j in JOSA:
    if a.endswith(j) and b.endswith(j) and len(a) - len(j) >= 2 and len(b) - len(j) >= 1:
      return a[: -len(j)], b[: -len(j)]
  return a, b


CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"


def _jamo(s):
  """한글을 자음·모음으로 풀어 발음이 비슷한지 비교할 수 있게 한다. ("류헤라" → ㄹㅠㅎㅔㄹㅏ)"""
  out = []
  for ch in _norm(s):
    code = ord(ch) - 0xAC00
    if 0 <= code < 11172:
      out.append(CHO[code // 588])
      out.append(JUNG[(code % 588) // 28])
      if code % 28:
        out.append(JONG[code % 28])
    else:
      out.append(ch)
  return "".join(out)


def _similarity(x, y):
  return difflib.SequenceMatcher(a=_jamo(x), b=_jamo(y), autojunk=False).ratio()


def _best_window(tokens, size, target):
  """tokens에서 target과 가장 비슷한 연속 size개 어절과 유사도."""
  best, best_score = None, -1.0
  for k in range(len(tokens) - size + 1):
    cand = " ".join(tokens[k:k + size])
    score = _similarity(cand, target)
    if score > best_score:
      best, best_score = cand, score
  return best, best_score


def extract_pairs(original, corrected):
  """원문과 고친 문장에서 (잘못된 표현, 올바른 표현) 목록을 반환."""
  a = [_core(t) for t in original.split()]
  b = [_core(t) for t in corrected.split()]
  a = [t for t in a if t]
  b = [t for t in b if t]
  if not a or not b:
    return []
  sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
  # 원문 어절 중 그대로 남은 게 거의 없으면 다른 글로 보고 학습하지 않음
  # (1~2어절짜리 짧은 받아쓰기는 F8을 누른 것 자체가 '이렇게 고쳐라'는 뜻이므로 예외)
  kept = sum(size for _, _, size in sm.get_matching_blocks())
  if len(a) > 2 and kept < max(1, len(a) // 3):
    return []

  pairs = []
  for op, i1, i2, j1, j2 in sm.get_opcodes():
    if op != "replace":
      continue  # 단어 추가/삭제는 인식 오류가 아니라 내용 수정으로 봄
    wa, wb = a[i1:i2], b[j1:j2]
    wrong, right = " ".join(wa), " ".join(wb)
    if _norm(wrong) == _norm(right):
      continue  # 띄어쓰기만 바뀐 경우 ("정리해 줘" → "정리해줘")
    if len(wa) != len(wb):
      # 입력창에 앞뒤로 다른 글이 붙은 경우: 원문 쪽과 가장 비슷한 부분만 고른다
      # (단, 통째로 비교한 게 더 비슷하면 "클라우드 코드" → "클로드코드"처럼 전체를 쓴다)
      whole = _similarity(wrong, right)
      # 발음이 충분히 비슷해야 같은 말을 고친 것으로 본다 ("류헤라"/"뉴에라" 0.67, "얘랑"/"송장처리랑" 0.4)
      if len(wb) > len(wa):
        cand, score = _best_window(wb, len(wa), wrong)
        if score >= WINDOW_MIN and score > whole:
          right = cand
      else:
        cand, score = _best_window(wa, len(wb), right)
        if score >= WINDOW_MIN and score > whole:
          wrong = cand
    if len(wrong.split()) > MAX_SPAN or len(right.split()) > MAX_SPAN:
      continue
    if len(right.split()) > len(wrong.split()) and _similarity(wrong, right) < 0.4:
      continue  # "얘랑" → "그리고 송장처리이랑"처럼 말이 늘어나는 건 내용 수정으로 봄 ("에이 에스" → "AS"처럼 줄어드는 건 허용)
    if not wrong or not right or _norm(wrong) == _norm(right):
      continue  # 띄어쓰기·문장부호만 바뀐 경우
    stripped = _strip_shared_josa(wrong, right)
    if len(_norm(stripped[0])) >= 2:
      wrong, right = stripped
    elif len(_norm(wrong)) < 2:
      # 한 글자만 바뀐 경우("권" → "건"): 그대로 학습하면 모든 문장의 그 글자가 바뀌므로 바로 옆 단어를 붙여 학습
      # 발음이 다른 글자("이" → "그")는 잘못 들은 게 아니라 내용을 바꾼 것이므로 학습하지 않음
      if _similarity(wrong, right) < 0.5:
        continue
      if len(wa) == 1 and len(wb) == 1 and i1 > 0 and j1 > 0 and a[i1 - 1] == b[j1 - 1]:
        wrong, right = f"{a[i1 - 1]} {wrong}", f"{b[j1 - 1]} {right}"
      elif len(wa) == 1 and len(wb) == 1 and i2 < len(a) and j2 < len(b) and a[i2] == b[j2]:
        wrong, right = f"{wrong} {a[i2]}", f"{right} {b[j2]}"
      else:
        continue
    pairs.append((wrong, right))
  return pairs
