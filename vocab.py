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


def _variant_pattern(variant):
  """띄어쓰기 무시 + 영문 대소문자 무시 정규식. 한글 단어 중간에서 잘못 잡히지 않게 앞쪽 경계를 둔다."""
  chars = [re.escape(c) for c in variant if not c.isspace()]
  body = r"\s*".join(chars)
  return re.compile(r"(?<![가-힣A-Za-z0-9])" + body, re.IGNORECASE)


class Vocabulary:
  def __init__(self, path):
    self.path = Path(path)
    self.mtime = None
    self.rules = []  # [(compiled pattern, 올바른 단어)]
    self.words = []
    if not self.path.exists():
      self.path.write_text(json.dumps(EXAMPLE, ensure_ascii=False, indent=2), encoding="utf-8")
    self.reload_if_changed()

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

    rules, words = [], []
    for correct, variants in data.items():
      if correct.startswith("_") or not isinstance(variants, list):
        continue
      words.append(correct)
      for v in variants:
        if isinstance(v, str) and v.strip() and v.strip() != correct:
          rules.append((v, correct))
    # 긴 표현부터 바꿔야 "클라우드 코드"가 "클라우드"보다 먼저 적용됨
    rules.sort(key=lambda r: len(r[0].replace(" ", "")), reverse=True)
    self.rules = [(_variant_pattern(v), c) for v, c in rules]
    self.words = words
    # 이미 올바르게 나온 단어 보호용 (긴 단어부터)
    self.word_patterns = [(_variant_pattern(w), w) for w in sorted(words, key=len, reverse=True)]
    log.info("단어장 로딩: 단어 %d개, 치환 규칙 %d개", len(words), len(rules))
    return True

  def apply(self, text):
    if not text or not self.rules:
      return text
    slots = []

    def hold(word):
      slots.append(word)
      return f"{len(slots) - 1}"

    # 1) 이미 맞게 나온 단어는 자리표시자로 보호 ("코덱스"가 "코덱스스"가 되지 않도록)
    for pattern, word in self.word_patterns:
      text = pattern.sub(lambda m, w=word: hold(w), text)
    # 2) 잘못 인식된 표현 치환 (치환 결과도 보호해서 다른 규칙이 다시 건드리지 않게)
    for pattern, correct in self.rules:
      text = pattern.sub(lambda m, c=correct: hold(c), text)
    return re.sub("(\\d+)", lambda m: slots[int(m.group(1))], text)

  def add(self, wrong, right):
    """학습한 교정을 단어장 파일에 추가하고 바로 반영. 추가했으면 True."""
    try:
      data = json.loads(self.path.read_text(encoding="utf-8"))
    except Exception as e:
      log.error("단어장 읽기 실패로 학습 내용을 저장하지 못함: %s", e)
      return False
    # 이미 등록된 '올바른 단어'를 다른 말로 바꾸는 규칙은 충돌하므로 만들지 않음
    if any(k.replace(" ", "") == wrong.replace(" ", "") for k in data if not k.startswith("_")):
      return False
    variants = data.setdefault(right, [])
    if not isinstance(variants, list):
      return False
    if any(v.replace(" ", "") == wrong.replace(" ", "") for v in variants):
      return False
    variants.append(wrong)
    tmp = self.path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(self.path)  # 저장 도중 끊겨도 단어장이 깨지지 않도록
    self.mtime = None
    self.reload_if_changed()
    return True

  def prompt_hint(self):
    """Whisper 힌트에 넣을 단어 목록 문장."""
    return ", ".join(self.words)
