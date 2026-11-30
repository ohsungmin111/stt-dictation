"""단어장 치환 테스트: python test_vocab.py"""
import json
import tempfile
from pathlib import Path

from vocab import Vocabulary

data = {
  "_설명": "무시됨",
  "클로드 코드": ["클라우드 코드", "클로드코드"],
  "코덱스": ["코덱", "코덱 스"],
  "GitHub": ["깃헙", "기트허브"],
}
path = Path(tempfile.mkdtemp()) / "dictionary.json"
path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
v = Vocabulary(path)

CASES = [
  ("클라우드 코드로 작업해", "클로드 코드로 작업해"),
  ("클라우드코드로 작업해", "클로드 코드로 작업해"),
  ("클로드코드 열어", "클로드 코드 열어"),
  ("클로드 코드 열어", "클로드 코드 열어"),
  ("코덱한테 물어봐", "코덱스한테 물어봐"),
  ("코덱스한테 물어봐", "코덱스한테 물어봐"),
  ("코덱 스한테 물어봐", "코덱스한테 물어봐"),
  ("깃헙에 올려", "GitHub에 올려"),
  ("기트허브에 올려", "GitHub에 올려"),
  ("비디오코덱 설정", "비디오코덱 설정"),  # 단어 중간은 건드리지 않음
  ("", ""),
]
fail = 0
for src, want in CASES:
  got = v.apply(src)
  ok = got == want
  fail += not ok
  print(("OK  " if ok else "FAIL"), repr(src), "→", repr(got), "" if ok else f"(기대: {want!r})")
print("힌트:", v.prompt_hint())
print("실패:", fail)
raise SystemExit(1 if fail else 0)
