"""단어장 치환 테스트: python -m pytest test_vocab.py (또는 python test_vocab.py)"""
import json
import tempfile
from pathlib import Path

import pytest

from vocab import Vocabulary, build_prompt, suspicious_rule

data = {
  "_설명": "무시됨",
  "클로드 코드": ["클라우드 코드", "클로드코드"],
  "코덱스": ["코덱", "코덱 스"],
  "GitHub": ["깃헙", "기트허브"],
  "다라몰": ["따라몰"],
  "다라몰 계정": ["다라몰 개정"],
  "계정 추가": ["개정 추가"],
  "마바쇼핑 셀러": ["마바쇼핑 seller"],
  "마바쇼핑": [],
  # 261201 사고 규칙: 불러올 때 무시돼야 함
  "같아.근데": ["근데"],
  "같거든": ["같고"],
  "같아": ["같아요"],
  "처리해보자": ["처리해보죠"],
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
  # '개정'은 맥락 있을 때만 '계정'으로
  ("다라몰 개정 연결해 줘", "다라몰 계정 연결해 줘"),
  ("쇼핑몰 개정 추가 로딩", "쇼핑몰 계정 추가 로딩"),
  ("법 개정 내용 봐 줘", "법 개정 내용 봐 줘"),
  ("따라몰 개정 확인", "다라몰 계정 확인"),
  ("마바쇼핑 seller 열어", "마바쇼핑 셀러 열어"),  # 단어 보호 때문에 못 바꾸던 맥락 규칙
  # 어미·내용을 바꾸는 규칙은 적용되지 않음
  ("일단은 근데 이제 해 보자", "일단은 근데 이제 해 보자"),
  ("안됐던 것 같고, 지금 바로", "안됐던 것 같고, 지금 바로"),
  ("될 것 같아요", "될 것 같아요"),
  ("같이 처리해보죠", "같이 처리해보죠"),
]

SUSPICIOUS = [
  ("근데", "같아.근데", True),
  ("같고", "같거든", True),
  ("되겠네", "되긴해", True),
  ("같아요", "같아", True),
  ("거요", "거야", True),
  ("근데", "같아 근데", True),
  ("코덱", "코덱스", False),
  ("가나산점", "가나상점", False),
  ("아스트로", "아스트라", False),
  ("규정", "교정", False),
  ("다라몰 개정", "다라몰 계정", False),
  ("주문권이지", "주문건이지", False),
  ("교정서", "교정이", False),
]


@pytest.mark.parametrize("src,want", CASES)
def test_apply(src, want):
  assert v.apply(src) == want


@pytest.mark.parametrize("wrong,right,bad", SUSPICIOUS)
def test_suspicious_rule(wrong, right, bad):
  assert bool(suspicious_rule(wrong, right)) is bad


def test_add_rejects_ending_change():
  assert v.add("같고", "같거든") is False
  assert v.add("근데", "같아.근데") is False


def test_build_prompt_keeps_base_within_budget():
  base = "가나상점 다라몰 계정"
  words = ["다라몰", "코덱스", "도우미", "아주아주긴단어" * 10]
  prompt = build_prompt(base, words, len, budget=25)
  assert prompt.startswith(base)  # 설정 문장은 잘리지 않음
  assert "다라몰, " not in prompt  # 이미 들어 있는 단어는 중복으로 넣지 않음
  assert "코덱스" in prompt and "아주아주긴단어" not in prompt
  assert len(prompt) <= 25


# ---------- 검토서 5·6번: 예시 단어장(dictionary.example.json)으로 재현 ----------
# 개인 단어장(dictionary.json)은 저장소에 없으므로, 같은 구조의 일반 예시 단어장을 쓴다.
BASE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def real():
  p = Path(tempfile.mkdtemp()) / "dictionary.json"
  p.write_text((BASE / "dictionary.example.json").read_text(encoding="utf-8"), encoding="utf-8")
  return Vocabulary(p)


@pytest.mark.parametrize("src,want", [
  # 5번: 정답 단어를 품은 한 어절 규칙이 뒷글자를 먹으면 안 됨
  ("재고정리이지", "재고정리이지"),
  ("그건 재고정리이지?", "그건 재고정리이지?"),
  ("재고정리이고 반품이야", "재고정리이고 반품이야"),
  ("재고정리이랑 같이 봐 줘", "재고정리랑 같이 봐 줘"),  # 조사만 붙은 경우는 교정
  ("재고정리이 해 줘", "재고정리 해 줘"),
  ("재고절이 해 줘", "재고정리 해 줘"),
  # 6번: 그 자체로 정상 단어인 표현은 맥락 없이 바꾸지 않음
  ("규정 위반이야", "규정 위반이야"),
  ("횟수 제한 있어?", "횟수 제한 있어?"),
  ("기피 대상이야", "기피 대상이야"),
  ("초원에 가자", "초원에 가자"),
  ("스케일 업 해 줘", "스케일 업 해 줘"),
  ("예수님", "예수님"),
  ("실버 색상으로 바꿔 줘", "실버 색상으로 바꿔 줘"),
  ("법 개정 내용 봐 줘", "법 개정 내용 봐 줘"),
  # 오인식이 확인된 구절은 계속 교정
  ("단어 규정이 제대로 안되고 있어", "단어 교정이 제대로 안되고 있어"),
  ("모델 설정이랑 기피 설정 해 줘", "모델 설정이랑 깊이 설정 해 줘"),
  ("다라몰 개정 확인해", "다라몰 계정 확인해"),
  ("따라몰 개정 확인해", "다라몰 계정 확인해"),
  ("마바쇼핑 개정 추가", "마바쇼핑 계정 추가"),
])
def test_real_dictionary(real, src, want):
  assert real.apply(src) == want


def test_held_rules_cannot_be_added_again(real):
  """보류 칸의 규칙은 F8 학습(add)으로 다시 들어오지 않는다."""
  assert real.add_rule("실버", "실제") == "held"
  assert real.add_rule("규정", "교정") == "held"
  assert real.add_rule("횟수", "회수") == "held"


def test_add_rule_reports_reason():
  p = Path(tempfile.mkdtemp()) / "dictionary.json"
  p.write_text(json.dumps({"마바쇼핑": ["마바쇼빙"]}, ensure_ascii=False), encoding="utf-8")
  vv = Vocabulary(p)
  assert vv.add_rule("마바쇼핑", "마바쇼펑") == "conflict"
  assert vv.add_rule("마바쇼빙", "마바쇼핑") == "duplicate"
  assert vv.add_rule("같고", "같거든") == "suspicious"
  assert vv.add_rule("마바소핑", "마바쇼핑") == "added"
  p.write_text("{깨진 파일", encoding="utf-8")
  assert vv.add_rule("마바쇼뻥", "마바쇼핑") == "read_error"


# ---------- 검토서 10·11번: 힌트 토큰 예산 ----------
def test_build_prompt_truncates_long_base():
  """설정 문장만 230토큰 → 예산 200 안으로 문장 앞부분을 보존해 자른다."""
  base = "".join(chr(0xAC00 + i) for i in range(230))  # len 기준 230토큰
  prompt = build_prompt(base, [], len, budget=200)
  assert len(prompt) <= 200
  assert prompt == base[:200]


def test_build_prompt_long_base_leaves_no_room_for_words():
  base = "가" * 230
  prompt = build_prompt(base, ["코덱스"], len, budget=200)
  assert len(prompt) <= 200 and "코덱스" not in prompt


def test_build_prompt_skips_only_oversized_word():
  assert build_prompt("A", ["LONG", "B"], len, budget=3) == "A B"
  # 고른 단어끼리는 등록 순서 유지
  assert build_prompt("", ["가", "아주긴단어", "나"], len, budget=4) == "가, 나"


if __name__ == "__main__":
  raise SystemExit(pytest.main([__file__, "-q"]))
