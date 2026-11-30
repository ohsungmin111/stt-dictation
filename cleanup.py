"""
받아쓴 한국어 텍스트 정돈: 군말 제거, 문장부호·띄어쓰기 정리, 문장 끝 마침표/물음표 보정.

원칙: 확실할 때만 고치고 애매하면 원문을 보존한다.
- URL·파일명·식별자·숫자 서식(1,000원, .env, obj.method())은 건드리지 않는다.
- 뜻이 있을 수 있는 한 음절 단어와 접속어("그러니까")는 지우지 않는다.
"""
import re

# ---------- 군말 ----------
# 늘어진 소리는 항상 군말 (음음, 으음, 어어, 흠, 에에, 아아, 그그 ...)
ALWAYS_FILLER = re.compile(r"^(음{2,}|으+음+|으{2,}|어{2,}|흠+|에{2,}|아{2,}|그{2,}|엄+)$")
# 한 음절 군말 후보: 뒤에 쉼표/말줄임이 붙었거나 바로 반복될 때만 제거
SHORT_FILLER = {"어", "아", "에", "그", "음"}
# 문장 맨 앞에서 뒤에 말이 이어질 때도 군말로 보는 것 (가장 흔한 두 가지만)
START_FILLER = {"음", "어"}
# 쉼표/말줄임이 붙은 문두 군말 표현
LEADING_FILLER = re.compile(r"^뭐랄까\s*[,…]+\s*")

MARKS = ",…."
SENT_END = (".", "?", "!")

# ---------- 문장 끝 ----------
HANGUL_END = re.compile(r"[가-힣A-Za-z0-9)\]]$")
# 확실한 의문 어미 ("고프니까" 같은 연결어미 '니까'는 제외, '합니까/입니까'는 아래에서 처리)
QUESTION_END = re.compile(r"((?<!니)까|까요|나요|냐|는지요|는가요|을래요|ㄹ래요)$")
QUESTION_WORD = re.compile(r"(^|\s)(몇|언제|어디|누가|누구|왜|무슨|어떻게|어떤|얼마|뭐가|뭘|무엇)(?!냐하면)")
QUESTION_WORD_END = re.compile(r"(요|야|어|지|니)$")
# 세그먼트 경계에서 문장이 끝났다고 볼 수 있는 종결 어미
FINAL_ENDING = re.compile(r"(다|요|죠|니다|네요|군요|까|나요|냐|자)$")

# ---------- 보호 대상 ----------
PLACEHOLDER = "{}"
PLACEHOLDER_RE = re.compile("(\\d+)")
TRAIL = ",.?!…"


def _has_batchim(ch, index):
  """한글 음절의 받침 번호 확인 (4=ㄴ, 8=ㄹ, 17=ㅂ)."""
  code = ord(ch) - 0xAC00
  return 0 <= code < 11172 and code % 28 == index


def _has_batchim_rieul(ch):
  return _has_batchim(ch, 8)


def _has_batchim_bieup(ch):
  return _has_batchim(ch, 17)


def protect(text):
  """URL·파일명·식별자·서식 숫자 토큰을 자리표시자로 바꿔 규칙 적용에서 제외."""
  saved = []
  out = []
  for tok in text.split(" "):
    core = tok.rstrip(TRAIL)
    tail = tok[len(core):]
    is_url = re.match(r"^(https?://|www\.)", core)
    technical = re.search(r"[A-Za-z0-9]", core) and re.search(r"[./\\_:@(),=]", core)
    if core and (is_url or technical):
      saved.append(core)
      out.append(PLACEHOLDER.format(len(saved) - 1) + tail)
    else:
      out.append(tok)
  return " ".join(out), saved


def restore(text, saved):
  return PLACEHOLDER_RE.sub(lambda m: saved[int(m.group(1))], text)


def _is_filler(tokens, i, sentence_start):
  token = tokens[i]
  core = token.rstrip(MARKS)
  if not core:
    return False
  if ALWAYS_FILLER.match(core):
    return True
  if core not in SHORT_FILLER:
    return False
  has_mark = len(core) < len(token) and not token.endswith(".")  # "어," "그…"
  nxt = tokens[i + 1].rstrip(MARKS) if i + 1 < len(tokens) else None
  repeated = nxt == core  # "그 그 파일" → 앞의 것 제거
  if has_mark or repeated:
    # 발화 전체가 이것 하나면 대답("어.")일 수 있으니 보존
    return len(tokens) > 1
  return core in START_FILLER and sentence_start and nxt is not None


def remove_fillers(text):
  tokens = text.split()
  out = []
  sentence_start = True
  for i, tok in enumerate(tokens):
    if _is_filler(tokens, i, sentence_start):
      # 군말에 붙은 마침표/물음표는 앞 단어로 옮겨 문장 경계를 유지
      if tok.endswith(SENT_END) and out and not out[-1].endswith(SENT_END):
        out[-1] += tok[-1]
      continue
    out.append(tok)
    sentence_start = tok.endswith(SENT_END)
  return " ".join(out)


def fix_spacing(text):
  """흔한 띄어쓰기 오류만 사전식으로 교정 (ㄹ 관형형 + 의존명사)."""
  def rieul(m):
    return m.group(1) + " " + m.group(2) if _has_batchim_rieul(m.group(1)) else m.group(0)

  t = re.sub(r"([가-힣])(수(?=있|없|도|가|는|밖에))", rieul, text)
  t = re.sub(r"([가-힣])(것(?=[이은을도]|같|$|\s)|거(?=예요|에요|야|라|면|같|\s같|니까|든지)|때(?!문))", rieul, t)
  t = re.sub(r"수(있|없)", r"수 \1", t)  # "할 수있어" → "할 수 있어"
  t = re.sub(r"(것|거)(같)", r"\1 \2", t)  # "것같아" → "것 같아"
  return t


def tidy_punctuation(text):
  t = text
  t = re.sub(r"\s+", " ", t)
  t = re.sub(r"\.{3,}", "…", t)  # 말줄임표는 먼저 보존
  t = re.sub(r"\s+([,.?!…])", r"\1", t)  # 부호 앞 공백 제거
  t = re.sub(r",\s*(?=[,.?!])", "", t)  # ", ." 같은 잔여 쉼표
  t = re.sub(r"([.?!])\1+", r"\1", t)  # 중복 마침표/물음표
  t = re.sub(r"([,.?!])(?=[가-힣A-Za-z])", r"\1 ", t)  # 부호 뒤 공백 보장 (숫자 앞은 제외)
  t = re.sub(r"^[\s,.…]+", "", t)  # 맨 앞 부호 제거
  t = re.sub(r"\s*,\s*$", "", t)  # 끝 쉼표 제거
  return t.strip()


def is_question(sentence):
  s = sentence.rstrip()
  if QUESTION_END.search(s):
    return True
  # 합니까·입니까·됩니까 (ㅂ받침 + 니까)
  if s.endswith("니까") and len(s) >= 3 and _has_batchim_bieup(s[-3]):
    return True
  # 한가요·인가요·은가요 (ㄴ받침 + 가요). "가요"(go) 단독은 평서문일 수 있어 제외
  if s.endswith("가요") and len(s) >= 3 and _has_batchim(s[-3], 4):
    return True
  last = s.split(". ")[-1]
  return bool(QUESTION_WORD.search(last) and QUESTION_WORD_END.search(s))


def ensure_sentence_end(sentence):
  s = sentence.rstrip()
  if not s or not HANGUL_END.search(s):
    return s
  return s + ("?" if is_question(s) else ".")


# ---------- '건'이 '권'으로 들리는 오류 ----------
# 업무 단어 뒤의 '권'은 '건'으로 본다 (주문권 → 주문건, 반품 2권 → 반품 2건)
GEON_NOUNS = (
  "주문|반품|교환|취소|송장|배송|출고|입고|발주|회수|문의|품절|정산|결제|환불|클레임|CS|미처리|처리|"
  "신규|누락|오류|접수|요청|소명|철회|보류|중복|미발송|미출고|확인"
)
# '권'으로 시작하는 진짜 단어(권한, 권리, 권장 ...)는 제외
NOT_GEON = r"(?![한리장유고위역력투선])"
GEON_AFTER_NOUN = re.compile(rf"({GEON_NOUNS})(\s?)(\d+\s?)?권{NOT_GEON}")
# 지시어·수량 뒤 '권' ("이 권", "해당 권", "몇 권") — 띄어 쓴 경우만
GEON_AFTER_DET = re.compile(rf"(?<![가-힣])(이|그|저|해당|한|두|세|네|몇|각)\s권{NOT_GEON}(?=\s|[은는이가을를도만씩별]|[.,?!]|$)")
# 숫자 + 권 + 업무 동사 ("3권 처리했어" → "3건 처리했어")
GEON_COUNT_VERB = re.compile(r"(\d+)\s?권(?=\s?(처리|확인|남|있|들어|접수|완료|누락|발생|더|정도))")


def fix_geon(text):
  t = GEON_AFTER_NOUN.sub(lambda m: m.group(1) + m.group(2) + (m.group(3) or "") + "건", text)
  t = GEON_AFTER_DET.sub(lambda m: m.group(1) + " 건", t)
  t = GEON_COUNT_VERB.sub(r"\1건", t)
  return t


# ---------- 쉼표 줄이기 ----------
# 이 말 뒤의 쉼표는 남긴다 (대답·접속어)
COMMA_KEEP_WORDS = {
  "네", "예", "응", "아니", "아니요", "아뇨", "그리고", "그런데", "근데", "그래서", "하지만", "그러나",
  "그러니까", "그니까", "그러면", "그럼", "또는", "혹은", "게다가", "그래도", "참고로", "예를", "즉",
}
# 긴 문장에서 절이 끝나는 연결 어미 뒤의 쉼표는 남긴다 ("~한데, ~지만, ~니까,")
COMMA_KEEP_ENDING = re.compile(r"(데|지만|니까|면서|는데|더니|도록)$")
LONG_SENTENCE = 40  # 이 글자 수보다 긴 문장에서만 연결 어미 쉼표 유지


def reduce_commas(text):
  """말을 멈출 때마다 Whisper가 넣는 쉼표를 줄인다. 대답·접속어 뒤와 긴 문장의 절 경계만 남김."""
  sentences = re.split(r"(?<=[.?!])\s+", text)
  out = []
  for sent in sentences:
    long_sentence = len(sent.replace(" ", "")) > LONG_SENTENCE
    tokens = sent.split(" ")
    for i, tok in enumerate(tokens):
      if not tok.endswith(",") or i == len(tokens) - 1:
        continue
      word = tok[:-1]
      if word in COMMA_KEEP_WORDS:
        continue
      if long_sentence and COMMA_KEEP_ENDING.search(word):
        continue
      tokens[i] = word
    out.append(" ".join(tokens))
  return " ".join(out)


def _clean_core(text, comma_mode="keep"):
  t = remove_fillers(text)
  t = LEADING_FILLER.sub("", t)
  t = fix_geon(t)
  t = fix_spacing(t)
  t = tidy_punctuation(t)
  if comma_mode == "reduce":
    t = reduce_commas(t)
  return t


def clean_text(text, end_punctuation=True, comma_mode="keep"):
  if not text or not text.strip():
    return ""
  t, saved = protect(text.strip())  # 자리표시자 덕분에 "1,000원"의 쉼표는 줄이기 대상이 아님
  t = _clean_core(t, comma_mode)
  if end_punctuation:
    t = ensure_sentence_end(restore(t, saved))
    return t
  return restore(t, saved)


def clean_segments(segments, end_punctuation=True, comma_mode="keep"):
  """세그먼트를 합친 뒤 정돈. 세그먼트 경계는 확실한 종결 어미일 때만 문장으로 끊는다."""
  pieces = [s.strip() for s in segments if s and s.strip()]
  if not pieces:
    return ""
  joined = []
  for i, p in enumerate(pieces):
    if end_punctuation and i < len(pieces) - 1 and FINAL_ENDING.search(p):
      p = ensure_sentence_end(p)
    joined.append(p)
  return clean_text(" ".join(joined), end_punctuation, comma_mode)
