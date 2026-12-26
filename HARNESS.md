# 하네스: 자식 — 잇는 손 (logis-center)

부모는 [benchmark/HARNESS.md](https://github.com/Qntology/benchmark/blob/main/HARNESS.md)다. 부모는 문항마다 세 프로젝트에서 알맞은 조합을 골라 풀고 처음 깨진 마디를 찾는다. 이 저장소는 맡은 마디의 실패를 **제 N:N 세계에서 되살려 고친 뒤** 올려 보낸다. 부모와 자식은 같은 일곱 걸음을 걷고, 세 프로젝트는 서로를 쓰는 고리다. 이 문서는 그 자리와 규칙을 정한다. 형제는 [premium-discount](https://github.com/Qntology/premium-discount/blob/main/HARNESS.md)와 [louis-vision](https://github.com/Qntology/louis-vision/blob/main/HARNESS.md)이다.

`loop.py` 명령은 모두 benchmark 저장소의 폴더에서 돌린다. 갈래의 정의와 배운 것은 그곳의 `projects/logis-center.json`이, 지금 상태는 `python scripts/loop.py show logis-center.<갈래>`가 답한다. HTML을 처리하는 일곱 층은 [logic.md](logic.md)에 있다.

## 1. 이 저장소의 자리

**잇는 손.** 어수선한 쪽과 서류를 구조로 바꾸고, 번호로 이어서, 사람의 말로 찾게 한다.

- **층 2, 프로젝트 가운데 맨 위다. 마지막 주자다.** `louis-vision`(층 1)과 `premium-discount`의 라이브러리(층 0)를 모두 쓴다. 아래 둘은 이 저장소를 부르지 않으므로, 세 프로젝트가 모두 든 답은 **이 앱만** 낼 수 있다. 부모의 자체 벤치마크 [one-world](https://github.com/Qntology/benchmark/blob/main/HARNESS.md#one-world)가 이 앱에서 끝난다.
- **실패가 가장 많이 드러나고, 원인은 자주 아래에 있다.** 여기서 고치기 전에 아래의 일인지 본다.
- **아래의 것을 쓴다.** 문서 형식과 벡터는 `louis-vision`이, 배정과 통계와 질문 나누기는 `premium-discount`가 맡는다. 사본을 만들지 않는다.

하지 않는 것: 그림을 보는 모델과 형식 푸는 코드를 따로 만드는 일, 통계와 배정과 판정 규칙을 따로 만드는 일, HTML을 한 번에 분류하는 일, 점수 때문에 보안 장치를 약하게 하는 일.

## 2. 갈래와 단계

실패는 앞 단계부터 본다. 라벨을 못 알아보면 뜻을 의심하기 전에 언어와 유형부터 본다. "앱이 닿는 길"은 2026-12-25에 소스를 읽어 확인했다. 모두 `apps/core/src/scheduler.rs`의 `process_task`나 `apps/core/src/query.rs`의 `ai_search_complex`에서 시작한다.

### 쪽을 구조로 — `logis-center.pages`

받는 것은 쪽의 HTML, 내는 것은 언어, 유형, 목록인지 상세인지, 기록마다의 줄이다. 이 결과는 앱 안의 변수라 바깥에서는 기록에 남는 말로만 보인다.

| 단계 | 코드 | 앱이 닿는 길 · 앱이 남기는 말 |
|---|---|---|
| 줄로 바꾸기 | `crates/logis-pug/src/utils/parsing.rs::convert_to_clean_pug` | `process_task` |
| 언어 알기 | `crates/logis-bias/src/lang_utils.rs::detect_document_language` | `process_task` · `[DOC LANG]` |
| 본문 고르기 | `crates/logis-pug/src/utils/main_content.rs::main_html` | **없다.** 벤치마크 프로그램만 부른다 |
| 잡음 빼기 | `apps/core/src/scheduler.rs::[GLOBAL DROP]` | `process_task`. 이 말은 지금까지의 실행 기록에 한 번도 나오지 않는다 |
| 유형 정하기 | `apps/core/src/scheduler.rs::[PAGE-TYPE CLASSIFICATION]` | `process_task` · `Classified Page Type`, `[PAGE TYPE BY LABELS]` |
| 목록과 상세 | `apps/core/src/scheduler/list_census.rs::layout_evidence` | `process_task` · `[STRUCT LAYOUT]` |
| 행 나누기 | `apps/core/src/scheduler/list_census.rs::decisive_list` | `process_task` · `Target Selector configured as` |

### 값을 필드에 — `logis-center.fields`

받는 것은 위의 구조나 문서 파일, 내는 것은 저장된 기록과 찾을 조각이다.

| 단계 | 코드 | 앱이 닿는 길 · 앱이 남기는 말 |
|---|---|---|
| 파일 읽기 | `apps/core/src/parsers/mod.rs::document_html` | `process_task`. `louis-vision`의 `parse_docs_bytes`가 읽고, 실패하면 `crates/logis-parsers/src/documents.rs`의 옛 판독기로 물러선다. 무역 서류는 `scheduler/trading.rs::process_trading_task`가 같은 판독기를 쪽마다 부른다(`document_pages_html`). 짝지은 줄의 수를 `라벨-값 행 N개`로 남긴다 |
| 틀 벗기기 | `crates/logis-pug/src/utils/main_content.rs::without_frame` | `process_task`, 상세 화면만 |
| 쌍 만들기 | `crates/logis-pug/src/utils/ai_utils.rs::collect_record_pairs` | `process_task` · `[DETAIL PAIR]` |
| 필드에 배정 | `apps/core/src/scheduler.rs::[EXCLUSIVE ASSIGN]` | `process_task` → `label_table.rs` → `premium-discount`의 `place_by_scores` · `[LABEL TABLE]`. 무역 서류는 `scheduler/trading.rs`가 첫 쪽(`[TRADING PLINKO ASSIGN]`)과 이어지는 쪽(`[CONTINUATION ASSIGN]`)을 따로 배정하고, 첫 쪽의 빈 칸만 모델에 묻는다. 라벨이 필드의 이름이거나 제목이 당사자의 이름이면 견주지 않고 그대로 믿는다(`name_key`, `field_under`) |
| 모델로 채우기 | `apps/core/src/scheduler.rs::[FORMAT REJECT]` | `process_task`, 빈 칸만 |
| 원문과 대조 | `crates/logis-pug/src/utils/ai_utils.rs::synthesis_fact_gate` | `process_task` · `[SYNTHESIS GROUNDING]`. 모델이 쓴 문장만 본다. 무역 서류의 번호는 쪽에 인쇄된 것만 받는다(`drop_an_invented_number`) |
| 저장과 색인 | `apps/core/src/scheduler/indexing.rs::save_item` | `process_task` · `[RELAY REF BIND]`, `[RELAY LEDGER]`. 화면의 링크가 가리키는 기록을 연결로 함께 남긴다. 어느 유형의 링크인지는 `link_kind.rs`가 주소로 가린다 |

### 잇고 말로 찾기 — `logis-center.search`

받는 것은 질문과 물은 자리, 내는 것은 기록의 순위다.

| 단계 | 코드 | 앱이 닿는 길 · 앱이 남기는 말 |
|---|---|---|
| 어디서 찾기 | `apps/core/src/query.rs::probe_trade_query` | `ai_search_complex` · `[TRADE QUERY PROBE]`. 항구나 수출자처럼 서류에만 있는 이름을 말하면 서류에서 찾는다 |
| 질의 나누기 | `apps/core/src/stanza.rs::analyze_query` | `ai_search_complex`. 어떤 기록을 묻는지(`query_domains`)와 질문이 말한 달을 읽었는지(`[EXACT PERIOD]`)를 센다. 달 이름은 앞말('in', '에')이 있어야 달이라, 분석기가 지우려는 그 앞말을 지킨다(`keep_the_period`). 달 이름은 어떤 기록인지 말해 주지 않으므로 종류를 정하는 투표에서 뺀다(`spans_that_say_the_kind`). 다른 문자로 적힌 이름을 분석기가 문장부호라고 불러도 버리지 않는다(`keep_the_names`) |
| 후보 모으기 | `crates/logis-search/src/fusion.rs::literal_ranking_top_k` | `ai_search_complex` · `[WHOLE QUERY FUSION/` |
| 순위 합치기 | `crates/logis-search/src/fusion.rs::fuse_query_tracks` | 위와 같다 |
| 건너가기 | `apps/core/src/search_relation.rs::relation_join` | `ai_search_complex` · `[RELATION]` |

## 3. N:N 세계 (자식 시나리오)

부모가 넘긴 실패는 아래 세계의 **새 검사**가 된다. 정답은 사람이 적지 않고 세계가 계산한다. 앱은 창 없이 시험 실행기(`apps/core/tests/it/synthetic_eval.rs::run_plan`)가 부른다. 실행기는 앱과 같은 `process_task`와 `ai_search_complex`를 지난다.

| 세계 | 갈래 | 무엇이 얽히나 | 세는 법 (benchmark 저장소) |
|---|---|---|---|
| 쇼핑몰의 세계: `SyntheticData/commerce` 384장 가운데 목록 96, 상세 32 | pages, fields | 여섯 가지 기록 × 열두 언어 × 여섯 모양, 상태 탭과 추천 상품 같은 함정 | `scripts/count_lists.py`, `scripts/count_shop_pages.py`, `scripts/count_lines.py` |
| 이름을 지운 세계: 같은 화면 150장 | pages, fields | 메뉴와 본체가 모두 `div`이고 이름은 기계가 지었다 | `scripts/unsaid_pages.py`로 만들고 위와 같이 센다 |
| **이어진 가게의 세계**: `SyntheticData/relational`, 가게 넷 | search, pages, fields | 주문 → 운송장 → 상품 → 리뷰 → 무역 서류가 같은 번호로 이어진 기록 461건, 화면 44장, 서류 28건, 질문 324개 | `scripts/count_search.py`, `scripts/count_shop_pages.py`. 화면이 이어 준 두 기록을 앱도 이었는지는 `scripts/one_world.py links`, 서류 28장(독일어, 영어, 일본어, 한국어)의 값 520개와 서류끼리 가리키는 40쌍은 `scripts/one_world.py papers`(`--shops`로 두 가게씩) |
| 열한 언어의 서류: `SyntheticData/trading/ml` 55장 | fields | 서식 다섯 × 영어를 뺀 열한 언어, 날짜와 숫자를 적는 법이 저마다 다르다 | `scripts/count_papers.py`. 고칠 때는 보지 않고 고친 앞뒤에만 센다 |
| 작은 서류 열네 장: benchmark의 `little_papers.py` | fields | 위의 55장에 없는 모양이 겹친다: 머리글의 주소, 한 줄에 적힌 당사자, 품목 아래의 합계, 계약금과 환율, 통화가 둘인 쪽, 서식의 이름을 단 열, 쌍점 없이 적힌 송장 | `scripts/count_papers.py --little` |
| 틀에 없는 질문 40가지: benchmark의 `odd_questions.py` | search | 뺀 달, 견준 두 달, 날짜 뒤의 사람과 값, 달과 이름이 같은 도시, 리뷰로 말한 상품 | `scripts/count_odd_questions.py` |
| 문서의 세계: `louis-vision`에서 빌린 200건과 인쇄한 PDF 40건 | fields | 여덟 형식, 두 단으로 놓인 쌍 | `scripts/count_documents.py`. 배턴이 건너간 뒤의 쌍도 센다 |
| 서류의 세계: `SyntheticData/nn` SD-NN 12가지 | 아직 없다 | 숨은 시트, 덧방, 못 읽는 도장, 번호가 비슷한 미끼 | 앱에 먹인 적이 없다. 만든 파일을 되읽는 `selfcheck.py`만 있다 |

- **뽑기와 검색을 따로 재면 그 사이의 고장이 안 보인다.** 어느 쪽이 약한지 가르려고 검색은 정답 기록으로 채우고 묻는다. 둘을 잇는 것이 부모의 `one-world`다. 처음 이어 돌리자 값은 1,738개 중 1,737개가 맞는데 질문 여덟 개가 틀렸다. 주문이 제 쿠폰을 몰랐다. 그래서 이제 값과 함께 연결도 센다.
- **시험 19개(`nn_relay_scenarios.rs`)는 자식 시나리오로 세지 않는다.** 진짜 저장소를 쓰지만 모델과 앱의 명령을 지나지 않는다. 지키는 데 쓴다.
- 자료 폴더는 늘 비우고 시작한다. 앱은 앞 쪽에서 본 유형과 셀렉터를 기억해 다음 쪽에 쓴다.
- 고르는 데는 개발용 가게만 쓴다. `test`로 나눈 가게와 봉인 씨앗은 판정까지 열지 않는다.

## 4. 맡은 마디

| 부모의 마디 | 갈래 · 단계 | 세계에서 되살리는 곳 |
|---|---|---|
| `one-world.2` | pages · 행 나누기 | 이어진 가게의 세계 |
| `one-world.4` | fields · 저장과 색인 | 이어진 가게의 세계. 뽑아 저장한 기록을 정답 기록과 견주고, 화면이 이어 준 두 기록이 이어졌는지 센다 |
| `one-world.5` | search · 후보 모으기 | 이어진 가게의 세계를 뽑은 기록으로 채운다 |
| `one-world.6` | search · 건너가기 | 위와 같다. 연결로만 닿는 정답을 따로 센다 |
| `one-world.7` | search · 순위 합치기 | 위와 같다. 첫 줄이 정답인 질문을 센다 |
| `webmainbench.2` | pages · 줄로 바꾸기 | 글 쪽의 세계(아래). 본문이 입력칸이나 곁단에 든 쪽을 넣는다 |
| `webmainbench.3` | pages · 본문 고르기 | 글 쪽의 세계. 한 글이 형제 상자 여럿으로 나뉜 쪽, 댓글이 본문보다 긴 쪽 |
| `belebele.5` | search · 순위 합치기 | 이어진 가게의 세계에 이름도 번호도 없는 질문을 더한다 |
| `profanity-12.1` | pages · 행 나누기 | 쇼핑몰의 세계의 리뷰 목록 |
| `mind2web1-elements.1` | pages · 줄로 바꾸기 | 쇼핑몰의 세계. 단추와 입력칸이 제 이름과 함께 남는가 |
| `mind2web1-elements.2` | search · 질의 나누기 | 이어진 가게의 세계 |
| `mind2web1-elements.3` | search · 후보 모으기 | 아직 없다. 지금 세계는 기록을 찾는다. 다음에 누를 것을 묻는 질문을 더한다 |
| `mind2web1-elements.5` | search · 순위 합치기 | 위와 같다 |

**만들 것: 글 쪽의 세계.** 기사, 게시판, 상품 쪽이 메뉴, 관련 글, 광고, 댓글로 둘러싸인 세계다. 지금 있는 낱장들은 보조 모델이 본문을 표시한 것이라 정답을 세계가 계산하지 않는다. 한 사이트의 여러 쪽이 같은 틀을 나눠 쓰고, 본문의 자리를 생성기가 아는 세계로 만든다.

## 5. 실패를 받는 법

부모는 마디의 이름으로 바로 넘긴다: `python scripts/loop.py hand one-world.4 --why "어떤 실패인가"`. 아래는 갈래에서 갈래로 넘기는 명령이다. 바로 이어진 갈래끼리만 된다.

| 받는 갈래 | 넘기는 명령 |
|---|---|
| pages | `python scripts/loop.py hand logis-center.fields --to logis-center.pages --why "webmainbench.3: …"` |
| fields | `python scripts/loop.py hand logis-center.search --to logis-center.fields --why "one-world.4: …"` |
| search | `python scripts/loop.py hand logis-center.fields --to logis-center.search --why "one-world.6: …"` |

1. 넘어온 말에 벤치마크의 쪽이나 질문이 들어 있으면 받지 않는다. 종류로 다시 적어 달라고 한다.
2. 그 종류를 세계에 넣는다. 다른 가게, 다른 언어, 이름을 지운 화면에서도 되살아나야 한다.
3. 되살아나면 `python scripts/loop.py take logis-center.<갈래> --check "<기록에 남는 새 검사의 말>"`. 예전 기록에 이미 있던 말을 대지 않는다.
4. **원인이 아래이면 바로 넘긴다.** 여기서 비켜 가는 코드를 짜지 않는다.

| 원인 | 넘기는 명령 |
|---|---|
| 문서의 형식, 숨은 글, 글자의 자리 | `python scripts/loop.py hand logis-center.fields --to louis-vision.documents --why "…"` |
| 배정, 견주기, 기권의 계산 | `python scripts/loop.py hand logis-center.fields --to premium-discount.relative --why "…"` |
| 글이 벡터가 되는 자리(정밀도, 묶음, 접두어) | `python scripts/loop.py hand logis-center.search --to louis-vision.encode --why "…"` |

부모가 넘긴 실패를 다시 아래로 넘길 때는 `--about one-world.4`처럼 무엇 때문인지 잇는다. 실패는 지나온 자리로 되돌아가지 못한다.

5. 아래가 고쳐져 올라오면 이 저장소의 갈래에 "다시 재기"가 붙는다. 새로 돌린 기록이 있어야 다음 걸음으로 간다. 아래의 이득이 여기서도 이득인지는 재야 안다: 질문에서 언어의 몫을 더는 방법은 여기서 이득이 없었다.

## 6. 고친 것을 올리는 법

1. 아래 둘이 먼저 합쳐졌는지 본다. `Cargo.toml`의 고정 버전과 `.github/scripts/verify-pins.py`의 기대값을 함께 올린다. `premium-discount`의 버전은 `crates/logis-sds/Cargo.toml`과 `tools/cpu-embed-bench/Cargo.toml`에도 있다.
2. `[patch]`로 옆 폴더를 쓰는 설정은 커밋하지 않는다. 옆 폴더로 지은 프로그램의 점수는 고정한 버전의 점수가 아니다. 올리기 전에 **고정한 버전으로 지어** 한 번 더 잰다.
3. `python .github/scripts/verify-pins.py`가 통과해야 한다.
4. 바퀴를 닫으면 위 갈래에, 부모가 부탁한 고침이면 그 이어달리기에도 "다시 재기"가 붙는다([올리는 쪽지](https://github.com/Qntology/benchmark/blob/main/HARNESS.md#notes)). 부모는 **커밋된 버전으로 지은 프로그램**의 답만 받는다.
5. 푸시할 때마다 모든 플랫폼의 검증이 돈다. 문서만 바꾼 커밋에는 `[skip ci]`를 적는다.

나아지지 않았으면 되돌린다. 부모가 나빠졌다고 하면 이 저장소만 앞 버전으로 되돌린다.

## 7. 지킬 것

- 앱이 부르는 길을 고친다. 함수만 불러 잰 점수는 앱의 점수가 아니다(함수로는 170/176이던 행 나누기가 앱에서는 585/1,120이었다).
- 화면에 없는 필드는 비워 둔다. 지어낸 값은 틀린 값이다.
- 지갑 문구 보호 같은 보안 장치를 점수 때문에 약하게 하지 않는다.
- 평가 중에 앱이 모델을 스스로 내려받지 못하게 네트워크를 막고 돌린다.
- 벤치마크의 쪽과 그것으로 배운 가중치를 저장소에 넣지 않는다. 진짜 상표와 도메인을 합성 자료에 쓰지 않는다.

## 8. 지금 고칠 것 (2026-12-26)

| 곳 | 무엇이 문제인가 |
|---|---|
| pages · 본문 고르기 | 앱이 부르지 않는다. 이어지기 전에는 부모의 `webmainbench`가 이 저장소를 느끼지 못한다. `process_task`가 `pre_clean_html`로 `style`과 `hidden`을 지우기 **전의** HTML을 받아야 한다 |
| fields · 저장과 색인 | 화면이 이어 준 두 기록 309쌍 가운데 301쌍을 잇는다(고치기 전 234쌍). 남은 8쌍: 쿠폰과 이벤트 4쌍은 두 유형이 담는 칸(`event`) 하나를 함께 써서, 주문의 둘째 상품 4쌍은 대표 상품의 번호 하나만 남겨서 빠진다 |
| 잠재워 둔 버그 | 시험 38건이 `#[ignore = "BUG(…)"]`로 쉬고 있었다. 2026-12-26에 33건을 고쳐 깨웠다. 남은 다섯: 엔 기호 `¥`(일본과 중국이 같이 쓰므로 쪽의 언어를 함께 봐야 한다), 속성의 값 속 낱말을 속성으로 아는 것, `<body>`를 찾지 못해 쪽 전체를 내는 것, 열 이름의 일부만 같아도 필드로 아는 것, 설명 없는 품목 줄을 같은 줄로 보는 것. 앞의 넷은 모든 쪽의 글을 바꾸므로 세계 전체로 재며 고친다 |
| search · 질의 나누기 | 분석기(Stanza)가 답해 이해한 것 96가지 중 92(고치기 전 76). 남은 넷은 `spedizioni`, `zendingen` 같은 복수형을 모르는 것이었다. 사전에는 어간이 있는데 영어의 어미만 받았다. 이제 열두 언어의 어미를 받는다(`fusion.rs::ENDINGS`) |
| search · 순위 합치기 | 맨 앞에 정답이 오는 질문 136개 중 129. 남은 일곱 가운데 여섯은 다른 언어로 옮긴 상품 이름을 부르는 질문이다. 규칙으로는 이어지지 않아 증류의 일이다 |
| search · 건너가기 | 후보 모으기와 같은 수로 세어 연결이 끊겨도 보이지 않는다 |
| fields · 파일 읽기 뒤 | `louis-vision`이 넘긴 1,576쌍이 HTML로 옮긴 뒤 1,528쌍이 된다. 옮기는 코드는 이 저장소의 것이다 |
| 무역 서류 | fields의 단계로 잰다. 판독기는 화면에서 온 문서와 같은 `louis-vision`의 것이고 쪽마다 읽는다. 네 언어의 서류 28장에서 인쇄된 값 520개와 서로 가리키는 번호 40개가 모두 맞다. 고칠 때 보지 않은 열한 언어의 55장(`SyntheticData/trading/ml`)에서는 인쇄된 값 1,695개 중 1,547개가 제 필드에 있다(고치기 전 1,496). 그 55장에 없는 모양의 작은 서류 열네 장에서는 237개 중 220개다(177). 뒤의 두 수는 마지막 커밋보다 앞선 빌드로 재었고, 마지막 커밋으로 모두 다시 재는 일이 남았다. 품목마다 적힌 부피와 원산지 기준은 담을 칸이 없다(22개씩) |
| 사본 | 이중 중심화와 값의 근거 확인이 아래 프로젝트에도 있다. 이중 중심화는 빈 칸을 다르게 다룬다. 하나로 합친다 |
