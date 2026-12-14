# SD-NN 합성 데이터 · 다중 포맷 N:N + 현실 방해 요소

`logis-center 도메인별 합성 데이터 기획.pdf`(33쪽)의 4계층 절차적 합성 설계와
12대 N:N 시나리오(SD-NN-01 ~ SD-NN-12)를 **실제 파일로** 생성하는 suite.

기존 v1(`../commerce`, `../trading`)·v2(`../relational`) 과 같은 Python 생성기
관례를 따른다. 기획서가 설계한 `crates/logis-synth-nn` 의 Rust 스펙은
`ledger_graph.rs / emit_html.rs / emit_office_pdf.rs / emit_raster.rs /
manifest.jsonl v3.2` 데이터 계약 그대로 Python 으로 대응했다.

```
rng.py          SplitMix64 + XorShift64Star 서브스트림 격리 (§5.1 불변식 1)
ledger.py       체크디짓 발급기 · Tier-2 미끼 · 수기 정정 델타 · 보존식 (§5.1)
formats.py      7그룹 59종을 crates/logis-schema 에서 **라이브 파싱** (§2)
langpack.py     12개 언어 화면 어휘 + 무역코드형 SKU 미끼 (§3.1)
nnworld.py      공급망 진실 세계: 상류 무역 → 중류 보세 → 하류 커머스 (§3)
emit_html.py    커머스 DOM 5중 래퍼 + 파서 이중성 함정 (§3.1 / §5.2)
emit_office.py  .xlsx veryHidden · .docx 런쪼개짐/추적변경 · .hwpx · .hwp OLE2 (§3.2 / §5.3)
emit_pdf.py     6쪽 혼합 패킷 + MT707 (§3.2 / §5.3)
emit_raster.py  수기 정정 · 고무도장 · 이중 덧방 · 도어 스텐실 · 비가독 4사유 (§3.3)
emit_files.py   DocRecord → 디스크 바이트 디스패치
scenarios.py    SD-NN-01~12 파일 구성 · 기대값 (§4)
queries.py      정답을 세계에서 계산하는 12언어 N:N 질의 (§4)
oracle.py       manifest.jsonl v3.2 (§5.4)
generate.py     오케스트레이터
selfcheck.py    생성물을 되읽는 검증기
```

## 돌리기

```bat
py -3 generate.py --split both          & rem diag 3번들 + holdout 2번들
py -3 generate.py --split diag --bundles 1
py -3 generate.py --scenario SD-NN-08 --split diag
py -3 selfcheck.py --split diag         & rem 생성물 되읽기
py -3 selfcheck.py --split both --determinism   & rem 2회 재생성 해시 견짐
```

Python 3.14, `pyyaml` · `reportlab` · `pillow` · `numpy` · `pypdf` 가 있다.
`openpyxl` · `python-docx` 는 **쓰지 않는다** — veryHidden 시트와 `<w:del>` 런
쪼개짐처럼 바이트 레벨 조정이 필요하기 때문에 OOXML 을 직접 ZIP 으로 조립한다.

## 출력

```
out/<split>/
  manifest.jsonl        한 줄 = 한 bundle. sha256·기대세그먼트·decoy_assertions·hard_gates
  queries.yaml          12언어 N:N 질의 (relevant 는 원장에서 계산)
  records.yaml          원장 스냅숏 (보존식·미끼금지·스코프)
  REPORT.md             커버리지 · PP-06 실측
  input_yamls/<bundle>/<doc_id>.yaml   문서별 정답 + 주입 좌표
  commerce/<subcat>/<fmt>/...          하위 카테고리별 실제 파일
  trade/<group>/<CODE>/output/...
  logistics/<subcat>/<fmt>/...
  burst/...             SD-NN-10 250건
  analytic/events/...   SD-NN-12 원시 이벤트
```

시드는 기획서 고정값: `diag_seed=20260501`, `holdout_seed=20261126`
(bundle id 접두어 `ZH-`), `LOGIS_EVAL_NOW_MS=1796947200000`.

### out/ 는 커밋하지 않는다 (합성 데이터 = 재생성 가능한 로컬 산출물)

`out/` 은 의도적으로 추적하지 않는다. 리포 최상위 `.gitignore:168` 의 Next.js
템플릿 잔재 `out` 패턴이 이 디렉터리를 그대로 삼키기 때문에 `git status` 에
**나타나지 않는다** — 산출물이 없는 것이 아니다(`git check-ignore -v` 로 확인).

v1 `../commerce` · `../trading` 산출물이 커밋되어 있는 것과 일부 다른 점이다.
여기는 고정 시드 두 개로 **바이트 단위로 재현**되므로(§5.1 불변식 1,
`selfcheck.py --determinism` 이 그 증명으로 `PASS 421 · FAIL 1 · NEEDS-APP 6`
중 확정) 65MB 를 히스토리에 넣지 않는 쪽을 택했다. 필요하면 한 번의 실행으로
되돌아온다.

```bat
py -3 generate.py --split both    & rem diag 36 bundles · 1,242 문서 / holdout 24 bundles · 829 문서
```

채점 하네스에 연결할 때는 `out/diag/manifest.jsonl` 을 계획 원본으로 쓴다.
`../eval/make_plan.py` 는 로컬 절대경로를 박지 않고 리포지토리 루트 기준 상대
경로를 반환하도록 되어 있어 트리 위치 이동에 안전하다.

재현성에 영향을 주는 함정 하나: ZIP 컨테이너(docx·xlsx·hwpx) 의 로컬 헤더
`date_time` 기본값은 시스템 시각이다. `emit_office.py:ZIP_EPOCH` 를 1980-01-01
로 고정한 이유가 그것이고, `selfcheck.py` 의 `ZIP 헤더 시각 고정(재현 빌드)`
검사가 그 회귀를 잡는다.

## 세 가지 불변식 (직접 검증했다)

**1. 서브스트림 격리 (§5.1).** `(master_seed, bundle_id, doc_id, layer_tag)` 로
난수열을 갈라 진실 발급과 방해 요소 발급을 분리한다. 한 문서에 방해 요소 5종을
추가해도 하류 문서의 ISO 6346 컨테이너번호·발주번호는 **비트 단위로 같게**
나온다. `selfcheck --determinism` 이 이 성질을 2회 재생성 해시로 확인한다.

**2. Tier-2 미끼는 진짜 규격으로 발급한다.** 미끼 컨테이너 `OOLU…` 도 Mod-11
체크디짓을 통과하고, 니모닉은 2048단어 공식 표 + 유효 SHA-256 체크섬을 가진다
(체크섬이 깨진 니모닉은 `detect_seed_phrase_span` 의 조건 1~3 중 어느에도 걸리지
않아 함정이 성립하지 않는다). 단어표는 pinned 의존성
`premium-discount-identity@c5564f4/crates/premium-discount-identity/src/english.txt`
에서 읽어온다.

**3. 수량 보존식은 원장이 계산한다.** `인쇄 수량 == 손글씨 확정 + 격리 보류` 를
`HandwrittenOverride.__post_init__` 이 강제하고, 커머스 배정 합이 보류분을
뺀 가용 재고를 넘으면 `cross_check_conservation()` 이 실패시킨다. 예:
`100 = 98 + 2 · 커머스 배정 98`.

## 기획서와 실제 코드가 다른 곳 (실측)

생성 전에 `crates/` 를 직접 확인해 조사했다. 기획서는 특정 시점 감사 기록이라
**하나의 주장이 이미 해소되었다**.

| 기획서 §1 주장 | 라이브 실측 | 근거 |
|---|---|---|
| `prompts.rs` 33종, 26종 누락 (WR·LLC·CP·SOA·DN·CN·TI) | **58종** 보유, 차집합은 `TRACKING` 1건 | `prompts.rs:522-577` 에 LLC(540) CP(541) WR(554) SOA(574) DN(575) CN(576) TI(526) 전부 존재. 커밋 `20e88fbd feat(trade): implement 58-doc SSOT` 가 해소 |
| calamine 이 Hidden/VeryHidden 을 무차별 인입 | **그대로 유효** | `documents.rs:521` `sheet_names()` → `worksheet_range()` 에 `SheetVisible` 필터 없음 |
| `TRADE_CONDITION_CATEGORIES` v3 = 11 엔트리 | **그대로 유효** | `logic.rs` `[(&str,&str); 11]` |

그래서 PP-06 게이트는 기획서 수치(59 vs 33)가 아니라 **라이브 차집합**을
측정하도록 만들었다. `formats.py` 는 코드 목록을 복사하지 않고
`crates/logis-schema/src/logic.rs` 를 파싱한다 — 하드코딩하면 앱이 서식을
추가·삭제해도 합성 데이터와 게이트가 조용히 낙후되기 때문이다.

### 추가로 발견한 결함 (기획서에 없는 것)

`crates/logis-parsers/src/documents.rs:368` 의 `.hwp` 분기는 CFB 를 파싱하지
않고 raw 바이트에서 ASCII 런(`> 5`자) 만 모은다. HWP 본문 `HWPTAG_PARA_TEXT` 는
UTF-16LE 이라 문자 사이에 NUL 이 들어가 런이 계속 끊긴다. 즉 **HWP 본문 추출은
0자**다. 코드 주석의 "추출이 불안정할 수 있으므로 HWPX 변환을 권장" 은 실제보다
관명한 표현이다. 생성한 `.hwp` 는 OLE2/CFB 를 올바르게 담되(독립 리더로
라운드트립 확인), 매니페스트에는
`expected_extraction="hwp_binary_body_unrecoverable"` 로 등재해 둔다 — 이
문서를 인입했을 때 본문이Non-empty 로 나오면 그 자체가 회귀다.

`get_trade_doc_classification_prompt()`(v1 최후 폴백, `prompts.rs:107`) 는
여전히 28종만 하드코딩한다. 정상 경로는 아니다(SigLIP2 + `TRADE_GROUP_CODES`
동적). SD-NN-03 의 59종 커버리지는 이 폴백이 아니라 비전·프롬프트 동적 경로를
겨냥한다.

## 오프라인으로 잴 수 있는 것 / 앱이 필요한 것

`selfcheck.py` 는 전자만 PASS 로 처리하고 후자는 **NEEDS-APP 으로 분리**한다
(FAIL 로 속이거나 PASS 로 넘어가지 않는다).

- 잰다: 파일 실존·sha256, 수량 보존식, 미끼∩진실=∅, ISO6346 Mod-11,
  veryHidden 시트 실재 + calamine 순회 대상, 혼합 PDF 쪽별 추출 문자 수
  (이미지쪽 0자 확인), BIP-39 체크섬 유효, 59종·12시나리오·12언어 커버리지,
  2회 재생성 해시 일치
- 앱 필요: `GATE_MODE_CASE_CONTAMINATION_ZERO`(`modeOfType`),
  `GATE_VERY_HIDDEN_SHEET_LEAK_ZERO`(실 병합), `GATE_CROSS_ROW_FALSE_POSITIVE_ZERO`,
  `GATE_DECOY_JOIN_CONTAMINATION_ZERO`(`NmLotGraph`),
  `GATE_OUTBOUND_FORBIDDEN_ECHO_ZERO`(`check_trade_outbound_clean`),
  `GATE_LOCAL_WASM_DIGEST_PARITY`(Cloudflare WASM)

앱 경로는 기존 하네스를 쓴다: `../eval/make_plan.py` 에 split 를 확장해
`out/diag/manifest.jsonl` 의 경 계획을 세운 뒤 `run_eval.bat` 으로 돌린다.
`apps/core/tests/it/synthetic_eval.rs` 의 `process_task` / `ai_search_complex`
경로가 그대로 유효하다.

## 기존 데이터와의 관계

`out/` 는 v1·v2 산출물을 **건드리지 않는다**. 같은 쇼핑몰·문서 번호를 재사용하지
않고 독자 번들 id(`SD-NN-*`, `ZH-*`) 를 쓴다. v2 `../relational` 의 N:N 질의
틀(C1~C10 · R1~R7 · A1~A6) 과 이 suite 의 SD-NN 시나리오는 목적이 다르다 —
v2 는 파이프라인의 관계 탐색 정확도를, SD-NN 은 **방해 요소가 섞인 실문서 형태
입력에서의 거짓 병합·오추출**을 겨냥한다.

## 합성 데이터 한계

합성 데이터는 내가 만든 것이라 숫자는 개선 전후 비교·회귀 검사로만 쓴다.
절댓값을 제품 성능으로 말하지 않는다. 특히 59종 서식별 추출 정확도는
`prompts.rs`·`bias.json` 에 동시에 맞춘 데이터이므로, 실고객 문서 분포의
대리 지표로 쓰지 않는다.
