# Longform 합성 HTML 스위트

`logis-center`의 전처리·분류·컨텍스트 축소 경로를 큰 HTML 문서로 스트레스 테스트하기 위한 자체 완결형 합성 데이터입니다. 기존 `SyntheticData/commerce`, `trading`, `relational`, `nn`, `eval` 산출물과는 분리되어 있으며, 앱 코드도 수정하지 않습니다.

## 목적과 토큰 기준

- 모든 HTML은 Qwen3 토크나이저로 **원문 HTML 80,000 토큰 이상**, **본문 가시 텍스트 50,000 토큰 이상**을 만족해야 합니다.
- 생성기는 여유분을 두고 원문 HTML **84,000 토큰**을 목표로 `core.grow_html`로 블록을 채웁니다. 실제 값은 목표를 넘는 지점에서 멈추므로 페이지마다 조금씩 다릅니다.
- 토크나이저는 저장소 루트 기준 `apps/desktop/models/Qwen3-0.6B-Instruct-gguf/tokenizer.json`이며, 현재 작업 디렉터리와 무관하게 저장소 루트에서 찾습니다.
- 토큰 수는 `tokenizers.Tokenizer.from_file(...).encode(text, add_special_tokens=False).ids` 길이로 셉니다. 가시 텍스트는 `script/style/noscript/iframe/svg/head/title/template` 내용을 제거하고 나머지 텍스트 노드의 엔티티를 디코딩한 뒤 공백을 접어 만든 근사치입니다.
- 80k/50k를 넘는 큰 페이지는 앞쪽의 긴 필러·메뉴·KPI·추천·함정 표를 버리고도 꼬리의 정답 블록이 남는지, 그리고 컨텍스트 예산 안에 정답이 들어오는지를 확인하기 위한 것입니다.

## 전체 구성 (full 프로필: 78장)

| 도메인 | 페이지 수 | 구성 | 페이지 종류(layout/page_kind) |
|---|---:|---|---|
| `commerce` | 36 | 운영사 2곳(`haneul`, `northstar`) × 쇼핑몰 4곳 × 카테고리 3개 × 3종 | `dashboard` 12, `list` 12, `detail` 12 |
| `trade` | 18 | 운영사/레인 3곳 × 문서 코드 6개 | `document` 18 |
| `logistics` | 12 | 운영사 2곳 × 카테고리 2개 × 3종 | `dashboard` 4, `list` 4, `detail` 4 |
| `content` | 12 | 발행사 2곳 × 카테고리 3개 × 2종 | `hub` 6, `article` 6 |
| **합계** | **78** | | `dashboard` 16, `list` 16, `detail` 16, `document` 18, `hub` 6, `article` 6 |

### `commerce` (36장)

- 운영사: `haneul`(ko), `northstar`(en).
- 쇼핑몰: `haneul-market`, `haneul-outlet`, `northstar-supply`, `northstar-home` (모두 `.test` 호스트).
- 쇼핑몰마다 카테고리 3개, 쇼핑몰·카테고리 조합 12개가 각각 `dashboard`/`list`/`detail` 3장을 가집니다. 실제 등장하는 카테고리 이름은 9개입니다.
- 6개 페이지 유형(`order`, `goods`, `tracking`, `review`, `coupon`, `event`)이 각각 6장씩(2개 카테고리 조합 × 3종) 등장합니다.
- 6개 테마(`admin_table`, `admin_cards`, `storefront_cards`, `mobile_dl`, `sections`, `role_grid`)가 각각 6장씩 등장하며, 한 카테고리의 3장은 같은 유형·테마를 유지합니다.
- URL은 `https://<host>/admin/<page_type>/<category>/<dashboard|list|detail>` 또는 상점형 쇼핑몰의 `/store/...` 경로를 사용합니다.

### `trade` (18장)

- 운영사/레인: `haneul`(KR–JP), `northstar`(US–DE), `meridian`(SG–AE).
- 문서 코드: `CI`, `PL`, `BL`, `PO`, `CO`, `LC`. 운영사마다 6개 코드를 모두 생성합니다.
- 각 문서는 HTML이며 28–34개 라인 아이템, 당사자, 항구, 날짜, 조건, 소계·운임·보험·세금·총액, 관련 URL을 포함합니다. 문서 코드별로 레이아웃과 테마가 다릅니다.
- `layout`/`page_kind`는 `document`, `page_type`/`category`는 문서 코드, `pipeline_mode`는 `shipping`, `pipeline_supported`는 `True`입니다.

### `logistics` (12장)

- 운영사: `haneul-logistics`(ko), `northstar-logistics`(en).
- 카테고리: `inbound`(`page_type: tracking`), `inventory`(`page_type: goods`).
- 각 운영사·카테고리 조합에 `dashboard`/`list`/`detail` 3장. 4개 운영사·카테고리 조합이 서로 다른 테마 4종을 사용합니다.
- URL 계약: `https://<host>/inbound/tracking/<dashboard|list|detail>`, `https://<host>/inventory/goods/<dashboard|list|detail>`. 무역 문서의 `related_urls`가 가리키는 `/inbound/tracking/list` 경로가 실제 생성 페이지와 일치합니다.
- `pipeline_mode`는 `commerce`, `pipeline_supported`는 `True`입니다.

### `content` (12장)

- 발행사: `haneul-academy`(ko), `northstar-journal`(en).
- 카테고리: `customs-guide`, `warehouse-sop`, `product-manual`.
- 각 발행사·카테고리 조합에 `hub` 1장, `article` 1장. `page_type`은 `article`, `pipeline_mode`는 `content`, `pipeline_supported`는 `False`입니다.
- `article` 정답은 `<article id="article-main">` 안에 제목·부제·작성자·발행일·섹션 제목·`must_include`가 들어가고, `must_exclude` 문구는 기사 밖(사이드바·댓글·뉴스레터·광고·쿠키 배너 등)에만 나타납니다.
- `hub` 정답은 `<section id="article-list">` 안의 기사 목록(`title`, `url`, `summary`)입니다.

## 정답 배치와 앱 컨텍스트 한계

- 모든 페이지에서 정답 블록은 **마지막 주요 블록**이며, 뒤에는 짧은 푸터만 이어집니다. 앞쪽에는 핸드북·정책·FAQ·리서치 노트·KPI·필터·추천·보관/함정 표·숨김 행·수정 입력값·법률 조항 같은 방해 요소가 먼저 배치됩니다.
- 정답 블록 마커는 선언된 `tail_window_tokens` 안에 들어야 하며 검증기가 이를 확인합니다. `list`/`dashboard`/무역 문서는 12,000, `detail`/`article`은 65,000을 선언합니다.
- 현재 앱의 `LogisModel::truncate_pug_context`는 목록 페이지에 9,000 토큰, 상세 페이지에 60,000 토큰 컨텍스트를 사용하고 호출부에서 2,000 토큰 여유를 두므로 실질 목표는 각각 약 7,000/58,000 PUG 토큰입니다. `truncate_pug_by_tokens`는 꼬리를 남기고 위를 버리며 표 같은 구조 블록을 유지하려 합니다.
- 실제 생성 결과에서 정답 마커부터 페이지 끝까지의 토큰 수 최댓값은 `dashboard` 2,116, `list` 2,114, `detail` 502, `document` 6,130, `article` 2,922, `hub` 1,656이므로 7k/58k 실질 창 안에 충분히 들어옵니다.
- `list_census::run`은 점수가 높은 구조 그룹을 최대 12개만 유지하므로 각 페이지에는 정답 목록/상세 블록이 하나만 지배적으로 보이도록 설계했습니다.
- 대시보드는 별도의 1차 페이지 유형이 아니라 목록형 페이지입니다. `layout: dashboard`이면서 `items`를 노출하고, 지배적인 기본 표가 꼬리에 있습니다.
- `content` 도메인은 `process_task`가 아직 계획된 `main_html` 경로를 호출하지 않으므로 `pipeline_supported: False`로 표시하고 `plans/app_plan.jsonl`에서 제외합니다. 순수 전처리 함수와 향후 본문 경로를 연습하기 위한 데이터입니다.

## 산출물 구조

`SyntheticData/longform/out/` 아래에 생성됩니다. 저장소 루트 `.gitignore`의 `out` 규칙에 따라 Git 추적 대상이 아닙니다.

```text
out/
  output_html/<page_id>.html     생성된 HTML 78개
  input_yamls/<page_id>.yaml     페이지별 정답 YAML 78개
  manifest.yaml                  프로필, 페이지 수, 경로, 해시, 토큰 수, meta
  site_map.yaml                  domain → operator → site → category → page_kind → {url, page_type, layout}
  plans/app_plan.jsonl           pipeline_supported: true인 66장의 평가 계획(commerce 36 + trade 18 + logistics 12)
  REPORT.md                      도메인·페이지 종류·레이아웃별 개수와 토큰 통계
```

- `plans/app_plan.jsonl`의 각 줄은 `{"id", "kind": "html", "url", "mode", "path"}` 형식이며 `path`는 출력 디렉터리 기준 절대 경로(POSIX 구분자)입니다. 출력 위치를 바꾸면 `path`도 바뀝니다.
- `manifest.yaml`에는 `html_sha256`, `truth_sha256`, `html_tokens`, `visible_tokens`, `html_bytes`와 `meta`가 들어갑니다.
- 총 출력 파일은 HTML 78 + YAML 78 + `manifest.yaml` + `site_map.yaml` + `REPORT.md` + `plans/app_plan.jsonl` = **160개**입니다.

## 실제 full 실행 결과

명령은 `SyntheticData/longform` 디렉터리에서 실행했습니다.

```powershell
python generate.py --profile full --out out
python validate.py --root out --profile full
python generate.py --profile full --out out --check
```

검증 결과: **PASS — 78 pages** (`commerce` 36, `trade` 18, `logistics` 12, `content` 12).

| 도메인 | 페이지 | raw HTML min / median / max | visible min / median / max |
|---|---:|---:|---:|
| `commerce` | 36 | 84,023 / 84,546 / 85,157 | 69,056 / 72,299 / 76,356 |
| `trade` | 18 | 84,043 / 84,816.5 / 85,259 | 62,247 / 62,916.5 / 63,375 |
| `logistics` | 12 | 84,172 / 84,709.5 / 85,280 | 62,550 / 66,184 / 69,748 |
| `content` | 12 | 84,127 / 84,673.5 / 85,319 | 59,949 / 64,190 / 68,164 |
| **전체** | **78** | **84,023 / 84,642 / 85,319** | **59,949 / 69,054.5 / 76,356** |

- 페이지 종류/layout별: `dashboard` 16, `list` 16, `detail` 16, `document` 18, `hub` 6, `article` 6.
- 평가 계획(`app_plan.jsonl`): 66줄(`pipeline_supported: true`), `content` 12장은 제외.
- 결정성 검사: `generate.py --check`가 임시 디렉터리에 다시 생성해 비교했으며 **160개 출력 파일이 바이트 동일**했습니다. `app_plan.jsonl`은 절대 경로가 출력 루트에 따라 달라지므로 비교 시 임시 루트 경로를 기존 `out` 루트로 정규화합니다.
- 전체 Python 파일 `python -m py_compile` 통과, `python core.py --selftest` 통과.
- Smoke 프로필(11장: commerce 3, trade 3, logistics 3, content 2)도 생성·검증·결정성 검사를 통과했습니다.

## 다시 생성·검증하는 법

`SyntheticData/longform`에서 실행합니다.

```powershell
# smoke (임시 디렉터리 권장; 저장소 안에 둘 거면 out/ 아래에만)
python generate.py --profile smoke --out C:\Users\HP\AppData\Local\Temp\opencode\longform-smoke
python validate.py --root C:\Users\HP\AppData\Local\Temp\opencode\longform-smoke --profile smoke

# full
python generate.py --profile full --out out
python validate.py --root out --profile full

# 저장된 out과의 결정성 확인 (기존 out을 덮어쓰지 않음)
python generate.py --profile full --out out --check

# 도메인 부분 실행 예시
python generate.py --profile smoke --out <dir> --domains commerce
python validate.py --root <dir> --profile smoke --domains commerce

# 문법 검사와 코어 셀프테스트
python -m py_compile core.py sites.py generate.py validate.py domains\commerce.py domains\trade.py domains\logistics.py domains\content.py domains\__init__.py
python core.py --selftest
```

`generate.py`와 `validate.py`는 Python 3.14, PyYAML, `tokenizers`만 사용하며 네트워크나 패키지 설치가 필요 없습니다. 생성은 결정적(`StableRNG`, SHA-256/SplitMix64)이라 같은 저장소와 프로필에서는 HTML·YAML·매니페스트·사이트맵·계획·리포트가 바이트 단위로 같습니다. 단, `app_plan.jsonl`의 절대 `path`는 `--out` 위치에 따라 달라집니다.

## 알려진 한계와 주의사항

- 이 데이터는 **회귀·스트레스 테스트용 합성 데이터**입니다. 실제 상거래·무역·물류·콘텐츠 페이지의 다양성을 대표하지 않으며, 여기서 얻은 수치를 제품 품질 추정치로 해석하면 안 됩니다.
- 모든 회사·상점·은행·운송사·사람·상품 이름과 호스트는 가상이며 `.test` 예약 TLD만 사용합니다. 실제 상표나 금융기관 이름을 쓰지 않습니다.
- 실제 앱의 추출·분류·요약 성능은 이 스위트를 `apps/core` 파이프라인에 넣고 별도로 평가해야 합니다. `plans/app_plan.jsonl`은 기존 `SyntheticData/eval/make_plan.py` 및 `apps/core/tests/it/synthetic_eval.rs`가 소비하는 형식과 호환됩니다.
- `content` 도메인은 현재 `process_task`의 `main_html` 경로가 연결되지 않아 평가 계획에서 빠져 있으며, `pipeline_supported: false`로 명시되어 있습니다.
- 페이지 구조와 필러 문장은 템플릿 기반이라 실제 문서의 문체·레이아웃 변주보다 좁습니다. 토큰 수는 토크나이저 버전과 파일 내용에 따라 달라질 수 있으므로 토크나이저 파일을 바꾸면 `out`을 다시 생성하고 검증해야 합니다.
