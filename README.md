# 수능 영어 독해 문항 난이도 요인 분석 및 오답률 예측

ENG3510-01 인공지능을 위한 데이터분석 · 파이널 프로젝트 · 20240209 이예진 (1인 팀)

**결론:** 2020~2027학년도 수능·6·9월 모의평가 24회의 독해 672문항을 분석한 결과, 문항이 어려운지는 대부분 **문항 유형과 배점**으로 정해졌고, 지문의 길이·어휘·가독성·구문 특성은 유형을 안 뒤에는 예측을 거의 개선하지 못했다.

- **라이브 데모:** [수능 영어 지문 난이도 진단기](https://claude.ai/artifact/5VrhuWBPck8Nue1Ba2Ke2d) (소스: [`demo/`](demo/))
- **결과보고서:** 사이버캠퍼스 제출본 (PDF)
- **SKILL:** [`skills/csat-reading-feature-extractor/SKILL.md`](skills/csat-reading-feature-extractor/SKILL.md) (v1.1, v1 대비 변경점 `[v1.1]` 표시)
- **교사용 1쪽 가이드:** [`docs/teacher_guide.md`](docs/teacher_guide.md) · **AI 활용 기록:** [`docs/prompts.md`](docs/prompts.md)

## 핵심 결과

시험 하나를 통째로 빼고 학습해 그 시험을 맞히는 교차검증(24회)과, 2020~2026학년도로 학습해 2027학년도 3회를 맞힌 홀드아웃의 결과다. 로지스틱 회귀(분류)와 릿지 회귀(오답률).

| 특성 조합 | 고오답(TOP15) AUC · 교차검증 | 오답률 MAE(%p) · 교차검증 | AUC · 2027 | MAE(%p) · 2027 |
| --- | --- | --- | --- | --- |
| 기준 (평균만) | 0.490 | 8.98 | 0.500 | 11.62 |
| 텍스트만 (20개) | 0.865 | 8.95 | 0.892 | 11.50 |
| 유형 + 배점 | 0.954 | 7.82 | 0.989 | 9.81 |
| 유형 + 배점 + 텍스트 | 0.957 | 7.89 | 0.977 | 9.78 |
| 데모 모델 (구문 특성 제외 15개) | 0.958 | 7.82 | 0.979 | 9.90 |

- 같은 유형 안에서 텍스트 특성 20개와 오답률의 순위상관은 모두 |ρ| ≤ 0.11, 배점은 ρ = 0.21 ([`results/correlations.csv`](results/correlations.csv)).
- 텍스트만 쓴 모델의 분류 성능(0.865)은 어려운 유형의 지문이 원래 FRE가 낮은 데서 온다 ([`results/figures/fig7_type_confound.png`](results/figures/fig7_type_confound.png)).
- 평균 지문 길이는 2027학년도에 167.5단어로 가장 길었지만(학년도와 ρ = 0.41), 시험 난도에는 추세가 없었다 ([`results/trend_tests.csv`](results/trend_tests.csv)).

## 데이터

| 자료 | 규모 | 비고 |
| --- | --- | --- |
| 평가원 영어 문제지 PDF | 24회 (수능은 홀수형) | 저작권 때문에 저장소에 없음. [`docs/data_sources.md`](docs/data_sources.md)에서 내려받는 곳 안내 |
| 독해 문항 | 672문항 (18~45번), 서로 다른 지문 600개 | 지문 원문은 `data/private/`(git 제외), 특성값만 [`data/processed/item_features.csv`](data/processed/item_features.csv) |
| EBSi 오답률 TOP15 | 360행 (독해 356, 듣기 4) | 응시자 입력 기반 추정치, [`data/processed/wrong_rate_top15.csv`](data/processed/wrong_rate_top15.csv) |

EBSi는 시험마다 상위 15문항의 오답률만 공개한다. 그래서 **과제 A**(672문항이 TOP15에 드는지 분류)와 **과제 B**(TOP15 356문항의 오답률 회귀)로 나눴다.

## 저장소 구조

```
src/
  extract_pdf.py        2단 편집 PDF에서 18~45번 지문·발문·선택지·배점 추출
  features.py           SKILL v1.1 규칙의 특성 계산 (토큰·문장·음절, 어휘 빈도, spaCy 구문)
  build_dataset.py      특성 + EBSi 오답률 결합, 품질 로그
  model.py              기준·유형·텍스트·결합 모델, 교차검증·홀드아웃
  stats.py              보고서에 인용한 상관·추세·유형 내 표준화 실험
  figures.py            그림과 SHAP 중요도
  export_demo_model.py  데모용 계수·기출 분포·사전 내보내기
  unzip_kice.py         2020~2023 수능 zip 풀기 (cp949 파일명)
demo/                   웹 데모 (features.js = features.py의 1:1 이식)
tests/                  Python↔JS 일치, 데모↔scikit-learn 일치, pdfplumber 독립 대조
data/  results/  docs/  skills/
```

## 재현 방법

Python 3.13, Node 22에서 확인했다.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
# 평가원 게시판에서 24회 영어 문제지(PDF·zip)를 한 폴더에 내려받은 뒤
bash run_all.sh <그 폴더>
```

깨끗한 복사본에서 `run_all.sh`를 다시 돌려 `item_features.csv`, `model_comparison.csv`(마지막 자리 부동소수점 제외), SHAP 중요도, 데모 모델이 그대로 나오는 것을 확인했다.

## 검증

| 확인한 것 | 결과 | 스크립트 |
| --- | --- | --- |
| EBSi 오답률 vs 평가원 1등급 비율 (13회) | 스피어만 ρ = −0.96 | `src/figures.py` → `results/label_validation.csv` |
| 오답률 = 100 − 정답 선택 비율, 시험당 15행 | 360/360행 | `src/build_dataset.py` → 같은 로그 |
| PDF [3점] 표시 vs EBSi 배점 | 356/356 일치 | `src/build_dataset.py` → `data/processed/data_quality_log.csv` |
| 24회 × 28문항, 발문-유형 검사 | 672/672, 경고 0 | `src/extract_pdf.py` |
| pdfplumber 단별 추출과 6어절 창 대조 | 평균 95.5% | `tests/crosscheck_pdfplumber.py` |
| Python vs JavaScript 특성값 | 11,424개 값 불일치 0 | `tests/test_parity.py` |
| 데모 예측 vs scikit-learn | 672문항 최대 차 1e-13 | `tests/test_demo_model.py` |

## 한계

- 오답률은 EBSi 응시자 입력 기반 추정치이고 시험당 상위 15문항뿐이다.
- 추론 단계·추상성·선택지 매력도 같은 의미 수준 요인은 측정하지 않았다.
- 시험 전체의 난도는 모델에 없다. 24회라 추세 검정력이 약하다.

## AI 활용 고지

데이터 수집·추출·분석·데모 코드와 보고서 초안은 claude.ai의 Claude(Opus 5.5)와 대화하며 만들었다. 범위·형식 결정, 결과 해석의 확정, 교사 관점의 검토는 직접 했다. 자세한 기록은 [`docs/prompts.md`](docs/prompts.md).

## 저작권

수능·모의평가 문항의 저작권은 한국교육과정평가원에 있다. 이 저장소는 지문 원문을 담지 않으며, 문항별 특성값과 EBSi 공개 오답률 수치만 출처와 함께 담는다.
