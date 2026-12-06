# 데이터 출처와 이용

| 자료 | 출처 | 수집일 | 저장소에 포함 |
| --- | --- | --- | --- |
| 수능 영어 문제지 PDF (2020~2027학년도, 홀수형) | 한국교육과정평가원 [대학수학능력시험 기출문제](https://www.suneung.re.kr/boardCnts/list.do?boardID=1500234&m=0403&s=suneung) | 2026-12-04 | 아니오 (저작권: 평가원) |
| 6월·9월 모의평가 영어 문제지 PDF | 한국교육과정평가원 [수능 모의평가 기출문제](https://www.suneung.re.kr/boardCnts/list.do?boardID=1500236&m=0403&s=suneung) | 2026-12-04 | 아니오 |
| 문항별 오답률 TOP15 | EBSi [역대 등급컷/오답률](https://www.ebsi.co.kr/ebs/xip/xipa/retrievePastGrdCutWrongAnswerRate.ebs?tab=1) (영어, 고3, 6·9·11월; 2020년은 12월 수능) | 2026-12-04 | 예: `data/raw/ebsi_wrong_rate_top15_raw.txt`, `data/processed/wrong_rate_top15.csv` |
| 영어 1등급 비율 (라벨 타당성 검증용) | 아래 표 | 2026-12-04 | 예: `results/label_validation.csv` |
| 어휘 빈도 | wordfreq 3.1.1, 영어 상위 6만 단어 Zipf 값 (고정본) | – | 예: `data/lexicon/zipf_en_top60k.tsv` |
| 음절 수 | CMU Pronouncing Dictionary (cmudict 1.1.3) + 프로젝트 보정 68단어 | – | 예: `data/lexicon/` |

- EBSi 오답률은 수험생이 입력한 가채점 답을 바탕으로 한 **추정치**이며, 시험마다 상위 15문항만 공개된다. 평가원은 문항별 오답률을 공개하지 않는다.
- EBSi 연도는 시행 연도다. `academic_year` = 시행 연도 + 1 (2026년 11월 수능 = 2027학년도). 2020년 수능은 12월 3일 시행이라 EBSi에서 12월로 표시된다. 2022년 9월 모평은 EBSi 선택 목록에 '08'로 표시된다.
- 지문 원문은 평가원 저작물이므로 저장소와 데모에 넣지 않았다. 재현하려면 위 게시판에서 PDF를 직접 내려받는다. `data/private/`는 `.gitignore`로 제외된다.

## 영어 1등급 비율 (평가원 채점 결과, 보도 기준)

| 시험 | 1등급 비율 | 출처 |
| --- | --- | --- |
| 2020~2026학년도 수능 | 7.43 · 12.66 · 6.25 · 7.83 · 4.71 · 6.22 · 3.11% | [뉴시스 2025-12-04](https://www.newsis.com/view/NISX20251204_0003428579) |
| 2026학년도 6월 · 9월 모평 | 19.10% · 4.50% | [SBS Biz 2026-09-28](https://biz.sbs.co.kr/amp/article/20000337009) |
| 2027학년도 6월 모평 | 4.13% | [머니투데이 2026-06-30](https://www.mt.co.kr/article/2026063011132019539) |
| 2027학년도 9월 모평 | 15.54% | [세계일보 2026-09-28](https://www.segye.com/newsView/20260928514590) |
| 2023학년도 9월 모평 | 15.97% | [세계일보 2026-09-28](https://www.segye.com/newsView/20260928514590) |
| 2025학년도 6월 모평 | 1.47% | [뉴시스 2026-06-30](https://mobile.newsis.com/view/NISX20260630_0003689066) |

2027학년도 수능의 공식 결과는 2026-12-11 성적 통지 이후 발표된다(분석 시점에 미발표).
