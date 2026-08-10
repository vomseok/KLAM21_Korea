# PROVENANCE — KLAM21-K 논문 근본자료 고정 문서

> 목적: 논문(KOSAE, *KLAM21-K*)의 **모델·입력자료·계수 정본이 무엇인지 한 곳에
> 못박아**, 다시는 근본자료가 헷갈리지 않도록 한다. 모델·데이터·α 중 하나라도
> 바뀌면 반드시 (1) 버전 태그를 올리고 (2) 이 문서와 CHANGELOG를 갱신한다.

최종 갱신: 2026-08-09

---

## 1. 정본(authoritative source)

| 항목 | 정본 |
|---|---|
| 저장소 | **github.com/vomseok/KLAM21_Korea** (이 저장소가 유일한 정본) |
| 모델 버전 | **v5.1.0** (태그). 기반 α체계 = v4.0.0 |
| 코어 | `klam21_korea/core/klam21_model.py` (v5.1: 비물리 임시장치 3개 제거 + τ_ent 폐쇄 옵션) |
| 계수(α) | `klam21_korea/core/constants.py` → `KoreaSeasonalParams` |
| 토지이용 a·매핑 | `klam21_korea/core/landcover_mapping.py` |
| 논문 수치 재현 | `reproduction/run_yeoju_paired.py` (res=90 m, hours=8, τ_ent=0.30 h) |

## 2. 모델 계수 (검증됨: `tests/test_v4_verification.py`)

- α(계절 열손실 조정, 수원 ASOS 119 vs 프랑크푸르트 DWD 01420, 1991–2020, Brunt 식):
  **봄 1.00 · 여름 0.73 · 가을 0.95 · 겨울 1.08**. Pmax = α × 30 W/m².
- 물리상수: g 9.81, cp 1005, H₀ 10 m, ΔT₀ 3 K, T₀ 288 K, ⟨f⟩ 1/3, β 5/12, κ 0.4, q 0.5.
- 토지이용 a: open 1.00 / farmland 0.80 / forest 0.56 / suburban 0.45 / residential 0.28 /
  dense 0.05 / sealed 0.10 / water 0.00 / **논 담수 0.17 · 비담수 0.83** / apartment 0.15 /
  wetland 0.10. (담수논 근거: Kim, Choi and Lee, 2010)

## 3. 입력자료 (논문 재현에 사용한 정확한 파일·출처)

| 자료 | 파일 | CRS/해상도 | 출처 |
|---|---|---|---|
| 지형 DEM | 국가 DEM (ArcInfo Grid `dem_utmk`, 전국 30 m) | EPSG:5179(UTM-K) → 5186 재투영 | 국토지리정보원(NGII) |
| 토지피복 | `여주_토지피복_중분류_5m.tif` (중분류 5 m) | EPSG:5186 | 환경부 환경공간정보서비스(EGIS) |
| 여주 도메인 | X 233,130–277,770 / Y 502,980–544,800 (EPSG:5186) | 44.64 × 41.82 km | — |

- 코드 250(기타재배지)→farmland(0.80), 도메인 모서리 미분류(nodata)는 최근접 유효분류로
  채우고 통계는 유효셀만 사용(재현 스크립트가 자동 처리).

## 4. 논문 핵심 수치 (정정 Table 9 — v5.1 재현, τ_ent=0.30 h)

| 계절 | Pmax(W/m²) | H_DE(m) | H_KR(m) | ΔH(%) | Δv(%) |
|---|---|---|---|---|---|
| 봄 | 30.0 | 15.14 | 15.20 | +0.4 | +0.2 |
| 여름 | 21.9 | 15.14 | 11.34 | −25.1 | −11.0 |
| 가을 | 28.5 | 15.14 | 14.70 | −2.9 | −1.5 |
| 겨울 | 32.4 | 15.14 | 15.98 | +5.5 | +2.6 |

- 대조 설계: 8회 전부 수치·지형 동일 고정, DE↔KR 차이는 **Pmax(=α·30)와 논 a값**뿐.
  DE는 논을 독일 일반 농경지(0.80)로, KR은 담수 0.17/비담수 0.83으로 처리 → **담수논 효과가
  ΔH에 드러남**(여름 −25.1%는 α만의 스케일링 −18.9%를 −6.2%p 상회).
- v = 냉기층 층평균 풍속. 절대 H는 τ_ent 폐쇄로 현실적 크기 유지.

## 5. ⚠️ 폐기본 — 논문에 사용 금지

아래 로컬 폴더들은 구버전·GUI 시제품으로, **논문의 모델이 아님**. 혼동 방지를 위해 사용 금지:

- `Downloads/KLAM21_Korea_Final`, `Downloads/klam21_korea_pro`, `Downloads/klam21_korea_pro (1)`
- `Downloads/klam21_korea_v3.4.0`, `Downloads/KLAM21_Korea_github_v3.5.0`, `Downloads/klam21_gui_v5`

정본은 오직 이 저장소(github.com/vomseok/KLAM21_Korea, 태그 v5.1.0)다.

## 6. 재현 방법

```bash
python reproduction/run_yeoju_paired.py \
    --dem <dem_utmk 폴더 또는 dem_5186.tif> \
    --landcover 여주_토지피복_중분류_5m.tif \
    --res 90 --hours 8 --tau-ent 0.30 --out results
# 순수 충실 코어(엔트레인먼트 없음, 원 KLAM_21 Eq.1)로 보려면: --tau-ent 0
```

## 7. 변경 이력 요약
- v4.0.0 : α 실측 재계산(KMA/DWD 360개월), 환경부 중분류 토지피복 연계.
- v5.1.0 : 코어에서 비물리 임시장치 3개(P 고도계수·H 300 m 절단·고지대 E 감쇠) 제거,
  단일층 폐쇄 τ_ent 옵션 추가. 여주 대응비교 재현 스크립트·정정 Table 9 추가.
  (상세: CHANGELOG.md)
