# Reproduction — Yeoju Basin paired comparison (KLAM21-K v5.1)

논문(KOSAE)의 정정 Table 9와 Fig. 6/7을 재현한다. 정본·데이터 출처는 최상위
`PROVENANCE.md` 참조.

## 실행
```bash
python reproduction/run_yeoju_paired.py \
    --dem <국가 DEM: dem_utmk(ArcInfo Grid) 또는 dem_5186.tif> \
    --landcover 여주_토지피복_중분류_5m.tif \
    --res 90 --hours 8 --tau-ent 0.30 --out results
```
- `--tau-ent 0` : 순수 충실 코어(엔트레인먼트 없음). 폐쇄 분지에서 절대 H가 커짐(≈120 m)
  — 상대변화 ΔH는 τ_ent와 무관하게 유지됨을 확인용.
- 의존성: numpy, rasterio, scipy (shapefile 입력 시 geopandas).

## 산출물
- `results/table9.md`, `results/paired_results.json`
- `results/Fig6_corrected.png` (여름 냉기장 6패널: H DE/KR, ΔH, v DE/KR, Δv)
- `results/Fig7_corrected.png` (a계수·토지피복·P플럭스·지형)

## 기대값 (정정 Table 9, τ_ent=0.30 h)
| Season | Pmax | H_DE | H_KR | ΔH% | Δv% |
|---|---|---|---|---|---|
| Spring | 30.0 | 15.14 | 15.20 | +0.4 | +0.2 |
| Summer | 21.9 | 15.14 | 11.34 | -25.1 | -11.0 |
| Autumn | 28.5 | 15.14 | 14.70 | -2.9 | -1.5 |
| Winter | 32.4 | 15.14 | 15.98 | +5.5 | +2.6 |
