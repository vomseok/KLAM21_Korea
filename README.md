# KLAM21-K: Korean Cold Air Drainage Model

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-4.0.0-orange.svg)](CHANGELOG.md)
[![QGIS 3.16+](https://img.shields.io/badge/QGIS-3.16+-brightgreen.svg)](https://qgis.org/)

**?�일 기상�?DWD) KLAM_21 ?�기�?배출 모델???�국???�응 버전**

KLAM21-K???�일 KLAM_21(Kaltluft-Abfluss-Modell)???�국??몬순 기후 조건??맞게 조정???�기�??��??�이??모델?�니?? KMA/DWD 30??기후?�년�?1991-2020)??기반??계절�?복사?�각 조정계수�??�용?�여, ?�국 조건?�서???�간 ?�기류�? ?��??�게 모의?�니??

## 주요 ?�징

- **?�측 기반 계절�?조정**: KMA ASOS 119(?�원)�?DWD 01420(?�랑?�푸르트) 360개월 ?�전 기후?�년값으�??�출??α계수
- **?�경부 ?��??�복지???�계**: 중분�?22�???�� ??KLAM21-K ?��??�용 ?�래???�동 변??- **?�국 ?�유 ?��??�용**: ???�수�?비담?�기), ?�파???��? ??고유 매개변???�함
- **QGIS ?�러그인**: GUI 기반 ?��??�이???�행 �?결과 ?�각??
## 계절�?조정계수 (α)

| 계절 | α | Pmax (W/m²) | 물리???��? |
|------|-----|-------------|-----------|
| �?(3-5?? | 1.00 | 30.0 | ?????�등 조건 |
| ?�름 (6-8?? | 0.73 | 21.9 | 몬순 ?�도???�한 ?�각 ?�제 |
| 가??(9-11?? | 0.95 | 28.5 | ?�여 ?�증기에 ?�한 ?�한 ?�제 |
| 겨울 (12-2?? | 1.08 | 32.4 | ?�베리아 건조???�한 ?�각 강화 |

> α = L*_Korea / L*_Germany (???�파복사 ?�실 비율)
> Brunt (1932) ?? εa = 0.52 + 0.065?�e

## ?�치

### Python ?�키지

```bash
git clone https://github.com/vomseok/KLAM21-K.git
cd KLAM21-K
pip install -e .
```

### QGIS ?�러그인

1. [Releases](https://github.com/vomseok/KLAM21-K/releases)?�서 최신 ZIP ?�운로드
2. QGIS ???�러그인 ??ZIP?�서 ?�치
3. QGIS ?�시??
## 빠른 ?�작

```python
from klam21_korea.core import get_korean_params, map_landcover_to_klam
import numpy as np

# 1. 계절�?매개변???�정
params = get_korean_params('summer')
print(f"?�름 α = {params.alpha}, Pmax = {params.Pmax} W/m²")
# ?�름 α = 0.73, Pmax = 21.9 W/m²

# 2. ?��??�복지????KLAM ?��??�용 변??landcover = np.array([[210, 310], [110, 710]])  # ?? ?�림, 주거, ?�역
klam_classes = map_landcover_to_klam(landcover, month=7)

# 3. 공간 ?�손?�률 계산
from klam21_korea.core import get_heat_loss_array
P = get_heat_loss_array(klam_classes, Pmax=params.Pmax)
print(P)
# [[ 3.7 12.3]    ?????�수�?: 0.17×21.9, ?�림: 0.56×21.9
#  [ 6.1  0.0]]   ??주거: 0.28×21.9, ?�역: 0.00
```

## ?�이??출처

| ?�이??| 출처 | 기간 | ?�근 |
|--------|------|------|------|
| ?�국 기상 | KMA ASOS 119 (?�원) | 1991-2020 | [data.kma.go.kr](https://data.kma.go.kr) |
| ?�일 기상 | DWD 01420 (Frankfurt, WMO 10637) | 1991-2020 | [opendata.dwd.de](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/daily/kl/historical/) |
| ?��??�복 | ?�경부 ?��??�복지??(중분�? | - | [egis.me.go.kr](https://egis.me.go.kr) |
| MODIS LST | MOD11A2 v061 | 2019-2023 | [Google Earth Engine](https://earthengine.google.com) |

## ?�로?�트 구조

```
KLAM21-K/
?��??� klam21_korea/              # 메인 ?�키지
??  ?��??� core/                  # ?�심 물리 모듈
??  ??  ?��??� korean_adjustment.py   # 계절�?α, 기상 ?�이????  ??  ?��??� landcover_mapping.py   # ?��??�복 ?�계????  ?��??� data/                  # 참조 ?�이???��??� tests/                     # 검�??�스??(12�?
?��??� examples/                  # ?�용 ?�제
?��??� docs/                      # 문서
?��??� CHANGELOG.md
?��??� LICENSE
?��??� README.md
```

## 검�??�스??
```bash
cd tests
python test_v4_verification.py
```

```
KLAM21-K v4.0.0 Verification Suite
??α values match manuscript Table 3
??Pmax values match manuscript Table 4
??α values independently verified from raw climate data
??Land cover mapping verified (21 subcategories)
...
Results: 12/12 passed ??ALL TESTS PASSED ??```

## 참고문헌

- Brunt, D. (1932). Notes on radiation in the atmosphere, I. *Q. J. R. Meteorol. Soc.*, 58, 389-418.
- Sievers, U. (2005). Das Kaltluft-Abfluss-Modell KLAM_21. *Berichte des DWD*, 227.
- Sievers, U. and Kossmann, M. (2016). The cold air drainage model KLAM_21. *Weather and Climate*, 36, 2-24.
- Kwon, Y. (2026). Parameter adjustment rationale for adapting KLAM_21 to Korean climate. *?�국?�기환경학?��?* (submitted).

## 기여 방법

[CONTRIBUTING.md](CONTRIBUTING.md) 참조. PR ?�영?�니??

## ?�이?�스

[MIT License](LICENSE) ???�유�?�� ?�용, ?�정, 배포 가?�합?�다.

## ?�용

```bibtex
@article{kwon2026klam21k,
  title={?�기�?모델 KLAM\_21???�국 ?�용???�한 매개변??조정 근거 ?�안},
  author={Kwon, Yongseok},
  journal={?�국?�기환경학?��?},
  year={2026},
  note={submitted}
}
```
