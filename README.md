# KLAM21-K: Korean Cold Air Drainage Model

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-4.0.0-orange.svg)](CHANGELOG.md)
[![QGIS 3.16+](https://img.shields.io/badge/QGIS-3.16+-brightgreen.svg)](https://qgis.org/)

**독일 기상청(DWD) KLAM_21 냉기류 배출 모델의 한국형 적응 버전**

KLAM21-K는 독일 KLAM_21(Kaltluft-Abfluss-Modell)을 한국의 몬순 기후 조건에 맞게 조정한 냉기류 시뮬레이션 모델입니다. KMA/DWD 30년 기후평년값(1991-2020)에 기반한 계절별 복사냉각 조정계수를 적용하여, 한국 조건에서의 야간 냉기류를 정밀하게 모의합니다.

## 주요 특징

- **실측 기반 계절별 조정**: KMA ASOS 119(수원)과 DWD 01420(프랑크푸르트) 360개월 완전 기후평년값으로 도출된 α계수
- **환경부 토지피복지도 연계**: 중분류 22개 항목 → KLAM21-K 토지이용 클래스 자동 변환
- **한국 특유 토지이용**: 논(담수기/비담수기), 아파트 단지 등 고유 매개변수 포함
- **QGIS 플러그인**: GUI 기반 시뮬레이션 실행 및 결과 시각화

## 계절별 조정계수 (α)

| 계절 | α | Pmax (W/m²) | 물리적 의미 |
|------|-----|-------------|-----------|
| 봄 (3-5월) | 1.00 | 30.0 | 한-독 동등 조건 |
| 여름 (6-8월) | 0.73 | 21.9 | 몬순 습도에 의한 냉각 억제 |
| 가을 (9-11월) | 0.95 | 28.5 | 잔여 수증기에 의한 약한 억제 |
| 겨울 (12-2월) | 1.08 | 32.4 | 시베리아 건조에 의한 냉각 강화 |

> α = L*_Korea / L*_Germany (순 장파복사 손실 비율)
> Brunt (1932) 식: εa = 0.52 + 0.065√e

## 설치

### Python 패키지

```bash
git clone https://github.com/vomseok/KLAM21-K.git
cd KLAM21-K
pip install -e .
```

### QGIS 플러그인

1. [Releases](https://github.com/vomseok/KLAM21-K/releases)에서 최신 ZIP 다운로드
2. QGIS → 플러그인 → ZIP에서 설치
3. QGIS 재시작

## 빠른 시작

```python
from klam21_korea.core import get_korean_params, map_landcover_to_klam
import numpy as np

# 1. 계절별 매개변수 설정
params = get_korean_params('summer')
print(f"여름 α = {params.alpha}, Pmax = {params.Pmax} W/m²")
# 여름 α = 0.73, Pmax = 21.9 W/m²

# 2. 토지피복지도 → KLAM 토지이용 변환
landcover = np.array([[210, 310], [110, 710]])  # 논, 산림, 주거, 수역
klam_classes = map_landcover_to_klam(landcover, month=7)

# 3. 공간 열손실률 계산
from klam21_korea.core import get_heat_loss_array
P = get_heat_loss_array(klam_classes, Pmax=params.Pmax)
print(P)
# [[ 3.7 12.3]    ← 논(담수기): 0.17×21.9, 산림: 0.56×21.9
#  [ 6.1  0.0]]   ← 주거: 0.28×21.9, 수역: 0.00
```

## 데이터 출처

| 데이터 | 출처 | 기간 | 접근 |
|--------|------|------|------|
| 한국 기상 | KMA ASOS 119 (수원) | 1991-2020 | [data.kma.go.kr](https://data.kma.go.kr) |
| 독일 기상 | DWD 01420 (Frankfurt, WMO 10637) | 1991-2020 | [opendata.dwd.de](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/daily/kl/historical/) |
| 토지피복 | 환경부 토지피복지도 (중분류) | - | [egis.me.go.kr](https://egis.me.go.kr) |
| MODIS LST | MOD11A2 v061 | 2019-2023 | [Google Earth Engine](https://earthengine.google.com) |

## 프로젝트 구조

```
KLAM21-K/
├── klam21_korea/              # 메인 패키지
│   ├── core/                  # 핵심 물리 모듈
│   │   ├── korean_adjustment.py   # 계절별 α, 기상 데이터
│   │   └── landcover_mapping.py   # 토지피복 연계표
│   └── data/                  # 참조 데이터
├── tests/                     # 검증 테스트 (12개)
├── examples/                  # 사용 예제
├── docs/                      # 문서
├── CHANGELOG.md
├── LICENSE
└── README.md
```

## 검증 테스트

```bash
cd tests
python test_v4_verification.py
```

```
KLAM21-K v4.0.0 Verification Suite
✓ α values match manuscript Table 3
✓ Pmax values match manuscript Table 4
✓ α values independently verified from raw climate data
✓ Land cover mapping verified (21 subcategories)
...
Results: 12/12 passed — ALL TESTS PASSED ✓
```

## 참고문헌

- Brunt, D. (1932). Notes on radiation in the atmosphere, I. *Q. J. R. Meteorol. Soc.*, 58, 389-418.
- Sievers, U. (2005). Das Kaltluft-Abfluss-Modell KLAM_21. *Berichte des DWD*, 227.
- Sievers, U. and Kossmann, M. (2016). The cold air drainage model KLAM_21. *Weather and Climate*, 36, 2-24.
- Kwon, Y. (2026). Parameter adjustment rationale for adapting KLAM_21 to Korean climate. *한국대기환경학회지* (submitted).

## 기여 방법

[CONTRIBUTING.md](CONTRIBUTING.md) 참조. PR 환영합니다.

## 라이선스

[MIT License](LICENSE) — 자유롭게 사용, 수정, 배포 가능합니다.

## 인용

```bibtex
@article{kwon2026klam21k,
  title={냉기류 모델 KLAM\_21의 한국 적용을 위한 매개변수 조정 근거 제안},
  author={Kwon, Yongseok},
  journal={한국대기환경학회지},
  year={2026},
  note={submitted}
}
```
