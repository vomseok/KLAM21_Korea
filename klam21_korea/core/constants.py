# -*- coding: utf-8 -*-
"""
KLAM21 Korea - Physical Constants and Parameters
================================================

물리 상수 및 환경별 파라미터 정의
v3.14: 독일형/한국형 환경 선택 지원
"""

from dataclasses import dataclass, field
from typing import Dict, Any
import numpy as np


# ═══════════════════════════════════════════════════════════════════════════
# 환경 프로필 (독일형 vs 한국형)
# ═══════════════════════════════════════════════════════════════════════════

class EnvironmentProfile:
    """분석 환경 프로필 정의."""
    
    # ─── 독일형 (KLAM21 원본) ───
    GERMANY = {
        'name': '독일형 (KLAM21 원본)',
        'code': 'DE',
        'description': '독일 기상청 원본 파라미터. 중부유럽 온대기후 기준.',
        
        # 물리 상수
        'T0': 283.0,          # 참조 온도 [K] (10°C)
        'DT0': 5.0,           # 참조 온도편차 [K] (독일 더 큼)
        'H0': 15.0,           # 참조 냉기층 깊이 [m] (독일 더 깊음)
        
        # 대기 안정도
        'f_mean': 1/3,        # <f>
        'beta': 5/12,         # 유효 깊이 계수
        
        # 확산 계수
        'K_h': 5.0,           # 수평 확산 [m²/s]
        'K_E': 10.0,          # 열적자 확산 [m²/s]
        
        # 중력/지역풍 균형
        'gravity_factor': 1.0,      # 중력 강제항 계수
        'regional_wind_factor': 1.0, # 지역풍 효과
        
        # 계절 파라미터 (봄, 여름, 가을, 겨울)
        'seasons': {
            'spring': {'DT0': 4.0, 'T0': 278.0, 'P_MAX': 25.0, 'duration': 9},
            'summer': {'DT0': 3.0, 'T0': 291.0, 'P_MAX': 20.0, 'duration': 7},
            'autumn': {'DT0': 5.0, 'T0': 283.0, 'P_MAX': 30.0, 'duration': 11},
            'winter': {'DT0': 6.0, 'T0': 268.0, 'P_MAX': 35.0, 'duration': 14},
        },
    }
    
    # ─── 한국형 (최적화) ───
    KOREA = {
        'name': '한국형 (최적화)',
        'code': 'KR',
        'description': '한국 기후 조건에 맞춤 조정. 동아시아 몬순기후 기준.',
        
        # 물리 상수
        'T0': 288.0,          # 참조 온도 [K] (15°C, 한국이 약간 따뜻)
        'DT0': 3.0,           # 참조 온도편차 [K] (한국 습도 높아 작음)
        'H0': 10.0,           # 참조 냉기층 깊이 [m] (한국 지형 복잡)
        
        # 대기 안정도
        'f_mean': 1/3,
        'beta': 5/12,
        
        # 확산 계수 (한국 지형 복잡성 반영)
        'K_h': 30.0,          # 수평 확산 [m²/s] (더 강함)
        'K_E': 50.0,          # 열적자 확산 [m²/s]
        
        # 중력/지역풍 균형 (한국 산지 특성)
        'gravity_factor': 1.5,       # 중력 강제항 강화
        'regional_wind_factor': 0.5, # 지역풍 효과 감소
        
        # 계절 파라미터 (v4.0.0: KMA/DWD 실측 기반 검증)
        'seasons': {
            'spring': {'DT0': 3.0, 'T0': 283.0, 'P_MAX': 30.0, 'duration': 8, 'alpha': 1.00},
            'summer': {'DT0': 2.19, 'T0': 298.0, 'P_MAX': 21.9, 'duration': 6, 'alpha': 0.73},
            'autumn': {'DT0': 2.85, 'T0': 288.0, 'P_MAX': 28.5, 'duration': 10, 'alpha': 0.95},
            'winter': {'DT0': 3.24, 'T0': 273.0, 'P_MAX': 32.4, 'duration': 12, 'alpha': 1.08},
        },
    }
    
    @classmethod
    def get_profile(cls, code: str) -> Dict[str, Any]:
        """환경 코드로 프로필 반환."""
        if code.upper() in ('DE', 'GERMANY', '독일', '독일형'):
            return cls.GERMANY
        else:
            return cls.KOREA
    
    @classmethod
    def get_all_profiles(cls) -> Dict[str, Dict]:
        """모든 환경 프로필 반환."""
        return {
            'DE': cls.GERMANY,
            'KR': cls.KOREA,
        }
    
    @classmethod
    def compare_profiles(cls) -> Dict[str, Dict]:
        """두 환경의 파라미터 비교표 반환."""
        de = cls.GERMANY
        kr = cls.KOREA
        
        return {
            '참조온도 T0 [K]': {'독일': de['T0'], '한국': kr['T0']},
            '온도편차 ΔT0 [K]': {'독일': de['DT0'], '한국': kr['DT0']},
            '냉기층 깊이 H0 [m]': {'독일': de['H0'], '한국': kr['H0']},
            '수평확산 K_h [m²/s]': {'독일': de['K_h'], '한국': kr['K_h']},
            '열적자확산 K_E [m²/s]': {'독일': de['K_E'], '한국': kr['K_E']},
            '중력계수': {'독일': de['gravity_factor'], '한국': kr['gravity_factor']},
            '지역풍계수': {'독일': de['regional_wind_factor'], '한국': kr['regional_wind_factor']},
        }


@dataclass
class PhysicalConstants:
    """KLAM21 물리 상수."""
    
    # 기본 상수
    g: float = 9.81          # 중력가속도 [m/s²]
    kappa: float = 0.4       # 폰 카르만 상수
    cp: float = 1005.0       # 공기 비열 [J/(kg·K)]
    rho0: float = 1.2        # 참조 공기밀도 [kg/m³]
    
    # 냉기층 파라미터
    T0: float = 288.0        # 참조 온도 [K]
    DT0: float = 3.0         # 참조 온도편차 [K] (한국 가을 기준)
    H0: float = 10.0         # 참조 냉기층 깊이 [m]
    q: float = 0.5           # 온도편차 지수
    
    # 프로파일 상수
    f_mean: float = 1/3      # <f>
    eta_f: float = 1/4       # <η·f>
    alpha: float = 1/4       # 1 - η_f / f
    beta: float = 5/12       # 유효 깊이 계수 = α(1 + 1/(1+q))
    
    # 확산 계수
    Km_reg: float = 1.0      # 지역풍 교환계수 [m²/s]
    l_mix: float = 1.0       # 수평 확산 혼합거리 [m]


class KoreaSeasonalParams:
    """한국 계절별 파라미터.
    
    v4.0.0: KMA ASOS 119(수원) / DWD 01420(프랑크푸르트) 
    1991-2020 기후평년값(360개월 완전) 기반 검증된 α계수 적용.
    
    α = L*_Korea / L*_Germany (순 장파복사 손실 비율)
    Brunt (1932): εa = 0.52 + 0.065√e
    P_MAX = α × 30.0 W/m² (독일 기준 Pmax = 30 W/m²)
    
    Data sources:
      Korea: KMA (2024), https://data.kma.go.kr
      Germany: DWD (2025), https://opendata.dwd.de/.../daily/kl/
    """
    
    # 독일 기준값
    PMAX_GERMANY = 30.0  # W/m² (Sievers, 2005)
    
    SPRING = {
        'name': '봄 (3-5월)',
        'alpha': 1.00,        # 한-독 동등 조건
        'DT0': 3.0,           # 온도편차 [K] = 3.0 × 1.00
        'T0': 283.0,          # 참조온도 [K]
        'P_MAX': 30.0,        # 최대 열손실률 [W/m²] = 30 × 1.00
        'typical_duration': 8,
    }
    
    SUMMER = {
        'name': '여름 (6-8월)',
        'alpha': 0.73,        # 몬순 습도에 의한 냉각 억제
        'DT0': 2.19,          # 온도편차 [K] = 3.0 × 0.73
        'T0': 298.0,          # 참조온도 [K]
        'P_MAX': 21.9,        # 최대 열손실률 [W/m²] = 30 × 0.73
        'typical_duration': 6,
    }
    
    AUTUMN = {
        'name': '가을 (9-11월)',
        'alpha': 0.95,        # 잔여 수증기에 의한 약한 억제
        'DT0': 2.85,          # 온도편차 [K] = 3.0 × 0.95
        'T0': 288.0,          # 참조온도 [K]
        'P_MAX': 28.5,        # 최대 열손실률 [W/m²] = 30 × 0.95
        'typical_duration': 10,
    }
    
    WINTER = {
        'name': '겨울 (12-2월)',
        'alpha': 1.08,        # 시베리아 건조에 의한 냉각 강화
        'DT0': 3.24,          # 온도편차 [K] = 3.0 × 1.08
        'T0': 273.0,          # 참조온도 [K]
        'P_MAX': 32.4,        # 최대 열손실률 [W/m²] = 30 × 1.08
        'typical_duration': 12,
    }
    
    @classmethod
    def get_all(cls) -> Dict[str, Dict]:
        return {
            'spring': cls.SPRING,
            'summer': cls.SUMMER,
            'autumn': cls.AUTUMN,
            'winter': cls.WINTER,
        }
    
    @classmethod
    def get_params(cls, season: str) -> Dict[str, Any]:
        """계절명으로 파라미터 반환."""
        season_map = {
            'spring': cls.SPRING,
            'summer': cls.SUMMER,
            'autumn': cls.AUTUMN,
            'winter': cls.WINTER,
        }
        params = season_map.get(season.lower(), cls.AUTUMN)
        # 키 통일 (소문자 변환)
        return {
            'name': params['name'],
            'DT0': params['DT0'],
            'T0': params['T0'],
            'P_max': params['P_MAX'],
            'typical_duration': params['typical_duration'],
        }


class LandUseParams:
    """한국 토지이용 유형별 파라미터."""
    
    # 표준 한국 토지이용 분류
    CLASSES = {
        # ID: (name, z0, bu, hu, WAI, bv, hv, LAI, a)
        # a = P/P_max 비율
        
        1: ('밀집시가지', 0.8, 0.6, 15.0, 3.0, 0.0, 0.0, 0.0, 0.0),
        2: ('일반시가지', 0.4, 0.4, 10.0, 2.5, 0.05, 6.0, 1.0, 0.15),
        3: ('주거지역', 0.2, 0.3, 8.0, 2.0, 0.1, 8.0, 2.0, 0.28),
        4: ('공업지역', 0.3, 0.5, 12.0, 1.5, 0.02, 5.0, 0.5, 0.0),
        
        5: ('침엽수림', 0.8, 0.0, 0.0, 0.0, 0.9, 15.0, 6.0, 0.56),
        6: ('활엽수림', 1.0, 0.0, 0.0, 0.0, 0.9, 18.0, 5.0, 0.56),
        7: ('혼효림', 0.9, 0.0, 0.0, 0.0, 0.9, 16.0, 5.5, 0.56),
        8: ('대나무림', 0.7, 0.0, 0.0, 0.0, 0.85, 12.0, 7.0, 0.50),
        
        9: ('논', 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        10: ('밭', 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        11: ('과수원', 0.15, 0.0, 0.0, 0.0, 0.4, 4.0, 3.0, 0.80),
        12: ('초지', 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        
        13: ('나지', 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.64),
        14: ('암반', 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.56),
        15: ('습지', 0.02, 0.0, 0.0, 0.0, 0.1, 1.5, 1.0, 0.50),
        
        16: ('하천', 0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        17: ('호수', 0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        18: ('해양', 0.0005, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        
        19: ('공원녹지', 0.1, 0.0, 0.0, 0.0, 0.3, 12.0, 4.0, 1.0),
        20: ('도로', 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.28),
    }
    
    # 문자열 이름 → 코드 매핑
    NAME_MAP = {
        'urban_dense': 1, 'urban': 2, 'residential': 3, 'industrial': 4,
        'conifer': 5, 'deciduous': 6, 'mixed_forest': 7, 'forest': 7, 'bamboo': 8,
        'paddy': 9, 'field': 10, 'orchard': 11, 'grassland': 12,
        'bare': 13, 'rock': 14, 'wetland': 15,
        'river': 16, 'lake': 17, 'ocean': 18, 'sea': 18,
        'park': 19, 'road': 20,
    }
    
    @classmethod
    def get_params(cls, land_use) -> Dict[str, float]:
        """토지이용 코드 또는 이름으로 파라미터 반환."""
        # 문자열이면 코드로 변환
        if isinstance(land_use, str):
            land_use_code = cls.NAME_MAP.get(land_use.lower(), 13)
        else:
            land_use_code = land_use
            
        if land_use_code in cls.CLASSES:
            name, z0, bu, hu, WAI, bv, hv, LAI, a = cls.CLASSES[land_use_code]
            return {
                'name': name,
                'z0': z0,
                'bu': bu,
                'hu': hu,
                'WAI': WAI,
                'bv': bv,
                'hv': hv,
                'LAI': LAI,
                'a': a,
            }
        else:
            # 기본값: 나지
            return cls.get_params(13)
            
    @classmethod
    def get_z0_array(cls, land_use_array, default_z0: float = 0.05):
        """토지이용 배열에서 조도장 배열 생성."""
        import numpy as np
        z0 = np.full_like(land_use_array, default_z0, dtype=float)
        for code, params in cls.CLASSES.items():
            mask = land_use_array == code
            z0[mask] = params[1]  # z0
        return z0
        
    @classmethod
    def get_P_array(cls, land_use_array, P_max: float = 30.0):
        """토지이용 배열에서 열손실률 배열 생성."""
        import numpy as np
        P = np.full_like(land_use_array, P_max * 0.64, dtype=float)  # 기본값: 나지
        for code, params in cls.CLASSES.items():
            mask = land_use_array == code
            P[mask] = P_max * params[8]  # a * P_max
        return P
