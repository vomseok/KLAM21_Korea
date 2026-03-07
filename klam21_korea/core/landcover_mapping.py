"""
KLAM_21-K Land Cover Mapping Module
====================================
Correspondence table between Korean Ministry of Environment
land cover classification (중분류, 22 subcategories) and
KLAM_21-K land-use classes.

Source:
  Ministry of Environment (2019b). Guidelines for land cover map
  production (토지피복지도 작성지침). Environmental Spatial
  Information Service (https://egis.me.go.kr).

Version: 4.0.0 (2026-03-07)
  - Replaced biotope-based mapping with land cover map mapping
  - Uses 환경부 중분류 codes (110-720) instead of biotope codes
  - Biotope mapping retained as optional for high-resolution urban analysis

Changelog:
  v4.0.0: Land cover subcategory (중분류) based mapping
  v3.x:   Biotope-based mapping (비오톱 연계) [still available as fallback]
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from enum import IntEnum
import numpy as np


# =============================================================================
# KLAM_21-K Internal Land-Use Classes
# =============================================================================

class LandUseClass(IntEnum):
    """KLAM_21-K internal land-use class enumeration."""
    OPEN_SPACE = 0       # 초지, 자연나지 (reference: a=1.00)
    FARMLAND = 1         # 밭, 과수원
    FOREST = 2           # 활엽수, 침엽수, 혼효림
    SUBURBAN = 3         # 문화·체육·휴양
    RESIDENTIAL = 4      # 주거지역, 공공시설
    DENSE_URBAN = 5      # 공업, 상업
    SEALED_SURFACE = 6   # 교통, 인공나지, 시설재배
    WATER = 7            # 내륙수, 해양수, 연안습지
    RICE_PADDY_WET = 8   # 논 (담수기, 5-9월) *한국 특유
    RICE_PADDY_DRY = 9   # 논 (비담수기, 10-4월) *한국 특유
    APARTMENT = 10       # 아파트 단지 *한국 특유
    INLAND_WETLAND = 11  # 내륙습지


# =============================================================================
# Land-Use Parameters (a, z0, building coverage, building height)
# =============================================================================

@dataclass
class LandUseParams:
    """Parameters for a single land-use class."""
    name: str
    name_kr: str
    a: float           # heat loss reduction factor (0=no cooling, 1=full cooling)
    z0: float          # roughness length [m]
    bc: float          # building coverage ratio (0-1)
    ht: float          # mean building/vegetation height [m]
    wai: float = 0.0   # wall area index
    
    @property
    def P(self) -> float:
        """Heat loss rate P = a × Pmax (using spring base 30 W/m²)."""
        return self.a * 30.0


LAND_USE_PARAMS: Dict[int, LandUseParams] = {
    LandUseClass.OPEN_SPACE: LandUseParams(
        'Open space', '초지/나지', a=1.00, z0=0.05, bc=0, ht=0.3),
    LandUseClass.FARMLAND: LandUseParams(
        'Farmland', '밭/과수원', a=0.80, z0=0.1, bc=0, ht=1.0),
    LandUseClass.FOREST: LandUseParams(
        'Forest', '산림', a=0.56, z0=1.0, bc=0, ht=15.0),
    LandUseClass.SUBURBAN: LandUseParams(
        'Suburban', '저밀도 시가지', a=0.45, z0=0.5, bc=0.15, ht=8.0),
    LandUseClass.RESIDENTIAL: LandUseParams(
        'Residential', '주거지역', a=0.28, z0=0.8, bc=0.30, ht=10.0),
    LandUseClass.DENSE_URBAN: LandUseParams(
        'Dense urban', '고밀도 시가지', a=0.05, z0=2.0, bc=0.60, ht=15.0),
    LandUseClass.SEALED_SURFACE: LandUseParams(
        'Sealed surface', '포장면', a=0.10, z0=0.01, bc=0, ht=0),
    LandUseClass.WATER: LandUseParams(
        'Water', '수역', a=0.00, z0=0.001, bc=0, ht=0),
    LandUseClass.RICE_PADDY_WET: LandUseParams(
        'Rice paddy (flooded)', '논(담수기)', a=0.17, z0=0.001, bc=0, ht=0),
    LandUseClass.RICE_PADDY_DRY: LandUseParams(
        'Rice paddy (dry)', '논(비담수기)', a=0.83, z0=0.05, bc=0, ht=0.5),
    LandUseClass.APARTMENT: LandUseParams(
        'Apartment complex', '아파트 단지', a=0.15, z0=1.5, bc=0.20, ht=50.0, wai=2.0),
    LandUseClass.INLAND_WETLAND: LandUseParams(
        'Inland wetland', '내륙습지', a=0.10, z0=0.05, bc=0, ht=0.5),
}


# =============================================================================
# Ministry of Environment Land Cover Code → KLAM_21-K Class Mapping
# =============================================================================
# 환경부 중분류 토지피복지도 (22 subcategories)

LANDCOVER_TO_KLAM: Dict[int, int] = {
    # 시가화건조지역 (100)
    110: LandUseClass.RESIDENTIAL,     # 주거지역
    120: LandUseClass.DENSE_URBAN,     # 공업지역
    130: LandUseClass.DENSE_URBAN,     # 상업지역
    140: LandUseClass.SUBURBAN,        # 문화·체육·휴양
    150: LandUseClass.SEALED_SURFACE,  # 교통지역
    160: LandUseClass.RESIDENTIAL,     # 공공시설지역
    
    # 농업지역 (200)
    210: LandUseClass.RICE_PADDY_WET,  # 논 (default: wet season)
    220: LandUseClass.FARMLAND,        # 밭
    230: LandUseClass.SEALED_SURFACE,  # 시설재배지 (greenhouse)
    240: LandUseClass.FARMLAND,        # 과수원
    
    # 산림지역 (300)
    310: LandUseClass.FOREST,          # 활엽수림
    320: LandUseClass.FOREST,          # 침엽수림
    330: LandUseClass.FOREST,          # 혼효림
    
    # 초지 (400)
    410: LandUseClass.OPEN_SPACE,      # 자연초지
    420: LandUseClass.OPEN_SPACE,      # 인공초지 (골프장, 공원 등)
    
    # 습지 (500)
    510: LandUseClass.INLAND_WETLAND,  # 내륙습지
    520: LandUseClass.WATER,           # 연안습지
    
    # 나지 (600)
    610: LandUseClass.OPEN_SPACE,      # 자연나지
    620: LandUseClass.SEALED_SURFACE,  # 인공나지
    
    # 수역 (700)
    710: LandUseClass.WATER,           # 내륙수
    720: LandUseClass.WATER,           # 해양수
}

# Korean descriptions for each land cover code
LANDCOVER_NAMES: Dict[int, str] = {
    110: '주거지역 (Residential)',
    120: '공업지역 (Industrial)',
    130: '상업지역 (Commercial)',
    140: '문화·체육·휴양 (Recreation)',
    150: '교통지역 (Transport)',
    160: '공공시설지역 (Public facility)',
    210: '논 (Rice paddy)',
    220: '밭 (Upland crop)',
    230: '시설재배지 (Greenhouse)',
    240: '과수원 (Orchard)',
    310: '활엽수림 (Deciduous forest)',
    320: '침엽수림 (Coniferous forest)',
    330: '혼효림 (Mixed forest)',
    410: '자연초지 (Natural grassland)',
    420: '인공초지 (Artificial grassland)',
    510: '내륙습지 (Inland wetland)',
    520: '연안습지 (Coastal wetland)',
    610: '자연나지 (Natural bare land)',
    620: '인공나지 (Artificial bare land)',
    710: '내륙수 (Inland water)',
    720: '해양수 (Marine water)',
}


# =============================================================================
# Mapper Functions
# =============================================================================

def map_landcover_to_klam(
    landcover_array: np.ndarray,
    month: int = 4,
    apartment_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Convert 환경부 중분류 토지피복 raster to KLAM_21-K land-use classes.
    
    Args:
        landcover_array: 2D numpy array of 환경부 중분류 codes (110-720)
        month: Current month (1-12), affects rice paddy classification
        apartment_mask: Optional boolean mask where True = apartment complex
                       (since land cover code 110 doesn't distinguish
                        단독주택 vs 아파트)
    
    Returns:
        2D numpy array of LandUseClass values
    """
    result = np.full_like(landcover_array, LandUseClass.OPEN_SPACE)
    
    for lc_code, klam_class in LANDCOVER_TO_KLAM.items():
        mask = landcover_array == lc_code
        
        # Special handling for rice paddy (210): seasonal switching
        if lc_code == 210:
            if month in (5, 6, 7, 8, 9):  # Flooded season
                result[mask] = LandUseClass.RICE_PADDY_WET
            else:  # Dry season
                result[mask] = LandUseClass.RICE_PADDY_DRY
        else:
            result[mask] = klam_class
    
    # Apply apartment mask if provided
    if apartment_mask is not None:
        result[apartment_mask & (landcover_array == 110)] = LandUseClass.APARTMENT
    
    return result


def get_a_array(
    klam_classes: np.ndarray,
) -> np.ndarray:
    """
    Convert KLAM_21-K land-use class array to heat loss fraction (a) array.
    
    Args:
        klam_classes: 2D array of LandUseClass values
        
    Returns:
        2D float array of a values (0.0 to 1.0)
    """
    a_array = np.zeros_like(klam_classes, dtype=np.float64)
    
    for cls_val, params in LAND_USE_PARAMS.items():
        mask = klam_classes == cls_val
        a_array[mask] = params.a
    
    return a_array


def get_heat_loss_array(
    klam_classes: np.ndarray,
    Pmax: float = 30.0,
) -> np.ndarray:
    """
    Calculate spatially varying heat loss rate P(x,y) = a(x,y) × Pmax.
    
    Args:
        klam_classes: 2D array of LandUseClass values
        Pmax: Maximum heat loss rate [W/m²] (season-dependent)
        
    Returns:
        2D float array of P values [W/m²]
    """
    return get_a_array(klam_classes) * Pmax


# =============================================================================
# Legacy Biotope Mapping (retained for backward compatibility)
# =============================================================================
# For high-resolution urban analysis, biotope maps provide finer
# distinctions than land cover maps (e.g., apartment vs. single-family
# housing within the same land cover code 110).

BIOTOPE_TO_KLAM: Dict[str, int] = {
    'IA': LandUseClass.DENSE_URBAN,     # 고밀도 시가지
    'IB': LandUseClass.RESIDENTIAL,     # 중밀도 시가지
    'IC': LandUseClass.SUBURBAN,        # 저밀도 시가지
    'ID': LandUseClass.APARTMENT,       # 아파트 단지
    'II': LandUseClass.SEALED_SURFACE,  # 도로·포장면
    'III': LandUseClass.RICE_PADDY_WET, # 논
    'IV': LandUseClass.FARMLAND,        # 밭
    'V': LandUseClass.OPEN_SPACE,       # 초지
    'VI': LandUseClass.FOREST,          # 산림
    'VII': LandUseClass.WATER,          # 수역
    'VIII': LandUseClass.INLAND_WETLAND,# 습지
}
