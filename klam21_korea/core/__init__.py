"""
KLAM_21-K Core Module
=====================
Korean Cold Air Drainage Model - Core physics and parameter modules.

Version 4.0.0 — Verified KMA/DWD observational data
"""

from .korean_adjustment import (
    KoreanSeasonalParams,
    get_korean_params,
    SEASONAL_ALPHA,
    KOREA_CLIMATE,
    GERMANY_CLIMATE,
)

from .landcover_mapping import (
    LandUseClass,
    LandUseParams,
    LAND_USE_PARAMS,
    LANDCOVER_TO_KLAM,
    map_landcover_to_klam,
    get_a_array,
    get_heat_loss_array,
)

__version__ = '4.0.0'
__all__ = [
    'KoreanSeasonalParams', 'get_korean_params',
    'SEASONAL_ALPHA', 'KOREA_CLIMATE', 'GERMANY_CLIMATE',
    'LandUseClass', 'LandUseParams', 'LAND_USE_PARAMS',
    'LANDCOVER_TO_KLAM', 'map_landcover_to_klam',
    'get_a_array', 'get_heat_loss_array',
]
