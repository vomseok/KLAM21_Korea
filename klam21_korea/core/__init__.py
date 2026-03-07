# -*- coding: utf-8 -*-
"""KLAM21 Korea Core Module.

v4.0.0: 검증된 KMA/DWD 실측 데이터 기반 계절별 조정계수
"""

from .constants import (
    PhysicalConstants, 
    KoreaSeasonalParams, 
    LandUseParams,
    EnvironmentProfile,  # v3.14
)
from .klam21_model import Grid, TerrainData, KLAM21Korea
from .raster_utils import RasterMaskProcessor
from .vector_rasterizer import VectorRasterizer, KoreanLandUsePresets

# v4.0.0: 검증된 한국형 조정 모듈
from .korean_adjustment import (
    KoreanSeasonalParams as VerifiedSeasonalParams,
    get_korean_params,
    SEASONAL_ALPHA,
    KOREA_CLIMATE,
    GERMANY_CLIMATE,
)

# v4.0.0: 토지피복지도 연계 모듈
from .landcover_mapping import (
    LandUseClass as LandCoverClass,
    LANDCOVER_TO_KLAM,
    map_landcover_to_klam,
    get_a_array,
    get_heat_loss_array,
)

# 시나리오 분석 (v3.14)
try:
    from .scenario_analysis import (
        ScenarioAnalyzer,
        ScenarioResult,
        ScenarioComparison,
        quick_compare,
    )
    HAS_SCENARIO = True
except ImportError:
    HAS_SCENARIO = False

# 기상청 API (선택적)
try:
    from .kma_api import (
        KMAAPIClient,
        WeatherObservation,
        WeatherForecast,
        WeatherInterpolator,
        calculate_real_temperature,
        load_api_key,
        save_api_key,
        ASOS_STATIONS
    )
    HAS_KMA_API = True
except ImportError:
    HAS_KMA_API = False

__all__ = [
    'PhysicalConstants',
    'KoreaSeasonalParams', 
    'LandUseParams',
    'EnvironmentProfile',
    'Grid',
    'TerrainData',
    'KLAM21Korea',
    'RasterMaskProcessor',
    'VectorRasterizer',
    'KoreanLandUsePresets',
    # Scenario Analysis
    'ScenarioAnalyzer',
    'ScenarioResult', 
    'ScenarioComparison',
    'quick_compare',
    'HAS_SCENARIO',
    # KMA API
    'KMAAPIClient',
    'WeatherObservation',
    'WeatherForecast',
    'WeatherInterpolator',
    'calculate_real_temperature',
    'load_api_key',
    'save_api_key',
    'HAS_KMA_API',
]
