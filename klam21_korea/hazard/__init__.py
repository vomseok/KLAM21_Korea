"""
KLAM21-K Hazard Analysis Package

안개 발생 가능성과 도로 결빙 위험도를 예측하는 통합 모듈.

Modules:
  - fog_model: 안개 발생 가능성 예측
  - road_ice_model: 도로 결빙 위험도 예측
  - integrated: 통합 위험도 분석

Author: KLAM21-K Development Team
Version: 1.0.0
"""

from .fog_model import (
    FogType,
    FogConditions,
    FogProbabilityModel,
    VisibilityModel,
    calculate_fog_risk,
    fog_risk_level_to_text,
)

from .road_ice_model import (
    IceType,
    RoadType,
    RoadSurfaceProperties,
    IcingConditions,
    RoadSurfaceTemperatureModel,
    RoadIcingModel,
    RoadNetworkAnalyzer,
    calculate_road_icing_risk,
    icing_risk_level_to_text,
    ice_type_to_text,
)

from .integrated import (
    IntegratedHazardModel,
    HazardReport,
    generate_hazard_report,
    create_weather_conditions,
)

__all__ = [
    # 안개 모델
    'FogType',
    'FogConditions',
    'FogProbabilityModel',
    'VisibilityModel',
    'calculate_fog_risk',
    'fog_risk_level_to_text',
    # 결빙 모델
    'IceType',
    'RoadType',
    'RoadSurfaceProperties',
    'IcingConditions',
    'RoadSurfaceTemperatureModel',
    'RoadIcingModel',
    'RoadNetworkAnalyzer',
    'calculate_road_icing_risk',
    'icing_risk_level_to_text',
    'ice_type_to_text',
    # 통합 모델
    'IntegratedHazardModel',
    'HazardReport',
    'generate_hazard_report',
    'create_weather_conditions',
]
