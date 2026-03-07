"""
road_ice_model.py - 도로 결빙 위험도 예측 모델

KLAM21-K 냉기류 모델과 기상 조건을 결합하여
도로 결빙 위험도를 예측하는 모델.

결빙 유형:
  1. 블랙아이스 (Black Ice): 얇은 투명 빙막
  2. 서리 결빙 (Frost): 수증기 승화로 형성
  3. 적설 결빙 (Snow/Ice): 눈/비가 얼어붙음
  4. 재결빙 (Refreeze): 녹았다 다시 얼음

핵심 물리:
  - 노면 온도 < 0°C 이고 수분 존재
  - 냉기류 축적 지역에서 위험도 증가
  - 교량, 고가도로는 더 빨리 냉각

참고 모델:
  - METRo (Model of the Environment and Temperature of Roads)
  - FASST (Fast All-season Soil STrength)

Author: KLAM21-K Development Team
Version: 1.0.0
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class IceType(Enum):
    """결빙 유형."""
    NONE = 0
    BLACK_ICE = 1      # 블랙아이스
    FROST = 2          # 서리
    SNOW_ICE = 3       # 적설 결빙
    REFREEZE = 4       # 재결빙
    WET_ICE = 5        # 습윤 결빙


class RoadType(Enum):
    """도로 유형."""
    ASPHALT = 1        # 아스팔트
    CONCRETE = 2       # 콘크리트
    BRIDGE = 3         # 교량
    OVERPASS = 4       # 고가도로
    TUNNEL_EXIT = 5    # 터널 출구
    UNDERPASS = 6      # 지하도
    MOUNTAIN_ROAD = 7  # 산악도로


@dataclass
class RoadSurfaceProperties:
    """도로 노면 특성."""
    
    # 열적 특성
    thermal_conductivity: float = 1.0    # 열전도도 (W/m·K)
    heat_capacity: float = 2.0e6         # 열용량 (J/m³·K)
    albedo: float = 0.1                  # 반사율
    emissivity: float = 0.95             # 방사율
    
    # 수분 특성
    porosity: float = 0.05               # 공극률
    permeability: float = 1e-9           # 투수계수 (m/s)
    
    # 결빙 특성
    freezing_point_depression: float = 0.0  # 빙점강하 (°C, 제설제)


@dataclass
class IcingConditions:
    """결빙 발생 조건 임계값."""
    
    # 온도 임계값 (°C)
    TEMP_FREEZING: float = 0.0
    TEMP_BLACK_ICE_MAX: float = 2.0     # 블랙아이스 가능 상한
    TEMP_FROST_MAX: float = 4.0          # 서리 가능 상한
    TEMP_SEVERE_FREEZE: float = -5.0     # 심한 결빙
    
    # 습도 임계값 (%)
    RH_FROST_MIN: float = 80.0           # 서리 형성 최소 습도
    RH_BLACK_ICE_MIN: float = 70.0       # 블랙아이스 최소 습도
    
    # 노면-기온 차이 (°C)
    SURFACE_DEPRESSION_FROST: float = -2.0   # 서리 발생 노면 냉각
    
    # 풍속 임계값 (m/s)
    WIND_CALM: float = 2.0               # 정온 (복사냉각 최대)
    WIND_MODERATE: float = 5.0           # 결빙 억제 시작
    
    # 냉기층 (m)
    COLD_AIR_CRITICAL: float = 30.0      # 결빙 위험 냉기층 깊이


# ═══════════════════════════════════════════════════════════════════════
# 노면 온도 예측 모델
# ═══════════════════════════════════════════════════════════════════════

class RoadSurfaceTemperatureModel:
    """
    도로 노면 온도 예측 모델.
    
    에너지 수지 방정식 기반:
    Q_net = Q_sw + Q_lw + Q_h + Q_e + Q_g + Q_traffic
    
    여기서:
    - Q_sw: 단파복사 (태양)
    - Q_lw: 장파복사 (적외선)
    - Q_h: 현열플럭스
    - Q_e: 잠열플럭스
    - Q_g: 지중열전도
    - Q_traffic: 교통열
    """
    
    def __init__(self, properties: Optional[RoadSurfaceProperties] = None):
        self.props = properties or RoadSurfaceProperties()
        
        # 물리 상수
        self.STEFAN_BOLTZMANN = 5.67e-8  # W/m²·K⁴
        self.LATENT_HEAT_VAPOR = 2.5e6   # J/kg
        self.LATENT_HEAT_FUSION = 3.34e5 # J/kg
    
    def calculate_surface_temperature(self,
                                      T_air: np.ndarray,
                                      RH: np.ndarray,
                                      wind_speed: np.ndarray,
                                      cloud_cover: float,
                                      hour: int,
                                      road_type: np.ndarray,
                                      cold_air_depth: np.ndarray) -> np.ndarray:
        """
        노면 온도 계산.
        
        Args:
            T_air: 기온 (°C)
            RH: 상대습도 (%)
            wind_speed: 풍속 (m/s)
            cloud_cover: 운량 (0-1)
            hour: 시각 (0-23)
            road_type: 도로 유형 코드
            cold_air_depth: 냉기층 깊이 (m)
            
        Returns:
            노면 온도 (°C)
        """
        T_air_K = T_air + 273.15
        
        # 1. 복사냉각 (야간)
        Q_lw = self._longwave_radiation_balance(T_air_K, cloud_cover, hour)
        
        # 2. 현열플럭스
        Q_h = self._sensible_heat_flux(T_air, wind_speed)
        
        # 3. 도로 유형별 보정
        type_factor = self._road_type_factor(road_type)
        
        # 4. 냉기류 효과
        cold_air_factor = self._cold_air_effect(cold_air_depth)
        
        # 노면 온도 = 기온 + 복사냉각 + 유형보정 + 냉기류효과
        # 간소화된 모델
        delta_T = (
            -2.0 * (1 - cloud_cover) * type_factor +  # 복사냉각
            0.5 * cold_air_factor +                    # 냉기류 냉각
            -0.2 * np.minimum(wind_speed, 5)           # 풍속 효과
        )
        
        # 야간 추가 냉각
        if 20 <= hour or hour <= 6:
            delta_T -= 1.5 * (1 - cloud_cover)
        
        T_surface = T_air + delta_T
        
        return T_surface
    
    def _longwave_radiation_balance(self, T_air_K: np.ndarray,
                                    cloud_cover: float,
                                    hour: int) -> np.ndarray:
        """장파복사 수지."""
        # 대기 방사 (Brunt 공식 변형)
        emissivity_atm = 0.7 + 0.2 * cloud_cover
        L_down = emissivity_atm * self.STEFAN_BOLTZMANN * np.power(T_air_K, 4)
        
        # 노면 방사
        L_up = self.props.emissivity * self.STEFAN_BOLTZMANN * np.power(T_air_K, 4)
        
        return L_down - L_up
    
    def _sensible_heat_flux(self, T_air: np.ndarray,
                           wind_speed: np.ndarray) -> np.ndarray:
        """현열플럭스 (간소화)."""
        # 열전달계수
        h = 5.7 + 3.8 * wind_speed  # W/m²·K
        
        # 노면-공기 온도차에 비례 (여기서는 0으로 가정)
        return np.zeros_like(T_air)
    
    def _road_type_factor(self, road_type: np.ndarray) -> np.ndarray:
        """도로 유형별 냉각 보정 계수."""
        factor = np.ones_like(road_type, dtype=float)
        
        # 교량: 양면 냉각으로 더 빨리 식음
        factor[road_type == RoadType.BRIDGE.value] = 1.5
        factor[road_type == RoadType.OVERPASS.value] = 1.4
        
        # 터널 출구: 급격한 온도 변화
        factor[road_type == RoadType.TUNNEL_EXIT.value] = 1.3
        
        # 산악도로: 고도 효과
        factor[road_type == RoadType.MOUNTAIN_ROAD.value] = 1.2
        
        # 지하도: 상대적으로 따뜻함
        factor[road_type == RoadType.UNDERPASS.value] = 0.7
        
        return factor
    
    def _cold_air_effect(self, cold_air_depth: np.ndarray) -> np.ndarray:
        """냉기층 깊이에 따른 냉각 효과."""
        # 깊은 냉기층일수록 추가 냉각
        effect = np.zeros_like(cold_air_depth)
        
        # 냉기층 내부: 추가 냉각
        effect[cold_air_depth > 10] = -1.0
        effect[cold_air_depth > 30] = -2.0
        effect[cold_air_depth > 50] = -3.0
        
        return effect


# ═══════════════════════════════════════════════════════════════════════
# 도로 결빙 위험도 모델
# ═══════════════════════════════════════════════════════════════════════

class RoadIcingModel:
    """
    도로 결빙 위험도 예측 모델.
    
    노면 온도, 수분 조건, 도로 특성을 종합하여
    결빙 위험도를 0-100% 스케일로 예측.
    """
    
    def __init__(self, conditions: Optional[IcingConditions] = None):
        self.cond = conditions or IcingConditions()
        self.surface_model = RoadSurfaceTemperatureModel()
        self._last_result = None
    
    def calculate_icing_risk(self,
                            klam_results: Dict[str, np.ndarray],
                            weather: Dict[str, Any],
                            dem: np.ndarray,
                            land_use: np.ndarray,
                            road_mask: Optional[np.ndarray] = None,
                            road_type: Optional[np.ndarray] = None,
                            geotransform: Tuple[float, ...] = None) -> Dict[str, np.ndarray]:
        """
        도로 결빙 위험도 계산.
        
        Args:
            klam_results: KLAM21-K 시뮬레이션 결과
            weather: 기상 조건
                - 'T_air': 기온 (°C)
                - 'RH': 상대습도 (%)
                - 'T_dew': 이슬점 (°C) - 옵션
                - 'precip': 강수량 (mm/h) - 옵션
                - 'cloud_cover': 운량 (0-1) - 옵션
                - 'hour': 시각 (0-23) - 옵션
            dem: 수치표고모델 (m)
            land_use: 토지이용 코드
            road_mask: 도로 영역 마스크 (None이면 land_use==20 사용)
            road_type: 도로 유형 코드 (None이면 기본 아스팔트)
            geotransform: GDAL geotransform
            
        Returns:
            {
                'icing_risk': 0-100 결빙 위험도 (%),
                'ice_type': 주요 결빙 유형,
                'surface_temp': 추정 노면 온도 (°C),
                'risk_level': 위험 등급 (0-4),
                'black_ice_risk': 블랙아이스 위험도,
                'frost_risk': 서리 결빙 위험도,
            }
        """
        ny, nx = dem.shape
        
        # 기본값 설정
        if road_mask is None:
            road_mask = (land_use == 20)  # 도로 코드
        
        if road_type is None:
            road_type = np.ones((ny, nx), dtype=np.int32)  # 아스팔트
        
        # 기상 데이터 배열화
        T_air = self._to_array(weather.get('T_air', 0.0), ny, nx)
        RH = self._to_array(weather.get('RH', 80.0), ny, nx)
        cloud_cover = weather.get('cloud_cover', 0.3)
        hour = weather.get('hour', 4)
        precip = weather.get('precip', 0.0)
        
        # 이슬점 계산
        if 'T_dew' in weather:
            T_dew = self._to_array(weather['T_dew'], ny, nx)
        else:
            T_dew = self._calculate_dewpoint(T_air, RH)
        
        # KLAM21-K 결과 추출
        H = klam_results.get('H', np.zeros((ny, nx)))
        u = klam_results.get('u', np.zeros((ny, nx)))
        v = klam_results.get('v', np.zeros((ny, nx)))
        wind_speed = np.sqrt(u**2 + v**2)
        
        # 1. 노면 온도 계산
        T_surface = self.surface_model.calculate_surface_temperature(
            T_air, RH, wind_speed, cloud_cover, hour, road_type, H
        )
        
        # 2. 온도 기반 결빙 확률
        prob_temp = self._temperature_probability(T_surface)
        
        # 3. 수분 조건 확률
        prob_moisture = self._moisture_probability(T_surface, T_dew, RH, precip)
        
        # 4. 도로 유형 보정
        type_factor = self._road_type_risk_factor(road_type)
        
        # 5. 냉기류 보정
        cold_air_factor = self._cold_air_risk_factor(H)
        
        # 6. 지형 보정 (그늘, 경사)
        terrain_factor = self._terrain_risk_factor(dem, geotransform)
        
        # 7. 시간대 보정
        time_factor = self._time_risk_factor(hour)
        
        # 종합 결빙 위험도
        icing_risk = (
            prob_temp ** 0.4 *
            prob_moisture ** 0.3 *
            type_factor ** 0.1 *
            cold_air_factor ** 0.1 *
            terrain_factor ** 0.05 *
            time_factor ** 0.05
        ) * 100
        
        icing_risk = np.clip(icing_risk, 0, 100)
        
        # 도로 외 영역은 0
        icing_risk[~road_mask] = 0
        
        # 결빙 유형 결정
        ice_type = self._determine_ice_type(
            T_surface, T_dew, RH, precip, prob_temp, prob_moisture
        )
        
        # 블랙아이스 위험도
        black_ice_risk = self._calculate_black_ice_risk(
            T_surface, T_dew, RH, wind_speed, precip
        )
        
        # 서리 결빙 위험도
        frost_risk = self._calculate_frost_risk(
            T_surface, T_dew, RH, wind_speed
        )
        
        # 위험 등급
        risk_level = self._calculate_risk_level(icing_risk, T_surface)
        
        result = {
            'icing_risk': icing_risk,
            'ice_type': ice_type,
            'surface_temp': T_surface,
            'risk_level': risk_level,
            'black_ice_risk': black_ice_risk * 100,
            'frost_risk': frost_risk * 100,
            'T_air': T_air,
            'T_dew': T_dew,
            'RH': RH,
            'road_mask': road_mask,
        }
        
        self._last_result = result
        return result
    
    def _to_array(self, value, ny: int, nx: int) -> np.ndarray:
        """스칼라 또는 배열을 2D 배열로 변환."""
        if isinstance(value, np.ndarray):
            if value.shape == (ny, nx):
                return value
            from scipy import ndimage
            return ndimage.zoom(value, (ny/value.shape[0], nx/value.shape[1]))
        return np.full((ny, nx), float(value))
    
    def _calculate_dewpoint(self, T: np.ndarray, RH: np.ndarray) -> np.ndarray:
        """Magnus 공식으로 이슬점 계산."""
        a, b = 17.27, 237.7
        gamma = (a * T / (b + T)) + np.log(RH / 100.0)
        return (b * gamma) / (a - gamma)
    
    def _temperature_probability(self, T_surface: np.ndarray) -> np.ndarray:
        """노면 온도 기반 결빙 확률."""
        prob = np.zeros_like(T_surface)
        
        # 영하: 결빙 확실
        prob[T_surface <= self.cond.TEMP_FREEZING] = 1.0
        
        # 0-2°C: 블랙아이스 가능
        mask = (T_surface > self.cond.TEMP_FREEZING) & \
               (T_surface <= self.cond.TEMP_BLACK_ICE_MAX)
        prob[mask] = 0.7 + 0.3 * (self.cond.TEMP_BLACK_ICE_MAX - T_surface[mask]) / \
                     self.cond.TEMP_BLACK_ICE_MAX
        
        # 2-4°C: 서리 가능
        mask = (T_surface > self.cond.TEMP_BLACK_ICE_MAX) & \
               (T_surface <= self.cond.TEMP_FROST_MAX)
        prob[mask] = 0.3 + 0.4 * (self.cond.TEMP_FROST_MAX - T_surface[mask]) / \
                     (self.cond.TEMP_FROST_MAX - self.cond.TEMP_BLACK_ICE_MAX)
        
        # 4°C 이상: 결빙 위험 낮음
        mask = T_surface > self.cond.TEMP_FROST_MAX
        prob[mask] = np.maximum(0, 0.3 * (8 - T_surface[mask]) / 4)
        
        return prob
    
    def _moisture_probability(self, T_surface: np.ndarray, T_dew: np.ndarray,
                             RH: np.ndarray, precip: float) -> np.ndarray:
        """수분 조건 기반 결빙 확률."""
        prob = np.zeros_like(T_surface)
        
        # 강수 있음: 높은 수분
        if precip > 0:
            prob += 0.8
        
        # 노면 온도가 이슬점 이하: 수분 응결
        dew_depression = T_surface - T_dew
        prob[dew_depression <= 0] += 0.9
        prob[(dew_depression > 0) & (dew_depression <= 2)] += 0.6
        prob[(dew_depression > 2) & (dew_depression <= 4)] += 0.3
        
        # 높은 상대습도
        prob[RH >= 95] += 0.3
        prob[(RH >= 85) & (RH < 95)] += 0.2
        
        # 0-1 범위로 클리핑
        return np.clip(prob, 0, 1)
    
    def _road_type_risk_factor(self, road_type: np.ndarray) -> np.ndarray:
        """도로 유형별 위험 보정."""
        factor = np.ones_like(road_type, dtype=float)
        
        # 교량: 양면 냉각, 높은 위험
        factor[road_type == RoadType.BRIDGE.value] = 1.5
        factor[road_type == RoadType.OVERPASS.value] = 1.4
        
        # 터널 출구: 급격한 온도 변화
        factor[road_type == RoadType.TUNNEL_EXIT.value] = 1.3
        
        # 산악도로
        factor[road_type == RoadType.MOUNTAIN_ROAD.value] = 1.2
        
        return factor
    
    def _cold_air_risk_factor(self, H: np.ndarray) -> np.ndarray:
        """냉기층 깊이 위험 보정."""
        factor = np.ones_like(H)
        
        # 깊은 냉기층: 추가 결빙 위험
        factor[H > self.cond.COLD_AIR_CRITICAL] = 1.3
        
        mask = (H > 10) & (H <= self.cond.COLD_AIR_CRITICAL)
        factor[mask] = 1.0 + 0.3 * H[mask] / self.cond.COLD_AIR_CRITICAL
        
        return factor
    
    def _terrain_risk_factor(self, dem: np.ndarray,
                            geotransform: Tuple[float, ...]) -> np.ndarray:
        """지형 위험 보정 (그늘, 저지대)."""
        from scipy import ndimage
        
        factor = np.ones_like(dem)
        
        # 저지대 (TPI)
        dem_smooth = ndimage.uniform_filter(dem, size=15)
        tpi = dem - dem_smooth
        
        # 저지대: 냉기 축적
        factor[tpi < -5] = 1.2
        
        return factor
    
    def _time_risk_factor(self, hour: int) -> float:
        """시간대 위험 보정."""
        # 새벽 3-7시: 가장 위험
        if 3 <= hour <= 7:
            return 1.2
        # 밤 21시 - 새벽: 위험
        elif hour >= 21 or hour <= 3:
            return 1.1
        # 오전: 해빙 시작
        elif 7 < hour <= 10:
            return 0.8
        # 낮: 안전
        else:
            return 0.5
    
    def _determine_ice_type(self, T_surface, T_dew, RH, precip,
                           prob_temp, prob_moisture) -> np.ndarray:
        """결빙 유형 결정."""
        ny, nx = T_surface.shape
        ice_type = np.zeros((ny, nx), dtype=np.int32)
        
        # 서리 조건
        frost_mask = (T_surface <= 4) & (T_surface > 0) & \
                     (RH > self.cond.RH_FROST_MIN) & \
                     (T_surface <= T_dew + 2)
        ice_type[frost_mask] = IceType.FROST.value
        
        # 블랙아이스 조건
        black_ice_mask = (T_surface <= 2) & (T_surface >= -5) & \
                         (prob_moisture > 0.5)
        ice_type[black_ice_mask] = IceType.BLACK_ICE.value
        
        # 강수 + 결빙
        if precip > 0:
            precip_ice_mask = T_surface <= 0
            ice_type[precip_ice_mask] = IceType.SNOW_ICE.value
        
        # 재결빙 (낮에 녹았다 밤에 다시 얼음)
        # 추가 정보 필요 (이전 시간대 온도)
        
        return ice_type
    
    def _calculate_black_ice_risk(self, T_surface, T_dew, RH,
                                  wind_speed, precip) -> np.ndarray:
        """블랙아이스 위험도 계산."""
        risk = np.zeros_like(T_surface)
        
        # 온도 조건: -5 ~ 2°C
        temp_ok = (T_surface >= -5) & (T_surface <= 2)
        
        # 수분 조건
        moisture_ok = (RH > self.cond.RH_BLACK_ICE_MIN) | \
                      (T_surface <= T_dew) | \
                      (precip > 0)
        
        # 약풍 조건
        wind_ok = wind_speed < self.cond.WIND_MODERATE
        
        # 조건 만족 시 위험도 계산
        all_ok = temp_ok & moisture_ok & wind_ok
        
        # 온도에 따른 위험도
        risk[all_ok] = np.maximum(0, 1 - np.abs(T_surface[all_ok] + 1) / 6)
        
        return risk
    
    def _calculate_frost_risk(self, T_surface, T_dew, RH,
                             wind_speed) -> np.ndarray:
        """서리 결빙 위험도 계산."""
        risk = np.zeros_like(T_surface)
        
        # 온도 조건: 0 ~ 4°C, 이슬점 근접
        temp_ok = (T_surface > 0) & (T_surface <= 4)
        dew_close = T_surface <= T_dew + 2
        rh_ok = RH > self.cond.RH_FROST_MIN
        wind_ok = wind_speed < self.cond.WIND_CALM
        
        all_ok = temp_ok & dew_close & rh_ok & wind_ok
        
        risk[all_ok] = 0.7 + 0.3 * (4 - T_surface[all_ok]) / 4
        
        return risk
    
    def _calculate_risk_level(self, icing_risk: np.ndarray,
                             T_surface: np.ndarray) -> np.ndarray:
        """
        결빙 위험 등급.
        
        0: 안전
        1: 주의 (결빙 가능)
        2: 경고 (결빙 예상)
        3: 위험 (결빙 확실)
        4: 매우 위험 (심한 결빙)
        """
        risk = np.zeros_like(icing_risk, dtype=np.int32)
        
        risk[icing_risk > 20] = 1
        risk[icing_risk > 40] = 2
        risk[icing_risk > 60] = 3
        risk[icing_risk > 80] = 4
        
        # 심한 저온은 자동 상향
        risk[T_surface < -10] = np.maximum(risk[T_surface < -10], 4)
        
        return risk
    
    @property
    def last_result(self) -> Optional[Dict]:
        """마지막 계산 결과."""
        return self._last_result


# ═══════════════════════════════════════════════════════════════════════
# 도로 데이터 유틸리티
# ═══════════════════════════════════════════════════════════════════════

class RoadNetworkAnalyzer:
    """도로 네트워크 분석 및 결빙 취약 구간 탐지."""
    
    def __init__(self, dem: np.ndarray, geotransform: Tuple[float, ...]):
        self.dem = dem
        self.gt = geotransform
        self.ny, self.nx = dem.shape
    
    def identify_vulnerable_sections(self, 
                                     road_mask: np.ndarray,
                                     icing_risk: np.ndarray,
                                     risk_threshold: float = 60.0) -> Dict[str, Any]:
        """
        결빙 취약 구간 식별.
        
        Returns:
            {
                'vulnerable_mask': 취약 구간 마스크,
                'vulnerable_count': 취약 픽셀 수,
                'vulnerable_area_m2': 취약 면적,
                'max_risk': 최대 위험도,
                'hotspots': 위험 핫스팟 좌표,
            }
        """
        # 취약 구간 마스크
        vulnerable = road_mask & (icing_risk >= risk_threshold)
        
        # 면적 계산
        pixel_area = abs(self.gt[1] * self.gt[5])
        vulnerable_area = np.sum(vulnerable) * pixel_area
        
        # 핫스팟 (로컬 최대값)
        from scipy import ndimage
        
        # 위험도 최대 위치들
        high_risk = icing_risk >= 80
        labeled, num_features = ndimage.label(high_risk)
        
        hotspots = []
        for i in range(1, num_features + 1):
            region = labeled == i
            if np.sum(region) > 0:
                # 중심점
                center_y, center_x = ndimage.center_of_mass(region)
                x = self.gt[0] + center_x * self.gt[1]
                y = self.gt[3] + center_y * self.gt[5]
                max_risk = np.max(icing_risk[region])
                
                hotspots.append({
                    'x': x, 'y': y,
                    'risk': max_risk,
                    'area_m2': np.sum(region) * pixel_area,
                })
        
        # 위험도 순 정렬
        hotspots.sort(key=lambda h: h['risk'], reverse=True)
        
        return {
            'vulnerable_mask': vulnerable,
            'vulnerable_count': np.sum(vulnerable),
            'vulnerable_area_m2': vulnerable_area,
            'max_risk': np.max(icing_risk[road_mask]) if np.any(road_mask) else 0,
            'hotspots': hotspots[:20],  # 상위 20개
        }
    
    def identify_bridge_locations(self, dem: np.ndarray,
                                  road_mask: np.ndarray) -> np.ndarray:
        """
        교량 위치 추정.
        
        도로가 저지대를 가로지르는 곳을 교량으로 추정.
        """
        from scipy import ndimage
        
        # 주변보다 높은 도로 = 교량 가능
        dem_smooth = ndimage.uniform_filter(dem, size=11)
        road_dem = np.where(road_mask, dem, np.nan)
        
        # 도로 고도가 주변 평균보다 높은 곳
        with np.errstate(invalid='ignore'):
            bridge_like = road_mask & (dem > dem_smooth + 3)
        
        return bridge_like


# ═══════════════════════════════════════════════════════════════════════
# 편의 함수
# ═══════════════════════════════════════════════════════════════════════

def calculate_road_icing_risk(klam_results: Dict[str, np.ndarray],
                              T_air: float,
                              RH: float,
                              dem: np.ndarray,
                              land_use: np.ndarray,
                              geotransform: Tuple[float, ...],
                              hour: int = 4,
                              cloud_cover: float = 0.2,
                              precip: float = 0.0) -> Dict[str, np.ndarray]:
    """
    도로 결빙 위험도 간편 계산.
    
    Args:
        klam_results: KLAM21-K 결과
        T_air: 기온 (°C)
        RH: 상대습도 (%)
        dem: DEM
        land_use: 토지이용
        geotransform: GDAL geotransform
        hour: 시각 (0-23)
        cloud_cover: 운량 (0-1)
        precip: 강수량 (mm/h)
        
    Returns:
        결빙 위험도 결과 딕셔너리
    """
    model = RoadIcingModel()
    
    weather = {
        'T_air': T_air,
        'RH': RH,
        'cloud_cover': cloud_cover,
        'hour': hour,
        'precip': precip,
    }
    
    return model.calculate_icing_risk(
        klam_results, weather, dem, land_use,
        geotransform=geotransform
    )


def icing_risk_level_to_text(level: int) -> str:
    """위험 등급을 텍스트로 변환."""
    levels = {
        0: "안전 (결빙 없음)",
        1: "주의 (결빙 가능)",
        2: "경고 (결빙 예상)",
        3: "위험 (결빙 확실)",
        4: "매우 위험 (심한 결빙)",
    }
    return levels.get(level, "알 수 없음")


def ice_type_to_text(ice_type: int) -> str:
    """결빙 유형을 텍스트로 변환."""
    types = {
        0: "결빙 없음",
        1: "블랙아이스",
        2: "서리",
        3: "적설/빙판",
        4: "재결빙",
        5: "습윤 결빙",
    }
    return types.get(ice_type, "알 수 없음")
