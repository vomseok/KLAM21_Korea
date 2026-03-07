"""
fog_model.py - 안개 발생 가능성 예측 모델

KLAM21-K 냉기류 모델 출력과 기상 조건을 결합하여
안개 발생 가능성을 예측하는 모델.

안개 유형:
  1. 복사안개 (Radiation Fog): 야간 복사냉각으로 발생
  2. 활승안개 (Upslope Fog): 지형 상승으로 공기 냉각
  3. 증발안개 (Evaporation Fog): 수역 위 수증기 응결
  4. 이류안개 (Advection Fog): 따뜻한 공기가 찬 표면 위로 이동

핵심 물리:
  - 상대습도 > 95% 이고 온도-이슬점 차이 < 2.5°C
  - 풍속 < 3 m/s (복사안개)
  - 냉기류 축적 지역에서 위험도 증가

Author: KLAM21-K Development Team
Version: 1.0.0
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class FogType(Enum):
    """안개 유형."""
    NONE = 0
    RADIATION = 1      # 복사안개
    UPSLOPE = 2        # 활승안개
    EVAPORATION = 3    # 증발안개
    ADVECTION = 4      # 이류안개
    VALLEY = 5         # 분지안개 (냉기류 축적)


@dataclass
class FogConditions:
    """안개 발생 조건 임계값 (한국 기준)."""
    
    # 상대습도 임계값 (%)
    RH_CRITICAL: float = 95.0      # 안개 발생 임계
    RH_LIKELY: float = 90.0        # 안개 발생 가능
    RH_POSSIBLE: float = 85.0      # 안개 발생 주의
    
    # 온도-이슬점 차이 임계값 (°C)
    TD_DEPRESSION_CRITICAL: float = 1.0   # 안개 거의 확실
    TD_DEPRESSION_LIKELY: float = 2.5     # 안개 가능성 높음
    TD_DEPRESSION_POSSIBLE: float = 4.0   # 안개 가능성 있음
    
    # 풍속 임계값 (m/s)
    WIND_CALM: float = 1.0         # 정온 (복사안개 최적)
    WIND_LIGHT: float = 3.0        # 약풍 (안개 유지 가능)
    WIND_MODERATE: float = 5.0     # 중풍 (안개 소산 시작)
    
    # 냉기층 깊이 임계값 (m)
    COLD_AIR_SHALLOW: float = 20.0    # 얕은 냉기층
    COLD_AIR_DEEP: float = 50.0       # 깊은 냉기층 (분지안개)
    
    # 온도 임계값 (°C)
    TEMP_FREEZING: float = 0.0
    TEMP_FOG_OPTIMAL_MIN: float = -5.0    # 복사안개 최적 하한
    TEMP_FOG_OPTIMAL_MAX: float = 15.0    # 복사안개 최적 상한


class FogProbabilityModel:
    """
    안개 발생 가능성 예측 모델.
    
    KLAM21-K 냉기류 출력과 기상 관측/예보 데이터를 결합하여
    공간적 안개 발생 가능성을 0-100% 스케일로 예측.
    """
    
    def __init__(self, conditions: Optional[FogConditions] = None):
        """
        Args:
            conditions: 안개 발생 조건 임계값 (None이면 기본값)
        """
        self.cond = conditions or FogConditions()
        self._last_result = None
    
    def calculate_fog_probability(self,
                                  klam_results: Dict[str, np.ndarray],
                                  weather: Dict[str, Any],
                                  dem: np.ndarray,
                                  land_use: np.ndarray,
                                  geotransform: Tuple[float, ...]) -> Dict[str, np.ndarray]:
        """
        안개 발생 가능성 계산.
        
        Args:
            klam_results: KLAM21-K 시뮬레이션 결과
                - 'H': 냉기층 깊이 (m)
                - 'u', 'v': 풍속 성분 (m/s)
                - 'E': 열적자 (J/m²)
            weather: 기상 조건
                - 'T_air': 기온 (°C) - 스칼라 또는 배열
                - 'RH': 상대습도 (%) - 스칼라 또는 배열
                - 'T_dew': 이슬점 온도 (°C) - 옵션
                - 'cloud_cover': 운량 (0-1) - 옵션
                - 'precip': 강수량 (mm/h) - 옵션
            dem: 수치표고모델 (m)
            land_use: 토지이용 코드 (KLAM21-K 1-20)
            geotransform: GDAL geotransform
            
        Returns:
            {
                'fog_probability': 0-100 안개 발생 확률 (%),
                'fog_type': 주요 안개 유형 코드,
                'radiation_fog': 복사안개 확률,
                'valley_fog': 분지안개 확률,
                'visibility_estimate': 추정 시정 (m),
                'risk_level': 위험 등급 (0-4),
            }
        """
        ny, nx = dem.shape
        
        # 기상 데이터 배열화
        T_air = self._to_array(weather.get('T_air', 10.0), ny, nx)
        RH = self._to_array(weather.get('RH', 80.0), ny, nx)
        
        # 이슬점 계산 (주어지지 않은 경우)
        if 'T_dew' in weather:
            T_dew = self._to_array(weather['T_dew'], ny, nx)
        else:
            T_dew = self._calculate_dewpoint(T_air, RH)
        
        # 온도-이슬점 차이
        TD_depression = T_air - T_dew
        
        # KLAM21-K 결과 추출
        H = klam_results.get('H', np.zeros((ny, nx)))
        u = klam_results.get('u', np.zeros((ny, nx)))
        v = klam_results.get('v', np.zeros((ny, nx)))
        wind_speed = np.sqrt(u**2 + v**2)
        
        # 1. 습도 기반 기본 확률
        prob_humidity = self._humidity_probability(RH, TD_depression)
        
        # 2. 풍속 보정
        prob_wind = self._wind_factor(wind_speed)
        
        # 3. 냉기층 보정 (분지안개)
        prob_cold_air = self._cold_air_factor(H)
        
        # 4. 지형 보정
        prob_terrain = self._terrain_factor(dem, geotransform)
        
        # 5. 토지이용 보정 (수역 근처 증발안개)
        prob_landuse = self._landuse_factor(land_use)
        
        # 6. 운량 보정 (복사안개는 맑은 밤에)
        cloud_cover = weather.get('cloud_cover', 0.3)
        prob_cloud = self._cloud_factor(cloud_cover)
        
        # 7. 시간대 보정 (야간/새벽 최적)
        hour = weather.get('hour', 4)  # 기본: 새벽 4시
        prob_time = self._time_factor(hour)
        
        # 종합 확률 계산 (가중 기하평균)
        fog_probability = (
            prob_humidity ** 0.35 *
            prob_wind ** 0.15 *
            prob_cold_air ** 0.20 *
            prob_terrain ** 0.10 *
            prob_landuse ** 0.05 *
            prob_cloud ** 0.10 *
            prob_time ** 0.05
        ) * 100
        
        # 0-100 범위로 클리핑
        fog_probability = np.clip(fog_probability, 0, 100)
        
        # 안개 유형 결정
        fog_type = self._determine_fog_type(
            prob_humidity, prob_cold_air, prob_terrain, prob_landuse,
            wind_speed, H, land_use
        )
        
        # 시정 추정 (안개 확률 → 시정)
        visibility = self._estimate_visibility(fog_probability, RH)
        
        # 위험 등급
        risk_level = self._calculate_risk_level(fog_probability, visibility)
        
        result = {
            'fog_probability': fog_probability,
            'fog_type': fog_type,
            'radiation_fog_prob': prob_humidity * prob_wind * prob_cloud * 100,
            'valley_fog_prob': prob_cold_air * prob_terrain * 100,
            'visibility_estimate': visibility,
            'risk_level': risk_level,
            'T_air': T_air,
            'T_dew': T_dew,
            'TD_depression': TD_depression,
            'RH': RH,
        }
        
        self._last_result = result
        return result
    
    def _to_array(self, value, ny: int, nx: int) -> np.ndarray:
        """스칼라 또는 배열을 2D 배열로 변환."""
        if isinstance(value, np.ndarray):
            if value.shape == (ny, nx):
                return value
            else:
                # 리샘플링 필요
                from scipy import ndimage
                return ndimage.zoom(value, (ny/value.shape[0], nx/value.shape[1]))
        else:
            return np.full((ny, nx), float(value))
    
    def _calculate_dewpoint(self, T: np.ndarray, RH: np.ndarray) -> np.ndarray:
        """
        Magnus 공식으로 이슬점 계산.
        
        T: 기온 (°C)
        RH: 상대습도 (%)
        """
        # Magnus 상수
        a = 17.27
        b = 237.7
        
        # 감마 계산
        gamma = (a * T / (b + T)) + np.log(RH / 100.0)
        
        # 이슬점
        T_dew = (b * gamma) / (a - gamma)
        
        return T_dew
    
    def _humidity_probability(self, RH: np.ndarray, 
                              TD_depression: np.ndarray) -> np.ndarray:
        """습도 기반 안개 확률."""
        # RH 기반 확률
        prob_rh = np.zeros_like(RH)
        prob_rh[RH >= self.cond.RH_CRITICAL] = 1.0
        mask = (RH >= self.cond.RH_LIKELY) & (RH < self.cond.RH_CRITICAL)
        prob_rh[mask] = 0.7 + 0.3 * (RH[mask] - self.cond.RH_LIKELY) / \
                        (self.cond.RH_CRITICAL - self.cond.RH_LIKELY)
        mask = (RH >= self.cond.RH_POSSIBLE) & (RH < self.cond.RH_LIKELY)
        prob_rh[mask] = 0.3 + 0.4 * (RH[mask] - self.cond.RH_POSSIBLE) / \
                        (self.cond.RH_LIKELY - self.cond.RH_POSSIBLE)
        mask = RH < self.cond.RH_POSSIBLE
        prob_rh[mask] = 0.3 * RH[mask] / self.cond.RH_POSSIBLE
        
        # TD depression 기반 확률
        prob_td = np.zeros_like(TD_depression)
        prob_td[TD_depression <= self.cond.TD_DEPRESSION_CRITICAL] = 1.0
        mask = (TD_depression > self.cond.TD_DEPRESSION_CRITICAL) & \
               (TD_depression <= self.cond.TD_DEPRESSION_LIKELY)
        prob_td[mask] = 0.7 + 0.3 * (self.cond.TD_DEPRESSION_LIKELY - TD_depression[mask]) / \
                        (self.cond.TD_DEPRESSION_LIKELY - self.cond.TD_DEPRESSION_CRITICAL)
        mask = (TD_depression > self.cond.TD_DEPRESSION_LIKELY) & \
               (TD_depression <= self.cond.TD_DEPRESSION_POSSIBLE)
        prob_td[mask] = 0.3 + 0.4 * (self.cond.TD_DEPRESSION_POSSIBLE - TD_depression[mask]) / \
                        (self.cond.TD_DEPRESSION_POSSIBLE - self.cond.TD_DEPRESSION_LIKELY)
        mask = TD_depression > self.cond.TD_DEPRESSION_POSSIBLE
        prob_td[mask] = np.maximum(0, 0.3 * (8.0 - TD_depression[mask]) / 8.0)
        
        # 두 확률의 조화평균
        return 2 * prob_rh * prob_td / np.maximum(prob_rh + prob_td, 0.01)
    
    def _wind_factor(self, wind_speed: np.ndarray) -> np.ndarray:
        """풍속 보정 계수."""
        factor = np.ones_like(wind_speed)
        
        # 정온: 복사안개 최적
        factor[wind_speed <= self.cond.WIND_CALM] = 1.0
        
        # 약풍: 안개 유지 가능
        mask = (wind_speed > self.cond.WIND_CALM) & \
               (wind_speed <= self.cond.WIND_LIGHT)
        factor[mask] = 0.8 + 0.2 * (self.cond.WIND_LIGHT - wind_speed[mask]) / \
                       (self.cond.WIND_LIGHT - self.cond.WIND_CALM)
        
        # 중풍: 안개 소산
        mask = (wind_speed > self.cond.WIND_LIGHT) & \
               (wind_speed <= self.cond.WIND_MODERATE)
        factor[mask] = 0.3 + 0.5 * (self.cond.WIND_MODERATE - wind_speed[mask]) / \
                       (self.cond.WIND_MODERATE - self.cond.WIND_LIGHT)
        
        # 강풍: 안개 불가
        factor[wind_speed > self.cond.WIND_MODERATE] = \
            np.maximum(0.1, 0.3 * np.exp(-(wind_speed[wind_speed > self.cond.WIND_MODERATE] - 
                                          self.cond.WIND_MODERATE) / 3))
        
        return factor
    
    def _cold_air_factor(self, H: np.ndarray) -> np.ndarray:
        """냉기층 깊이 보정 계수 (분지안개)."""
        factor = np.ones_like(H) * 0.5  # 기본값
        
        # 깊은 냉기층: 분지안개 위험
        factor[H >= self.cond.COLD_AIR_DEEP] = 1.0
        
        mask = (H >= self.cond.COLD_AIR_SHALLOW) & (H < self.cond.COLD_AIR_DEEP)
        factor[mask] = 0.6 + 0.4 * (H[mask] - self.cond.COLD_AIR_SHALLOW) / \
                       (self.cond.COLD_AIR_DEEP - self.cond.COLD_AIR_SHALLOW)
        
        # 얕은 냉기층
        mask = H < self.cond.COLD_AIR_SHALLOW
        factor[mask] = 0.5 + 0.1 * H[mask] / self.cond.COLD_AIR_SHALLOW
        
        return factor
    
    def _terrain_factor(self, dem: np.ndarray, 
                        geotransform: Tuple[float, ...]) -> np.ndarray:
        """
        지형 보정 계수.
        
        저지대, 계곡, 분지에서 안개 확률 증가.
        """
        factor = np.ones_like(dem) * 0.7
        
        # 지형 위치 지수 (TPI) 계산
        from scipy import ndimage
        
        # 다양한 스케일로 평균 고도 계산
        dem_smooth_small = ndimage.uniform_filter(dem, size=5)
        dem_smooth_large = ndimage.uniform_filter(dem, size=21)
        
        # TPI: 음수면 저지대/계곡
        tpi = dem - dem_smooth_large
        
        # 저지대에서 안개 확률 증가
        factor[tpi < -5] = 1.0
        mask = (tpi >= -5) & (tpi < 0)
        factor[mask] = 0.8 + 0.2 * (-tpi[mask]) / 5
        
        # 고지대에서 안개 확률 감소
        factor[tpi > 10] = 0.5
        mask = (tpi >= 0) & (tpi <= 10)
        factor[mask] = 0.7 - 0.2 * tpi[mask] / 10
        
        return factor
    
    def _landuse_factor(self, land_use: np.ndarray) -> np.ndarray:
        """토지이용 보정 계수."""
        factor = np.ones_like(land_use, dtype=float) * 0.8
        
        # 수역 근처: 증발안개 가능
        water_codes = [16, 17, 18]  # 하천, 호수, 해양
        for code in water_codes:
            factor[land_use == code] = 1.0
        
        # 습지: 높은 습도
        factor[land_use == 15] = 0.95
        
        # 논: 물이 고여있을 때 안개 가능
        factor[land_use == 9] = 0.9
        
        # 산림: 수증기 방출
        forest_codes = [5, 6, 7, 8]
        for code in forest_codes:
            factor[land_use == code] = 0.85
        
        # 도시: 열섬 효과로 안개 감소
        urban_codes = [1, 2, 3, 4]
        for code in urban_codes:
            factor[land_use == code] = 0.6
        
        return factor
    
    def _cloud_factor(self, cloud_cover) -> float:
        """운량 보정 계수."""
        if isinstance(cloud_cover, np.ndarray):
            cloud_cover = np.mean(cloud_cover)
        
        # 맑은 밤: 복사냉각 최대 → 안개 최적
        # 흐린 밤: 복사냉각 억제 → 안개 감소
        return 1.0 - 0.7 * cloud_cover
    
    def _time_factor(self, hour: int) -> float:
        """시간대 보정 계수."""
        # 새벽 4-6시: 최적
        if 4 <= hour <= 6:
            return 1.0
        # 밤 22시 - 새벽 8시: 양호
        elif hour >= 22 or hour <= 8:
            return 0.8
        # 오전: 안개 소산
        elif 8 < hour <= 10:
            return 0.5
        # 낮: 안개 불가
        else:
            return 0.2
    
    def _determine_fog_type(self, prob_humidity, prob_cold_air, prob_terrain,
                           prob_landuse, wind_speed, H, land_use) -> np.ndarray:
        """주요 안개 유형 결정."""
        ny, nx = prob_humidity.shape
        fog_type = np.zeros((ny, nx), dtype=np.int32)
        
        # 분지안개 조건
        valley_mask = (H > self.cond.COLD_AIR_DEEP) & (prob_terrain > 0.8)
        fog_type[valley_mask] = FogType.VALLEY.value
        
        # 복사안개 조건
        radiation_mask = (prob_humidity > 0.7) & (wind_speed < self.cond.WIND_LIGHT)
        fog_type[radiation_mask & ~valley_mask] = FogType.RADIATION.value
        
        # 증발안개 조건 (수역)
        water_mask = np.isin(land_use, [16, 17, 18])
        fog_type[water_mask & (prob_humidity > 0.5)] = FogType.EVAPORATION.value
        
        # 활승안개 조건 (경사지)
        # (지형 분석 필요, 간소화)
        
        return fog_type
    
    def _estimate_visibility(self, fog_prob: np.ndarray, 
                            RH: np.ndarray) -> np.ndarray:
        """
        안개 확률에서 시정 추정.
        
        Returns:
            시정 (m), 1000m 이하가 안개
        """
        # 기본 시정
        visibility = np.full_like(fog_prob, 10000.0)  # 10km
        
        # 안개 확률에 따른 시정 감소
        # 확률 100% → ~100m, 50% → ~1000m
        fog_mask = fog_prob > 20
        visibility[fog_mask] = 10000 * np.exp(-0.05 * fog_prob[fog_mask])
        
        # 습도 보정
        high_rh = RH > 95
        visibility[high_rh] *= 0.5
        
        # 최소 시정 50m
        visibility = np.maximum(visibility, 50)
        
        return visibility
    
    def _calculate_risk_level(self, fog_prob: np.ndarray,
                             visibility: np.ndarray) -> np.ndarray:
        """
        안개 위험 등급 계산.
        
        0: 정상 (시정 > 1km)
        1: 주의 (시정 500m-1km)
        2: 경고 (시정 200-500m)
        3: 위험 (시정 100-200m)
        4: 매우 위험 (시정 < 100m)
        """
        risk = np.zeros_like(fog_prob, dtype=np.int32)
        
        risk[visibility < 1000] = 1
        risk[visibility < 500] = 2
        risk[visibility < 200] = 3
        risk[visibility < 100] = 4
        
        return risk
    
    @property
    def last_result(self) -> Optional[Dict]:
        """마지막 계산 결과."""
        return self._last_result


# ═══════════════════════════════════════════════════════════════════════
# 시정 예측 상세 모델
# ═══════════════════════════════════════════════════════════════════════

class VisibilityModel:
    """
    상세 시정 예측 모델.
    
    Kunkel (1984) 및 Gultepe et al. (2006) 모델 기반.
    """
    
    def __init__(self):
        pass
    
    def estimate_visibility_from_lwc(self, lwc: np.ndarray) -> np.ndarray:
        """
        액체수함량(LWC)에서 시정 추정.
        
        Kunkel (1984): Vis = 0.027 / LWC^0.88
        
        Args:
            lwc: 액체수함량 (g/m³)
            
        Returns:
            시정 (km)
        """
        # LWC가 0인 경우 처리
        lwc_safe = np.maximum(lwc, 1e-6)
        visibility = 0.027 / np.power(lwc_safe, 0.88)
        
        # 최대 시정 제한
        visibility = np.minimum(visibility, 50.0)  # 50km
        
        return visibility
    
    def estimate_lwc_from_rh(self, T: np.ndarray, RH: np.ndarray) -> np.ndarray:
        """
        온도와 상대습도에서 LWC 추정.
        
        Gultepe et al. (2006) 경험식 기반.
        """
        # 포화 수증기압 (hPa)
        e_sat = 6.112 * np.exp(17.67 * T / (T + 243.5))
        
        # 실제 수증기압
        e = (RH / 100) * e_sat
        
        # 과포화 시 LWC 생성
        supersaturation = np.maximum(0, RH - 100) / 100
        
        # LWC 추정 (경험식)
        lwc = supersaturation * 0.5 * e_sat / (T + 273.15) * 100
        
        # 높은 RH에서도 약간의 LWC
        high_rh = RH > 95
        lwc[high_rh] = np.maximum(lwc[high_rh], 0.05 * (RH[high_rh] - 95) / 5)
        
        return np.maximum(lwc, 0)
    
    def visibility_from_conditions(self, T: np.ndarray, 
                                   RH: np.ndarray) -> np.ndarray:
        """온도/습도 조건에서 시정 추정."""
        lwc = self.estimate_lwc_from_rh(T, RH)
        vis_km = self.estimate_visibility_from_lwc(lwc)
        return vis_km * 1000  # m 단위로 변환


# ═══════════════════════════════════════════════════════════════════════
# 편의 함수
# ═══════════════════════════════════════════════════════════════════════

def calculate_fog_risk(klam_results: Dict[str, np.ndarray],
                       T_air: float,
                       RH: float,
                       dem: np.ndarray,
                       land_use: np.ndarray,
                       geotransform: Tuple[float, ...],
                       cloud_cover: float = 0.2,
                       hour: int = 4) -> Dict[str, np.ndarray]:
    """
    안개 위험도 간편 계산.
    
    Args:
        klam_results: KLAM21-K 결과
        T_air: 기온 (°C)
        RH: 상대습도 (%)
        dem: DEM
        land_use: 토지이용
        geotransform: GDAL geotransform
        cloud_cover: 운량 (0-1)
        hour: 시각 (0-23)
        
    Returns:
        안개 위험도 결과 딕셔너리
    """
    model = FogProbabilityModel()
    
    weather = {
        'T_air': T_air,
        'RH': RH,
        'cloud_cover': cloud_cover,
        'hour': hour,
    }
    
    return model.calculate_fog_probability(
        klam_results, weather, dem, land_use, geotransform
    )


def fog_risk_level_to_text(level: int) -> str:
    """위험 등급을 텍스트로 변환."""
    levels = {
        0: "정상 (시정 양호)",
        1: "주의 (안개 가능)",
        2: "경고 (짙은 안개)",
        3: "위험 (농무)",
        4: "매우 위험 (초농무)",
    }
    return levels.get(level, "알 수 없음")
