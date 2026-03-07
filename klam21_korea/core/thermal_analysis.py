# -*- coding: utf-8 -*-
"""
KLAM21-K Thermal Analysis Module
위성자료 기반 열환경 분석 및 냉각 시뮬레이션 연동

지원 위성:
- Landsat 8/9: Band 10 (TIRS1, 10.6-11.2 µm)
- Landsat 5/7: Band 6 (TIR, 10.4-12.5 µm)
- Sentinel-3: SLSTR LST 제품
- ASTER: TIR 밴드
- MODIS: LST 제품

기능:
1. DN → 복사휘도(Radiance) → 휘도온도(Brightness Temperature) 변환
2. 방사율 보정을 통한 지표면 온도(LST) 계산
3. 도시열섬(UHI) 강도 분석
4. 초기 가열 상태에서 냉각 시뮬레이션 연동
"""

import numpy as np
from osgeo import gdal
from typing import Dict, Tuple, Optional, List, Any
from dataclasses import dataclass
from enum import Enum
import os


class SatelliteType(Enum):
    """지원 위성 유형"""
    LANDSAT_8_9 = "landsat89"
    LANDSAT_5_7 = "landsat57"
    SENTINEL_3 = "sentinel3"
    ASTER = "aster"
    MODIS = "modis"
    CUSTOM = "custom"


@dataclass
class ThermalBandParams:
    """열적외선 밴드 파라미터"""
    satellite: SatelliteType
    band_number: int
    k1: float  # 열복사 상수 K1 (W/(m²·sr·µm))
    k2: float  # 열복사 상수 K2 (K)
    ml: float  # Radiance multiplicative scaling factor
    al: float  # Radiance additive scaling factor
    wavelength: float  # 중심 파장 (µm)


# 위성별 열적외선 밴드 파라미터
THERMAL_PARAMS = {
    SatelliteType.LANDSAT_8_9: ThermalBandParams(
        satellite=SatelliteType.LANDSAT_8_9,
        band_number=10,
        k1=774.8853,  # Landsat 8 Band 10
        k2=1321.0789,
        ml=0.0003342,
        al=0.1,
        wavelength=10.9
    ),
    SatelliteType.LANDSAT_5_7: ThermalBandParams(
        satellite=SatelliteType.LANDSAT_5_7,
        band_number=6,
        k1=607.76,  # Landsat 5 TM
        k2=1260.56,
        ml=0.055375,
        al=1.18243,
        wavelength=11.45
    ),
}

# 토지피복 유형별 방사율 (NDVI 기반 보정 전 기본값)
EMISSIVITY_BY_LANDUSE = {
    # 한국 토지피복 분류 체계 기반
    1: 0.92,   # 시가화건조지역 (도심)
    2: 0.93,   # 시가화건조지역 (주거)
    3: 0.98,   # 산림 (활엽수림)
    4: 0.97,   # 산림 (침엽수림)
    5: 0.97,   # 산림 (혼효림)
    6: 0.985,  # 초지
    7: 0.96,   # 습지
    8: 0.98,   # 나지
    9: 0.99,   # 수역
    10: 0.985, # 농경지 (논)
    11: 0.97,  # 농경지 (밭)
    12: 0.91,  # 공업지역
    13: 0.93,  # 상업지역
    14: 0.985, # 공원녹지
    15: 0.92,  # 교통시설
    16: 0.91,  # 기타 불투수면
}


class ThermalAnalyzer:
    """
    위성 열적외선 자료 분석 및 LST 계산 클래스
    """
    
    def __init__(self, satellite_type: SatelliteType = SatelliteType.LANDSAT_8_9):
        self.satellite_type = satellite_type
        self.params = THERMAL_PARAMS.get(satellite_type)
        self.lst = None
        self.brightness_temp = None
        self.radiance = None
        self.uhi_intensity = None
        
    def load_thermal_band(self, raster_path: str, band_index: int = 1) -> Tuple[np.ndarray, tuple, str]:
        """
        열적외선 밴드 로드
        
        Args:
            raster_path: 래스터 파일 경로
            band_index: 밴드 인덱스 (1부터 시작)
            
        Returns:
            tuple: (data, geotransform, projection)
        """
        ds = gdal.Open(raster_path)
        if ds is None:
            raise ValueError(f"래스터 파일을 열 수 없습니다: {raster_path}")
        
        band = ds.GetRasterBand(band_index)
        data = band.ReadAsArray().astype(np.float64)
        nodata = band.GetNoDataValue()
        
        if nodata is not None:
            data = np.where(data == nodata, np.nan, data)
        
        gt = ds.GetGeoTransform()
        proj = ds.GetProjection()
        
        ds = None
        return data, gt, proj
    
    def dn_to_radiance(self, dn: np.ndarray, ml: float = None, al: float = None) -> np.ndarray:
        """
        DN(Digital Number)을 복사휘도(Radiance)로 변환
        
        L = ML * DN + AL
        
        Args:
            dn: DN 값 배열
            ml: Multiplicative scaling factor
            al: Additive scaling factor
        """
        if ml is None:
            ml = self.params.ml
        if al is None:
            al = self.params.al
            
        self.radiance = ml * dn + al
        return self.radiance
    
    def radiance_to_brightness_temp(self, radiance: np.ndarray = None,
                                     k1: float = None, k2: float = None) -> np.ndarray:
        """
        복사휘도를 휘도온도(Brightness Temperature)로 변환
        
        BT = K2 / ln(K1/L + 1)
        
        Args:
            radiance: 복사휘도 배열
            k1, k2: 열복사 상수
            
        Returns:
            np.ndarray: 휘도온도 (Kelvin)
        """
        if radiance is None:
            radiance = self.radiance
        if k1 is None:
            k1 = self.params.k1
        if k2 is None:
            k2 = self.params.k2
        
        # 0 이하 값 처리
        radiance = np.where(radiance > 0, radiance, np.nan)
        
        self.brightness_temp = k2 / np.log(k1 / radiance + 1)
        return self.brightness_temp
    
    def calculate_emissivity_from_ndvi(self, ndvi: np.ndarray,
                                        pv_method: str = 'valor') -> np.ndarray:
        """
        NDVI 기반 방사율 계산
        
        Args:
            ndvi: NDVI 배열 (-1 ~ 1)
            pv_method: 식생비율 계산 방법 ('valor', 'carlson')
            
        Returns:
            np.ndarray: 방사율 배열
        """
        # NDVI 경계값
        ndvi_s = 0.2   # 토양 NDVI
        ndvi_v = 0.5   # 식생 NDVI
        
        # 방사율 기본값
        eps_s = 0.97   # 토양 방사율
        eps_v = 0.99   # 식생 방사율
        
        # 식생비율 (Pv) 계산
        pv = np.clip((ndvi - ndvi_s) / (ndvi_v - ndvi_s), 0, 1) ** 2
        
        # 방사율 계산 (Sobrino et al., 2004)
        emissivity = np.where(
            ndvi < ndvi_s,
            eps_s,
            np.where(
                ndvi > ndvi_v,
                eps_v,
                eps_s + (eps_v - eps_s) * pv + 0.005 * (1 - pv)
            )
        )
        
        return emissivity
    
    def calculate_emissivity_from_landuse(self, landuse: np.ndarray) -> np.ndarray:
        """
        토지피복 분류 기반 방사율 계산
        
        Args:
            landuse: 토지피복 분류 배열
            
        Returns:
            np.ndarray: 방사율 배열
        """
        emissivity = np.zeros_like(landuse, dtype=np.float64)
        
        for lu_code, eps in EMISSIVITY_BY_LANDUSE.items():
            emissivity = np.where(landuse == lu_code, eps, emissivity)
        
        # 미분류 영역 기본값
        emissivity = np.where(emissivity == 0, 0.95, emissivity)
        
        return emissivity
    
    def brightness_temp_to_lst(self, bt: np.ndarray = None,
                                emissivity: np.ndarray = None,
                                wavelength: float = None) -> np.ndarray:
        """
        휘도온도를 지표면 온도(LST)로 변환 (방사율 보정)
        
        Planck 함수 기반 단순화 공식:
        LST = BT / (1 + (λ * BT / ρ) * ln(ε))
        
        ρ = h * c / σ = 1.438 × 10^-2 m·K
        
        Args:
            bt: 휘도온도 (Kelvin)
            emissivity: 방사율 배열
            wavelength: 밴드 중심 파장 (µm)
            
        Returns:
            np.ndarray: LST (Kelvin)
        """
        if bt is None:
            bt = self.brightness_temp
        if wavelength is None:
            wavelength = self.params.wavelength
        
        # 상수
        rho = 1.438e-2  # m·K
        lambda_m = wavelength * 1e-6  # µm → m
        
        # LST 계산
        with np.errstate(divide='ignore', invalid='ignore'):
            ln_eps = np.log(emissivity)
            self.lst = bt / (1 + (lambda_m * bt / rho) * ln_eps)
        
        return self.lst
    
    def calculate_lst_complete(self, thermal_band_path: str,
                                landuse: np.ndarray = None,
                                ndvi: np.ndarray = None,
                                band_index: int = 1,
                                custom_params: Dict = None) -> Dict[str, Any]:
        """
        전체 LST 계산 파이프라인
        
        Args:
            thermal_band_path: 열적외선 밴드 파일 경로
            landuse: 토지피복 배열 (방사율 계산용)
            ndvi: NDVI 배열 (방사율 계산용, 토지피복보다 우선)
            band_index: 밴드 인덱스
            custom_params: 사용자 정의 파라미터 (ml, al, k1, k2)
            
        Returns:
            dict: LST, 휘도온도, 통계 등
        """
        # 1. 열적외선 밴드 로드
        dn, gt, proj = self.load_thermal_band(thermal_band_path, band_index)
        
        # 2. 파라미터 설정
        if custom_params:
            ml = custom_params.get('ml', self.params.ml)
            al = custom_params.get('al', self.params.al)
            k1 = custom_params.get('k1', self.params.k1)
            k2 = custom_params.get('k2', self.params.k2)
        else:
            ml, al, k1, k2 = self.params.ml, self.params.al, self.params.k1, self.params.k2
        
        # 3. DN → Radiance → Brightness Temperature
        radiance = self.dn_to_radiance(dn, ml, al)
        bt = self.radiance_to_brightness_temp(radiance, k1, k2)
        
        # 4. 방사율 계산
        if ndvi is not None:
            emissivity = self.calculate_emissivity_from_ndvi(ndvi)
        elif landuse is not None:
            emissivity = self.calculate_emissivity_from_landuse(landuse)
        else:
            emissivity = np.full_like(dn, 0.95)  # 기본값
        
        # 5. LST 계산
        lst = self.brightness_temp_to_lst(bt, emissivity)
        
        # 6. 단위 변환 (Kelvin → Celsius)
        lst_celsius = lst - 273.15
        bt_celsius = bt - 273.15
        
        # 7. 통계 계산
        valid_mask = ~np.isnan(lst_celsius)
        
        return {
            'lst_kelvin': lst,
            'lst_celsius': lst_celsius,
            'brightness_temp_kelvin': bt,
            'brightness_temp_celsius': bt_celsius,
            'radiance': radiance,
            'emissivity': emissivity,
            'geotransform': gt,
            'projection': proj,
            'statistics': {
                'lst_min': np.nanmin(lst_celsius),
                'lst_max': np.nanmax(lst_celsius),
                'lst_mean': np.nanmean(lst_celsius),
                'lst_std': np.nanstd(lst_celsius),
                'valid_pixels': np.sum(valid_mask),
                'total_pixels': lst.size
            }
        }
    
    def calculate_uhi_intensity(self, lst_celsius: np.ndarray,
                                 landuse: np.ndarray,
                                 rural_codes: List[int] = [3, 4, 5, 10, 11],
                                 urban_codes: List[int] = [1, 2, 12, 13]) -> Dict[str, Any]:
        """
        도시열섬(UHI) 강도 계산
        
        Args:
            lst_celsius: LST (섭씨)
            landuse: 토지피복 분류
            rural_codes: 교외(농촌) 지역 토지피복 코드
            urban_codes: 도시 지역 토지피복 코드
            
        Returns:
            dict: UHI 강도 및 통계
        """
        # 도시/교외 마스크
        urban_mask = np.isin(landuse, urban_codes)
        rural_mask = np.isin(landuse, rural_codes)
        
        # 평균 온도
        urban_mean = np.nanmean(lst_celsius[urban_mask])
        rural_mean = np.nanmean(lst_celsius[rural_mask])
        
        # UHI 강도
        uhi_intensity = urban_mean - rural_mean
        
        # 픽셀별 UHI 강도 (교외 평균 대비)
        self.uhi_intensity = lst_celsius - rural_mean
        
        return {
            'uhi_intensity': uhi_intensity,
            'urban_mean_temp': urban_mean,
            'rural_mean_temp': rural_mean,
            'uhi_map': self.uhi_intensity,
            'urban_pixels': np.sum(urban_mask),
            'rural_pixels': np.sum(rural_mask)
        }


class ThermalCoolingIntegrator:
    """
    열환경 분석 결과와 KLAM21-K 냉각 시뮬레이션 연동 클래스
    """
    
    def __init__(self, thermal_analyzer: ThermalAnalyzer):
        self.thermal = thermal_analyzer
        self.initial_heat_deficit = None
        self.cooling_potential = None
    
    def lst_to_initial_heat_deficit(self, lst_celsius: np.ndarray,
                                     reference_temp: float = None,
                                     layer_depth: float = 50.0,
                                     cp: float = 1004.0,
                                     rho: float = 1.225) -> np.ndarray:
        """
        LST를 초기 열적자(가열 상태)로 변환
        
        가열 상태: LST가 기준온도보다 높으면 양(+)의 열적자 → 냉각 필요
        
        Args:
            lst_celsius: 지표면 온도 (섭씨)
            reference_temp: 기준 온도 (None이면 영역 평균)
            layer_depth: 가상 대기층 두께 (m)
            cp: 정압비열 (J/kg/K)
            rho: 공기밀도 (kg/m³)
            
        Returns:
            np.ndarray: 초기 열적자 (J/m², 양수=가열, 음수=이미 냉각됨)
        """
        if reference_temp is None:
            reference_temp = np.nanmean(lst_celsius)
        
        # 온도 편차 (양수 = 기준보다 따뜻함)
        delta_t = lst_celsius - reference_temp
        
        # 열적자 계산 (양수 = 냉각 필요, 음수 = 이미 차가움)
        # E = ρ * cp * ΔT * H
        self.initial_heat_deficit = rho * cp * delta_t * layer_depth
        
        return self.initial_heat_deficit
    
    def calculate_cooling_potential(self, lst_celsius: np.ndarray,
                                      landuse: np.ndarray,
                                      cold_source_codes: List[int] = [3, 4, 5, 6, 9, 14],
                                      search_radius: int = 10) -> np.ndarray:
        """
        냉기 생성 잠재력 계산
        
        냉기원(산림, 수역, 녹지) 주변 지역의 냉각 잠재력 평가
        
        Args:
            lst_celsius: LST
            landuse: 토지피복
            cold_source_codes: 냉기원 토지피복 코드
            search_radius: 탐색 반경 (셀)
            
        Returns:
            np.ndarray: 냉각 잠재력 지수 (0-1)
        """
        from scipy import ndimage
        
        # 냉기원 마스크
        cold_source = np.isin(landuse, cold_source_codes).astype(float)
        
        # 냉기원 온도
        cold_temp = np.where(cold_source > 0, lst_celsius, np.nan)
        mean_cold_temp = np.nanmean(cold_temp)
        
        # 냉기원 거리장
        cold_source_inv = 1 - cold_source
        distance = ndimage.distance_transform_edt(cold_source_inv)
        
        # 거리 기반 냉각 잠재력 (가까울수록 높음)
        distance_factor = np.exp(-distance / search_radius)
        
        # 온도차 기반 냉각 잠재력
        temp_diff = lst_celsius - mean_cold_temp
        temp_factor = np.clip(temp_diff / 10.0, 0, 1)  # 10도 차이에서 최대
        
        # 종합 냉각 잠재력
        self.cooling_potential = distance_factor * temp_factor
        
        return self.cooling_potential
    
    def create_initial_conditions_for_klam21(self, lst_celsius: np.ndarray,
                                              dem: np.ndarray,
                                              landuse: np.ndarray,
                                              evening_cooling_rate: float = 2.0,
                                              hours_since_max_temp: float = 3.0) -> Dict[str, np.ndarray]:
        """
        KLAM21-K 시뮬레이션을 위한 초기 조건 생성
        
        일몰 시점의 열적 상태를 추정하여 초기 조건으로 제공
        
        Args:
            lst_celsius: 낮 시간대 LST
            dem: 지형고도
            landuse: 토지피복
            evening_cooling_rate: 저녁 냉각률 (K/hour)
            hours_since_max_temp: 최고기온 이후 경과시간 (시간)
            
        Returns:
            dict: KLAM21-K 초기 조건
        """
        # 일몰 시점 추정 온도
        evening_temp = lst_celsius - evening_cooling_rate * hours_since_max_temp
        
        # 고도 보정 (기온감률 6.5°C/km)
        lapse_rate = 6.5 / 1000  # K/m
        min_elevation = np.nanmin(dem)
        elevation_correction = lapse_rate * (dem - min_elevation)
        
        # 고도 보정된 온도
        evening_temp_corrected = evening_temp - elevation_correction
        
        # 기준 온도 (최저 지점의 예상 온도)
        reference_temp = np.nanmin(evening_temp_corrected) - 3.0  # 야간 최저 예상
        
        # 초기 열적자
        initial_E = self.lst_to_initial_heat_deficit(
            evening_temp_corrected,
            reference_temp=reference_temp,
            layer_depth=30.0
        )
        
        # 초기 냉기층 깊이 추정 (아직 냉기층이 얕은 상태)
        initial_H = np.full_like(dem, 5.0)  # 5m 얕은 초기층
        
        # 온도가 이미 낮은 지역은 냉기층이 더 두꺼울 수 있음
        cold_areas = evening_temp_corrected < np.nanpercentile(evening_temp_corrected, 25)
        initial_H = np.where(cold_areas, 10.0, initial_H)
        
        return {
            'initial_E': np.clip(initial_E, 0, None),  # 음수 열적자는 0으로
            'initial_H': initial_H,
            'evening_temperature': evening_temp_corrected,
            'reference_temperature': reference_temp,
            'cooling_potential': self.calculate_cooling_potential(lst_celsius, landuse),
            'thermal_anomaly': lst_celsius - np.nanmean(lst_celsius)
        }


def detect_satellite_type(raster_path: str) -> SatelliteType:
    """
    래스터 메타데이터에서 위성 유형 자동 감지
    """
    ds = gdal.Open(raster_path)
    if ds is None:
        return SatelliteType.CUSTOM
    
    metadata = ds.GetMetadata()
    description = ds.GetDescription().lower()
    
    ds = None
    
    # 파일명/메타데이터로 위성 유형 판별
    if 'lc08' in description or 'lc09' in description or 'landsat_8' in str(metadata).lower():
        return SatelliteType.LANDSAT_8_9
    elif 'lt05' in description or 'le07' in description:
        return SatelliteType.LANDSAT_5_7
    elif 'sentinel-3' in description or 'slstr' in str(metadata).lower():
        return SatelliteType.SENTINEL_3
    elif 'aster' in description:
        return SatelliteType.ASTER
    elif 'mod11' in description or 'myd11' in description:
        return SatelliteType.MODIS
    
    return SatelliteType.CUSTOM


def get_thermal_analysis_summary(lst_result: Dict, uhi_result: Dict = None) -> str:
    """
    열환경 분석 결과 요약 텍스트 생성
    """
    stats = lst_result['statistics']
    
    summary = f"""🌡️ 열환경 분석 결과
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
지표면 온도 (LST):
  최저: {stats['lst_min']:.1f}°C
  최고: {stats['lst_max']:.1f}°C
  평균: {stats['lst_mean']:.1f}°C
  표준편차: {stats['lst_std']:.1f}°C
  유효 픽셀: {stats['valid_pixels']:,}개
"""
    
    if uhi_result:
        summary += f"""
도시열섬 (UHI) 강도:
  도시-교외 온도차: {uhi_result['uhi_intensity']:.1f}°C
  도시 평균: {uhi_result['urban_mean_temp']:.1f}°C
  교외 평균: {uhi_result['rural_mean_temp']:.1f}°C
━━━━━━━━━━━━━━━━━━━━━━━━━━━━"""
    else:
        summary += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    
    return summary
