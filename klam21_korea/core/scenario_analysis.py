# -*- coding: utf-8 -*-
"""
KLAM21-K 계획평가 모듈 (시나리오 분석)
======================================

토지피복 변경에 따른 냉기류 변화 모의 및 비교 분석.

주요 기능:
- 현재 vs 계획 토지피복 시뮬레이션 비교
- 변경 영역 지정 (폴리곤/래스터)
- 결과 차이 시각화
- 영향 분석 보고서 생성

Author: KLAM21-K Development Team
Version: 3.14
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass
class ScenarioResult:
    """시나리오 시뮬레이션 결과."""
    name: str
    H: np.ndarray           # 냉기층 깊이 [m]
    H_eff: np.ndarray       # 유효 냉기층 깊이 [m]
    u: np.ndarray           # 동서 풍속 [m/s]
    v: np.ndarray           # 남북 풍속 [m/s]
    E: np.ndarray           # 열적자 [J/m²]
    T_deviation: np.ndarray # 온도편차 [K]
    wind_speed: np.ndarray  # 풍속 크기 [m/s]
    wind_dir: np.ndarray    # 풍향 [°]
    
    # 메타정보
    simulation_time: float = 0.0  # 시뮬레이션 시간 [h]
    landuse_array: np.ndarray = None
    
    def __post_init__(self):
        self.wind_speed = np.sqrt(self.u**2 + self.v**2)
        self.wind_dir = np.degrees(np.arctan2(self.u, self.v)) % 360


@dataclass
class ScenarioComparison:
    """시나리오 비교 결과."""
    baseline_name: str
    scenario_name: str
    
    # 차이 (시나리오 - 기준)
    delta_H: np.ndarray           # 냉기층 깊이 변화
    delta_H_eff: np.ndarray       # 유효 깊이 변화
    delta_wind_speed: np.ndarray  # 풍속 변화
    delta_T: np.ndarray           # 온도편차 변화
    
    # 변경 영역 마스크
    change_mask: np.ndarray = None
    
    # 통계
    stats: Dict[str, Any] = field(default_factory=dict)
    
    def calculate_stats(self):
        """통계 계산."""
        if self.change_mask is not None:
            # 변경 영역 내 통계
            area_delta_H = self.delta_H[self.change_mask]
            area_delta_wind = self.delta_wind_speed[self.change_mask]
            area_delta_T = self.delta_T[self.change_mask]
        else:
            area_delta_H = self.delta_H.flatten()
            area_delta_wind = self.delta_wind_speed.flatten()
            area_delta_T = self.delta_T.flatten()
        
        self.stats = {
            '냉기층_깊이_변화': {
                '평균': float(np.nanmean(area_delta_H)),
                '최대': float(np.nanmax(area_delta_H)),
                '최소': float(np.nanmin(area_delta_H)),
                '표준편차': float(np.nanstd(area_delta_H)),
            },
            '풍속_변화': {
                '평균': float(np.nanmean(area_delta_wind)),
                '최대': float(np.nanmax(area_delta_wind)),
                '최소': float(np.nanmin(area_delta_wind)),
            },
            '온도편차_변화': {
                '평균': float(np.nanmean(area_delta_T)),
                '최대': float(np.nanmax(area_delta_T)),
                '최소': float(np.nanmin(area_delta_T)),
            },
        }
        
        # 영향 판정
        avg_H_change = self.stats['냉기층_깊이_변화']['평균']
        avg_wind_change = self.stats['풍속_변화']['평균']
        
        if avg_H_change < -5:
            self.stats['영향_등급'] = '심각 (냉기류 크게 감소)'
        elif avg_H_change < -2:
            self.stats['영향_등급'] = '주의 (냉기류 감소)'
        elif avg_H_change > 2:
            self.stats['영향_등급'] = '양호 (냉기류 증가)'
        else:
            self.stats['영향_등급'] = '미미 (변화 적음)'
        
        return self.stats


class ScenarioAnalyzer:
    """계획평가 시나리오 분석기."""
    
    def __init__(self, model_class):
        """
        Args:
            model_class: KLAM21Model 클래스 (인스턴스 아님)
        """
        self.model_class = model_class
        self.scenarios: Dict[str, ScenarioResult] = {}
        self.comparisons: Dict[str, ScenarioComparison] = {}
        
        # 공통 설정
        self.dem = None
        self.geotransform = None
        self.grid_params = None
        self.env_profile = None
        self.season = None
        
    def set_base_terrain(self, dem: np.ndarray, geotransform: Tuple,
                         grid_params: Dict = None):
        """기본 지형 설정."""
        self.dem = dem
        self.geotransform = geotransform
        self.grid_params = grid_params or {
            'dx': abs(geotransform[1]),
            'dy': abs(geotransform[5]),
        }
    
    def set_environment(self, env_code: str = 'KR', season: str = 'autumn'):
        """분석 환경 설정."""
        from .constants import EnvironmentProfile
        self.env_profile = EnvironmentProfile.get_profile(env_code)
        self.season = season
    
    def run_scenario(self, name: str, landuse_array: np.ndarray,
                     simulation_hours: float = 4.0,
                     env_code: str = None) -> ScenarioResult:
        """
        시나리오 시뮬레이션 실행.
        
        Args:
            name: 시나리오 이름
            landuse_array: 토지이용 배열
            simulation_hours: 시뮬레이션 시간 [h]
            env_code: 환경 코드 (None이면 기본값 사용)
            
        Returns:
            ScenarioResult: 시뮬레이션 결과
        """
        if self.dem is None:
            raise ValueError("기본 지형이 설정되지 않았습니다. set_base_terrain()을 먼저 호출하세요.")
        
        logger.info(f"시나리오 '{name}' 시뮬레이션 시작...")
        
        # 환경 프로필
        if env_code:
            from .constants import EnvironmentProfile
            profile = EnvironmentProfile.get_profile(env_code)
        else:
            profile = self.env_profile or {'code': 'KR'}
        
        # 계절 파라미터
        season_params = profile.get('seasons', {}).get(
            self.season or 'autumn',
            {'DT0': 3.5, 'T0': 288.0, 'P_MAX': 35.0, 'duration': 10}
        )
        
        # 모델 생성 및 실행
        try:
            from .klam21_model import KLAM21Model
            
            model = KLAM21Model(
                dem=self.dem,
                landuse=landuse_array,
                geotransform=self.geotransform,
                season=season_params,
            )
            
            # 환경별 파라미터 적용
            if 'gravity_factor' in profile:
                model.gravity_factor = profile['gravity_factor']
            if 'regional_wind_factor' in profile:
                model.regional_wind_factor = profile['regional_wind_factor']
            
            # 시뮬레이션 실행
            results = model.run(total_time=simulation_hours * 3600)
            
            # 결과 저장
            scenario_result = ScenarioResult(
                name=name,
                H=results['H'].copy(),
                H_eff=results['H_eff'].copy(),
                u=results['u'].copy(),
                v=results['v'].copy(),
                E=results['E'].copy(),
                T_deviation=results.get('T_deviation', np.zeros_like(self.dem)),
                wind_speed=np.sqrt(results['u']**2 + results['v']**2),
                wind_dir=np.degrees(np.arctan2(results['u'], results['v'])) % 360,
                simulation_time=simulation_hours,
                landuse_array=landuse_array.copy(),
            )
            
            self.scenarios[name] = scenario_result
            logger.info(f"시나리오 '{name}' 완료")
            
            return scenario_result
            
        except Exception as e:
            logger.error(f"시나리오 '{name}' 실행 실패: {e}")
            raise
    
    def compare_scenarios(self, baseline_name: str, scenario_name: str,
                          change_mask: np.ndarray = None) -> ScenarioComparison:
        """
        두 시나리오 비교.
        
        Args:
            baseline_name: 기준 시나리오 이름
            scenario_name: 비교 시나리오 이름
            change_mask: 변경 영역 마스크 (True = 변경된 셀)
            
        Returns:
            ScenarioComparison: 비교 결과
        """
        if baseline_name not in self.scenarios:
            raise ValueError(f"기준 시나리오 '{baseline_name}'이 없습니다.")
        if scenario_name not in self.scenarios:
            raise ValueError(f"비교 시나리오 '{scenario_name}'이 없습니다.")
        
        base = self.scenarios[baseline_name]
        scen = self.scenarios[scenario_name]
        
        # 토지피복 변경 영역 자동 감지
        if change_mask is None and base.landuse_array is not None:
            change_mask = base.landuse_array != scen.landuse_array
        
        comparison = ScenarioComparison(
            baseline_name=baseline_name,
            scenario_name=scenario_name,
            delta_H=scen.H - base.H,
            delta_H_eff=scen.H_eff - base.H_eff,
            delta_wind_speed=scen.wind_speed - base.wind_speed,
            delta_T=scen.T_deviation - base.T_deviation,
            change_mask=change_mask,
        )
        
        comparison.calculate_stats()
        
        key = f"{baseline_name}_vs_{scenario_name}"
        self.comparisons[key] = comparison
        
        return comparison
    
    def create_development_scenario(self, base_landuse: np.ndarray,
                                     change_polygons: List[Dict],
                                     new_landuse_code: int) -> np.ndarray:
        """
        개발 시나리오 토지피복 생성.
        
        Args:
            base_landuse: 기준 토지피복 배열
            change_polygons: 변경 영역 폴리곤 리스트
                [{'coords': [(x1,y1), (x2,y2), ...], 'code': 2}, ...]
            new_landuse_code: 새 토지피복 코드 (모든 폴리곤에 동일 적용)
            
        Returns:
            변경된 토지피복 배열
        """
        from matplotlib.path import Path
        
        new_landuse = base_landuse.copy()
        ny, nx = base_landuse.shape
        
        # 좌표 그리드 생성
        if self.geotransform:
            x_coords = self.geotransform[0] + np.arange(nx) * self.geotransform[1]
            y_coords = self.geotransform[3] + np.arange(ny) * self.geotransform[5]
        else:
            x_coords = np.arange(nx)
            y_coords = np.arange(ny)
        
        xx, yy = np.meshgrid(x_coords, y_coords)
        points = np.column_stack([xx.ravel(), yy.ravel()])
        
        for poly_info in change_polygons:
            coords = poly_info.get('coords', [])
            code = poly_info.get('code', new_landuse_code)
            
            if len(coords) >= 3:
                path = Path(coords)
                mask = path.contains_points(points).reshape(ny, nx)
                new_landuse[mask] = code
        
        return new_landuse
    
    def create_raster_scenario(self, base_landuse: np.ndarray,
                                change_raster: np.ndarray,
                                change_value: int = None) -> np.ndarray:
        """
        래스터 기반 시나리오 생성.
        
        Args:
            base_landuse: 기준 토지피복
            change_raster: 변경 영역 래스터 (0이 아닌 값이 변경 영역)
            change_value: 변경될 토지피복 코드 (None이면 change_raster 값 사용)
            
        Returns:
            변경된 토지피복 배열
        """
        new_landuse = base_landuse.copy()
        
        if change_value is not None:
            mask = change_raster > 0
            new_landuse[mask] = change_value
        else:
            # change_raster의 값을 직접 사용
            mask = change_raster > 0
            new_landuse[mask] = change_raster[mask]
        
        return new_landuse
    
    def generate_report(self, comparison_key: str = None) -> str:
        """
        분석 보고서 생성.
        
        Args:
            comparison_key: 비교 키 (None이면 모든 비교 포함)
            
        Returns:
            Markdown 형식 보고서
        """
        report = []
        report.append("# KLAM21-K 계획평가 보고서")
        report.append(f"\n생성일시: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        
        # 분석 환경
        if self.env_profile:
            report.append("## 분석 환경")
            report.append(f"- 환경 프로필: {self.env_profile.get('name', 'N/A')}")
            report.append(f"- 계절: {self.season}")
            report.append("")
        
        # 시나리오 목록
        report.append("## 시나리오 목록")
        for name, result in self.scenarios.items():
            report.append(f"- **{name}**: {result.simulation_time}시간 시뮬레이션")
        report.append("")
        
        # 비교 결과
        comparisons = self.comparisons
        if comparison_key:
            comparisons = {comparison_key: self.comparisons.get(comparison_key)}
        
        for key, comp in comparisons.items():
            if comp is None:
                continue
                
            report.append(f"## 비교: {comp.baseline_name} → {comp.scenario_name}")
            report.append("")
            
            stats = comp.stats
            
            # 영향 등급
            report.append(f"### 영향 등급: **{stats.get('영향_등급', 'N/A')}**")
            report.append("")
            
            # 상세 통계
            report.append("### 상세 분석")
            report.append("")
            
            # 냉기층 변화
            h_stats = stats.get('냉기층_깊이_변화', {})
            report.append("#### 냉기층 깊이 변화")
            report.append(f"- 평균: {h_stats.get('평균', 0):.2f} m")
            report.append(f"- 최대: {h_stats.get('최대', 0):.2f} m")
            report.append(f"- 최소: {h_stats.get('최소', 0):.2f} m")
            report.append("")
            
            # 풍속 변화
            w_stats = stats.get('풍속_변화', {})
            report.append("#### 풍속 변화")
            report.append(f"- 평균: {w_stats.get('평균', 0):.3f} m/s")
            report.append(f"- 최대: {w_stats.get('최대', 0):.3f} m/s")
            report.append("")
            
            # 온도 변화
            t_stats = stats.get('온도편차_변화', {})
            report.append("#### 온도편차 변화")
            report.append(f"- 평균: {t_stats.get('평균', 0):.2f} K")
            report.append(f"- 최대: {t_stats.get('최대', 0):.2f} K")
            report.append("")
        
        # 결론
        report.append("## 결론 및 권고사항")
        report.append("")
        report.append("*(자동 분석 결과를 바탕으로 전문가 검토 필요)*")
        report.append("")
        
        return "\n".join(report)


# ═══════════════════════════════════════════════════════════════════════════
# 유틸리티 함수
# ═══════════════════════════════════════════════════════════════════════════

def quick_compare(dem: np.ndarray, 
                  landuse_current: np.ndarray,
                  landuse_planned: np.ndarray,
                  geotransform: Tuple,
                  env_code: str = 'KR',
                  simulation_hours: float = 4.0) -> ScenarioComparison:
    """
    빠른 현재/계획 비교.
    
    Args:
        dem: 수치표고모형
        landuse_current: 현재 토지피복
        landuse_planned: 계획 토지피복
        geotransform: 지오트랜스폼
        env_code: 환경 코드 ('KR' 또는 'DE')
        simulation_hours: 시뮬레이션 시간
        
    Returns:
        ScenarioComparison: 비교 결과
    """
    from .klam21_model import KLAM21Model
    
    analyzer = ScenarioAnalyzer(KLAM21Model)
    analyzer.set_base_terrain(dem, geotransform)
    analyzer.set_environment(env_code)
    
    # 시뮬레이션 실행
    analyzer.run_scenario('현재', landuse_current, simulation_hours)
    analyzer.run_scenario('계획', landuse_planned, simulation_hours)
    
    # 비교
    comparison = analyzer.compare_scenarios('현재', '계획')
    
    return comparison
