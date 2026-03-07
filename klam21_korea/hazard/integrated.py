"""
integrated.py - 통합 위험도 분석 모델

안개 발생 가능성과 도로 결빙 위험도를 결합하여
종합 위험도를 분석하고 보고서를 생성.

5단계 위험도 기준 (국제 표준 기반):

결빙 위험도 (FHWA, UK Met Office, DWD):
  Level 1 (안전):    노면온도 ≥ 3°C    - 결빙 위험 없음
  Level 2 (주의):    0°C ≤ 노면온도 < 3°C  - 서리 주의
  Level 3 (경계):    -3°C ≤ 노면온도 < 0°C - 결빙 가능
  Level 4 (위험):    -5°C ≤ 노면온도 < -3°C - 결빙 발생
  Level 5 (심각):    노면온도 < -5°C   - 블랙아이스

안개 위험도 (WMO, NOAA, KMA):
  Level 1 (안전):    시정 > 5km 또는 RH < 70%
  Level 2 (주의):    시정 2-5km 또는 70% ≤ RH < 80%
  Level 3 (경계):    시정 1-2km 또는 80% ≤ RH < 90%
  Level 4 (위험):    시정 0.5-1km 또는 90% ≤ RH < 95%
  Level 5 (심각):    시정 < 0.5km 또는 RH ≥ 95%

Author: KLAM21-K Development Team
Version: 2.0.0
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging

from .fog_model import FogProbabilityModel, FogConditions
from .road_ice_model import RoadIcingModel, IcingConditions, RoadNetworkAnalyzer

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# 5단계 위험도 기준 (국제 표준)
# ═══════════════════════════════════════════════════════════════════════════

# 결빙 위험도 기준 - FHWA Road Weather Management
ICING_LEVELS = {
    1: {'name': '안전', 'color': '#2ecc71', 'temp_min': 3.0, 'temp_max': 999, 'emoji': '🟢'},
    2: {'name': '주의', 'color': '#f1c40f', 'temp_min': 0.0, 'temp_max': 3.0, 'emoji': '🟡'},
    3: {'name': '경계', 'color': '#e67e22', 'temp_min': -3.0, 'temp_max': 0.0, 'emoji': '🟠'},
    4: {'name': '위험', 'color': '#e74c3c', 'temp_min': -5.0, 'temp_max': -3.0, 'emoji': '🔴'},
    5: {'name': '심각', 'color': '#8e44ad', 'temp_min': -999, 'temp_max': -5.0, 'emoji': '🟣'},
}

# 안개 위험도 기준 - WMO/NOAA Visibility Standards
FOG_LEVELS = {
    1: {'name': '안전', 'color': '#2ecc71', 'vis_min': 5000, 'rh_max': 70, 'emoji': '🟢'},
    2: {'name': '주의', 'color': '#f1c40f', 'vis_min': 2000, 'rh_max': 80, 'emoji': '🟡'},
    3: {'name': '경계', 'color': '#e67e22', 'vis_min': 1000, 'rh_max': 90, 'emoji': '🟠'},
    4: {'name': '위험', 'color': '#e74c3c', 'vis_min': 500, 'rh_max': 95, 'emoji': '🔴'},
    5: {'name': '심각', 'color': '#8e44ad', 'vis_min': 0, 'rh_max': 100, 'emoji': '🟣'},
}


def classify_icing_level(surface_temp: np.ndarray) -> np.ndarray:
    """
    노면온도 기반 결빙 위험도 5단계 분류.
    
    참고: FHWA Road Weather Management, UK Met Office Winter Road Hazards
    
    Args:
        surface_temp: 노면온도 배열 [°C]
    
    Returns:
        위험도 등급 배열 (1-5)
    """
    level = np.ones_like(surface_temp, dtype=np.int8)  # 기본: Level 1
    level = np.where(surface_temp < 3.0, 2, level)    # 주의
    level = np.where(surface_temp < 0.0, 3, level)    # 경계
    level = np.where(surface_temp < -3.0, 4, level)   # 위험
    level = np.where(surface_temp < -5.0, 5, level)   # 심각
    return level


def classify_fog_level(visibility: np.ndarray = None, 
                       humidity: np.ndarray = None) -> np.ndarray:
    """
    시정/습도 기반 안개 위험도 5단계 분류.
    
    참고: WMO Visibility Classes, NOAA Fog Definitions
    
    Args:
        visibility: 시정 배열 [m]
        humidity: 상대습도 배열 [%]
    
    Returns:
        위험도 등급 배열 (1-5)
    """
    if visibility is not None:
        level = np.ones_like(visibility, dtype=np.int8)
        level = np.where(visibility < 5000, 2, level)   # 주의
        level = np.where(visibility < 2000, 3, level)   # 경계
        level = np.where(visibility < 1000, 4, level)   # 위험
        level = np.where(visibility < 500, 5, level)    # 심각
    elif humidity is not None:
        level = np.ones_like(humidity, dtype=np.int8)
        level = np.where(humidity >= 70, 2, level)      # 주의
        level = np.where(humidity >= 80, 3, level)      # 경계
        level = np.where(humidity >= 90, 4, level)      # 위험
        level = np.where(humidity >= 95, 5, level)      # 심각
    else:
        raise ValueError("visibility 또는 humidity 중 하나 필요")
    
    return level


def get_level_statistics(level_array: np.ndarray, 
                        pixel_area_m2: float) -> Dict:
    """
    각 위험도 등급별 통계 계산.
    
    Args:
        level_array: 위험도 등급 배열 (1-5)
        pixel_area_m2: 픽셀 면적 [m²]
    
    Returns:
        등급별 면적, 비율 등
    """
    total_pixels = level_array.size
    stats = {}
    
    for lvl in range(1, 6):
        count = np.sum(level_array == lvl)
        area_km2 = count * pixel_area_m2 / 1e6
        ratio = count / total_pixels * 100
        stats[lvl] = {
            'count': int(count),
            'area_km2': area_km2,
            'ratio_pct': ratio
        }
    
    return stats


@dataclass
class HazardReport:
    """위험도 분석 보고서."""
    
    # 시간 정보
    analysis_time: datetime = field(default_factory=datetime.now)
    forecast_hours: List[int] = field(default_factory=list)
    
    # 전체 통계
    max_fog_risk: float = 0.0
    max_icing_risk: float = 0.0
    max_combined_risk: float = 0.0
    
    # 위험 면적 (m²)
    fog_warning_area: float = 0.0
    fog_alert_area: float = 0.0
    icing_warning_area: float = 0.0
    icing_alert_area: float = 0.0
    
    # 핫스팟
    fog_hotspots: List[Dict] = field(default_factory=list)
    icing_hotspots: List[Dict] = field(default_factory=list)
    
    # 시계열 최대값
    hourly_max_fog: List[float] = field(default_factory=list)
    hourly_max_icing: List[float] = field(default_factory=list)
    
    # 5단계 위험도 통계 (국제 표준)
    icing_level_stats: Optional[Dict] = None
    fog_level_stats: Optional[Dict] = None
    
    # 노면온도 통계
    surface_temp_min: float = 0.0
    surface_temp_max: float = 0.0
    surface_temp_mean: float = 0.0
    
    # 상세 데이터 (선택적)
    detailed_results: Optional[Dict] = None
    
    def to_dict(self) -> Dict:
        """딕셔너리로 변환."""
        return {
            'analysis_time': self.analysis_time.isoformat(),
            'max_fog_risk': self.max_fog_risk,
            'max_icing_risk': self.max_icing_risk,
            'max_combined_risk': self.max_combined_risk,
            'fog_warning_area_km2': self.fog_warning_area / 1e6,
            'fog_alert_area_km2': self.fog_alert_area / 1e6,
            'icing_warning_area_km2': self.icing_warning_area / 1e6,
            'icing_alert_area_km2': self.icing_alert_area / 1e6,
            'fog_hotspots': self.fog_hotspots[:10],
            'icing_hotspots': self.icing_hotspots[:10],
            'hourly_max_fog': self.hourly_max_fog,
            'hourly_max_icing': self.hourly_max_icing,
        }
    
    def to_text(self) -> str:
        """텍스트 보고서 생성 (5단계 위험도 포함)."""
        lines = [
            "=" * 60,
            "🌫️ 안개/결빙 위험도 분석 보고서",
            "=" * 60,
            f"분석 시간: {self.analysis_time.strftime('%Y-%m-%d %H:%M')}",
            "",
            "━━━ 전체 요약 ━━━",
            f"  최대 안개 위험도: {self.max_fog_risk:.1f}%",
            f"  최대 결빙 위험도: {self.max_icing_risk:.1f}%",
            f"  최대 복합 위험도: {self.max_combined_risk:.1f}%",
            "",
            "━━━ 노면 온도 분포 ━━━",
            f"  최저온도: {self.surface_temp_min:.1f}°C",
            f"  평균온도: {self.surface_temp_mean:.1f}°C",
            f"  최고온도: {self.surface_temp_max:.1f}°C",
        ]
        
        # 5단계 결빙 위험도
        if self.icing_level_stats:
            lines.append("")
            lines.append("━━━ 🧊 결빙 위험도 5단계 (FHWA/UK Met Office 기준) ━━━")
            for lvl in range(1, 6):
                info = ICING_LEVELS[lvl]
                stats = self.icing_level_stats.get(lvl, {})
                ratio = stats.get('ratio_pct', 0)
                area = stats.get('area_km2', 0)
                lines.append(f"  {info['emoji']} Level {lvl} ({info['name']}): {ratio:.1f}% 면적 ({area:.2f} km²)")
        
        # 5단계 안개 위험도
        if self.fog_level_stats:
            lines.append("")
            lines.append("━━━ 🌫️ 안개 위험도 5단계 (WMO/NOAA 기준) ━━━")
            for lvl in range(1, 6):
                info = FOG_LEVELS[lvl]
                stats = self.fog_level_stats.get(lvl, {})
                ratio = stats.get('ratio_pct', 0)
                area = stats.get('area_km2', 0)
                lines.append(f"  {info['emoji']} Level {lvl} ({info['name']}): {ratio:.1f}% 면적 ({area:.2f} km²)")
        
        lines.append("")
        lines.append("━━━ 위험 면적 요약 ━━━")
        lines.append(f"  안개 경고 (>60%): {self.fog_warning_area / 1e6:.2f} km²")
        lines.append(f"  안개 주의보 (>80%): {self.fog_alert_area / 1e6:.2f} km²")
        lines.append(f"  결빙 경고 (>60%): {self.icing_warning_area / 1e6:.2f} km²")
        lines.append(f"  결빙 주의보 (>80%): {self.icing_alert_area / 1e6:.2f} km²")
        
        if self.fog_hotspots:
            lines.append("")
            lines.append("━━━ 안개 위험 핫스팟 (상위 5개) ━━━")
            for i, hs in enumerate(self.fog_hotspots[:5], 1):
                lines.append(
                    f"  {i}. ({hs['x']:.0f}, {hs['y']:.0f}) - "
                    f"위험도 {hs['risk']:.1f}%"
                )
        
        if self.icing_hotspots:
            lines.append("")
            lines.append("━━━ 결빙 위험 핫스팟 (상위 5개) ━━━")
            for i, hs in enumerate(self.icing_hotspots[:5], 1):
                lines.append(
                    f"  {i}. ({hs['x']:.0f}, {hs['y']:.0f}) - "
                    f"위험도 {hs['risk']:.1f}%"
                )
        
        lines.append("")
        lines.append("━━━ 위험도 기준 설명 ━━━")
        lines.append("  결빙: Level 1(≥3°C), 2(0~3°C), 3(-3~0°C), 4(-5~-3°C), 5(<-5°C)")
        lines.append("  안개: Level 1(RH<70%), 2(70~80%), 3(80~90%), 4(90~95%), 5(≥95%)")
        lines.append("")
        lines.append("=" * 60)
        
        return "\n".join(lines)
    
    def to_html(self) -> str:
        """HTML 보고서 생성."""
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>안개/결빙 위험도 분석 보고서</title>
    <style>
        body {{ font-family: 'Malgun Gothic', sans-serif; margin: 20px; }}
        h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        .summary {{ background: #ecf0f1; padding: 15px; border-radius: 8px; }}
        .warning {{ color: #e74c3c; font-weight: bold; }}
        .caution {{ color: #f39c12; font-weight: bold; }}
        .safe {{ color: #27ae60; }}
        table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
        th, td {{ border: 1px solid #bdc3c7; padding: 8px; text-align: left; }}
        th {{ background: #3498db; color: white; }}
        tr:nth-child(even) {{ background: #f2f2f2; }}
        .risk-high {{ background: #e74c3c; color: white; }}
        .risk-medium {{ background: #f39c12; color: white; }}
        .risk-low {{ background: #27ae60; color: white; }}
    </style>
</head>
<body>
    <h1>🌫️ 안개/결빙 위험도 분석 보고서</h1>
    <p>분석 시간: {self.analysis_time.strftime('%Y-%m-%d %H:%M')}</p>
    
    <div class="summary">
        <h2>📊 전체 요약</h2>
        <table>
            <tr>
                <th>항목</th>
                <th>최대 위험도</th>
                <th>상태</th>
            </tr>
            <tr>
                <td>안개</td>
                <td>{self.max_fog_risk:.1f}%</td>
                <td class="{self._risk_class(self.max_fog_risk)}">{self._risk_text(self.max_fog_risk)}</td>
            </tr>
            <tr>
                <td>도로 결빙</td>
                <td>{self.max_icing_risk:.1f}%</td>
                <td class="{self._risk_class(self.max_icing_risk)}">{self._risk_text(self.max_icing_risk)}</td>
            </tr>
            <tr>
                <td>복합 위험</td>
                <td>{self.max_combined_risk:.1f}%</td>
                <td class="{self._risk_class(self.max_combined_risk)}">{self._risk_text(self.max_combined_risk)}</td>
            </tr>
        </table>
    </div>
    
    <h2>📍 위험 면적</h2>
    <table>
        <tr>
            <th>위험 유형</th>
            <th>경고 (>60%)</th>
            <th>주의보 (>80%)</th>
        </tr>
        <tr>
            <td>안개</td>
            <td>{self.fog_warning_area / 1e6:.2f} km²</td>
            <td>{self.fog_alert_area / 1e6:.2f} km²</td>
        </tr>
        <tr>
            <td>도로 결빙</td>
            <td>{self.icing_warning_area / 1e6:.2f} km²</td>
            <td>{self.icing_alert_area / 1e6:.2f} km²</td>
        </tr>
    </table>
    
    {self._hotspots_html()}
    
    <p style="color: #7f8c8d; font-size: 12px; margin-top: 40px;">
        KLAM21-K 한국형 냉기류 모델 기반 분석
    </p>
</body>
</html>
        """
        return html
    
    def _risk_class(self, risk: float) -> str:
        if risk >= 80:
            return 'risk-high'
        elif risk >= 60:
            return 'risk-medium'
        else:
            return 'risk-low'
    
    def _risk_text(self, risk: float) -> str:
        if risk >= 80:
            return '⚠️ 위험'
        elif risk >= 60:
            return '⚡ 경고'
        elif risk >= 40:
            return '⚡ 주의'
        else:
            return '✅ 양호'
    
    def _hotspots_html(self) -> str:
        html = ""
        
        if self.fog_hotspots:
            html += "<h2>🌫️ 안개 위험 핫스팟</h2><table>"
            html += "<tr><th>#</th><th>위치 (X, Y)</th><th>위험도</th></tr>"
            for i, hs in enumerate(self.fog_hotspots[:5], 1):
                html += f"<tr><td>{i}</td><td>({hs['x']:.0f}, {hs['y']:.0f})</td>"
                html += f"<td class='{self._risk_class(hs['risk'])}'>{hs['risk']:.1f}%</td></tr>"
            html += "</table>"
        
        if self.icing_hotspots:
            html += "<h2>🧊 결빙 위험 핫스팟</h2><table>"
            html += "<tr><th>#</th><th>위치 (X, Y)</th><th>위험도</th></tr>"
            for i, hs in enumerate(self.icing_hotspots[:5], 1):
                html += f"<tr><td>{i}</td><td>({hs['x']:.0f}, {hs['y']:.0f})</td>"
                html += f"<td class='{self._risk_class(hs['risk'])}'>{hs['risk']:.1f}%</td></tr>"
            html += "</table>"
        
        return html


class IntegratedHazardModel:
    """
    통합 위험도 분석 모델.
    
    KLAM21-K 냉기류 결과와 기상 조건을 결합하여
    안개 및 도로 결빙 위험도를 동시에 분석.
    """
    
    def __init__(self,
                 fog_conditions: Optional[FogConditions] = None,
                 icing_conditions: Optional[IcingConditions] = None):
        """
        Args:
            fog_conditions: 안개 발생 조건 임계값
            icing_conditions: 결빙 발생 조건 임계값
        """
        self.fog_model = FogProbabilityModel(fog_conditions)
        self.icing_model = RoadIcingModel(icing_conditions)
    
    def analyze(self,
                klam_results: Dict[str, np.ndarray],
                weather: Dict[str, Any],
                dem: np.ndarray,
                land_use: np.ndarray,
                geotransform: Tuple[float, ...],
                road_mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        통합 위험도 분석 + 5단계 위험도 분류.
        
        Args:
            klam_results: KLAM21-K 시뮬레이션 결과
            weather: 기상 조건
            dem: 수치표고모델
            land_use: 토지이용 코드
            geotransform: GDAL geotransform
            road_mask: 도로 영역 마스크
            
        Returns:
            {
                'fog': 안개 분석 결과,
                'icing': 결빙 분석 결과,
                'combined_risk': 복합 위험도,
                'priority_zones': 우선 대응 구역,
                'icing_level': 결빙 5단계 등급 배열,
                'fog_level': 안개 5단계 등급 배열,
                'icing_level_stats': 결빙 등급별 통계,
                'fog_level_stats': 안개 등급별 통계,
            }
        """
        # 안개 분석
        fog_result = self.fog_model.calculate_fog_probability(
            klam_results, weather, dem, land_use, geotransform
        )
        
        # 결빙 분석
        icing_result = self.icing_model.calculate_icing_risk(
            klam_results, weather, dem, land_use,
            road_mask=road_mask, geotransform=geotransform
        )
        
        # 복합 위험도 (안개 + 결빙이 동시에 발생하면 더 위험)
        combined_risk = self._calculate_combined_risk(
            fog_result['fog_probability'],
            icing_result['icing_risk']
        )
        
        # 우선 대응 구역 식별
        priority_zones = self._identify_priority_zones(
            combined_risk, fog_result, icing_result, geotransform
        )
        
        # ═══ 5단계 위험도 분류 (국제 표준 기준) ═══
        pixel_area = abs(geotransform[1] * geotransform[5])
        
        # 결빙 5단계 분류
        surface_temp = icing_result.get('surface_temp', np.zeros_like(dem))
        icing_level = classify_icing_level(surface_temp)
        icing_level_stats = get_level_statistics(icing_level, pixel_area)
        
        # 안개 5단계 분류 (시정 또는 습도 기반)
        visibility = fog_result.get('visibility_estimate', None)
        if visibility is not None:
            fog_level = classify_fog_level(visibility=visibility)
        else:
            # 시정 없으면 습도 기반
            rh_grid = np.full_like(dem, weather.get('RH', 80))
            fog_level = classify_fog_level(humidity=rh_grid)
        fog_level_stats = get_level_statistics(fog_level, pixel_area)
        
        return {
            'fog': fog_result,
            'icing': icing_result,
            'combined_risk': combined_risk,
            'priority_zones': priority_zones,
            # 5단계 위험도 추가
            'icing_level': icing_level,
            'fog_level': fog_level,
            'icing_level_stats': icing_level_stats,
            'fog_level_stats': fog_level_stats,
            'surface_temp': surface_temp,
        }
    
    def analyze_timeseries(self,
                          klam_results_series: List[Dict[str, np.ndarray]],
                          weather_series: List[Dict[str, Any]],
                          dem: np.ndarray,
                          land_use: np.ndarray,
                          geotransform: Tuple[float, ...],
                          road_mask: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
        """
        시계열 위험도 분석.
        
        Args:
            klam_results_series: KLAM21-K 결과 시계열
            weather_series: 기상 조건 시계열
            dem, land_use, geotransform: 공간 데이터
            road_mask: 도로 마스크
            
        Returns:
            각 시간대별 분석 결과 리스트
        """
        results = []
        
        for klam_result, weather in zip(klam_results_series, weather_series):
            result = self.analyze(
                klam_result, weather, dem, land_use, 
                geotransform, road_mask
            )
            result['time'] = weather.get('time', weather.get('hour', 0))
            results.append(result)
        
        return results
    
    def generate_report(self,
                        analysis_results: Dict[str, Any],
                        geotransform: Tuple[float, ...]) -> HazardReport:
        """
        분석 결과로부터 보고서 생성 (5단계 위험도 포함).
        
        Args:
            analysis_results: analyze() 반환값
            geotransform: GDAL geotransform
            
        Returns:
            HazardReport 객체
        """
        fog = analysis_results['fog']
        icing = analysis_results['icing']
        combined = analysis_results['combined_risk']
        
        pixel_area = abs(geotransform[1] * geotransform[5])
        
        report = HazardReport()
        
        # 최대 위험도
        report.max_fog_risk = float(np.nanmax(fog['fog_probability']))
        report.max_icing_risk = float(np.nanmax(icing['icing_risk']))
        report.max_combined_risk = float(np.nanmax(combined))
        
        # 위험 면적
        report.fog_warning_area = float(np.sum(fog['fog_probability'] > 60) * pixel_area)
        report.fog_alert_area = float(np.sum(fog['fog_probability'] > 80) * pixel_area)
        report.icing_warning_area = float(np.sum(icing['icing_risk'] > 60) * pixel_area)
        report.icing_alert_area = float(np.sum(icing['icing_risk'] > 80) * pixel_area)
        
        # 핫스팟
        report.fog_hotspots = self._find_hotspots(
            fog['fog_probability'], geotransform, threshold=70
        )
        report.icing_hotspots = self._find_hotspots(
            icing['icing_risk'], geotransform, threshold=70
        )
        
        # ═══ 5단계 위험도 통계 추가 ═══
        if 'icing_level_stats' in analysis_results:
            report.icing_level_stats = analysis_results['icing_level_stats']
        
        if 'fog_level_stats' in analysis_results:
            report.fog_level_stats = analysis_results['fog_level_stats']
        
        # 노면온도 통계
        if 'surface_temp' in analysis_results:
            surface_temp = analysis_results['surface_temp']
            report.surface_temp_min = float(np.nanmin(surface_temp))
            report.surface_temp_max = float(np.nanmax(surface_temp))
            report.surface_temp_mean = float(np.nanmean(surface_temp))
        elif 'icing' in analysis_results and 'surface_temp' in analysis_results['icing']:
            surface_temp = analysis_results['icing']['surface_temp']
            report.surface_temp_min = float(np.nanmin(surface_temp))
            report.surface_temp_max = float(np.nanmax(surface_temp))
            report.surface_temp_mean = float(np.nanmean(surface_temp))
        
        report.detailed_results = analysis_results
        
        return report
    
    def _calculate_combined_risk(self,
                                 fog_risk: np.ndarray,
                                 icing_risk: np.ndarray) -> np.ndarray:
        """
        복합 위험도 계산.
        
        안개와 결빙이 동시에 발생하면 시너지 효과.
        """
        # 기본: 최대값
        combined = np.maximum(fog_risk, icing_risk)
        
        # 둘 다 높으면 추가 위험
        both_high = (fog_risk > 50) & (icing_risk > 50)
        synergy = np.minimum(fog_risk, icing_risk) * 0.3
        combined[both_high] += synergy[both_high]
        
        return np.clip(combined, 0, 100)
    
    def _identify_priority_zones(self,
                                 combined_risk: np.ndarray,
                                 fog_result: Dict,
                                 icing_result: Dict,
                                 geotransform: Tuple[float, ...]) -> List[Dict]:
        """우선 대응 구역 식별."""
        from scipy import ndimage
        
        # 고위험 영역 레이블링
        high_risk = combined_risk > 70
        labeled, num_features = ndimage.label(high_risk)
        
        zones = []
        for i in range(1, num_features + 1):
            region = labeled == i
            if np.sum(region) < 10:  # 너무 작은 영역 제외
                continue
            
            # 중심점
            center_y, center_x = ndimage.center_of_mass(region)
            x = geotransform[0] + center_x * geotransform[1]
            y = geotransform[3] + center_y * geotransform[5]
            
            # 영역 통계
            max_risk = float(np.max(combined_risk[region]))
            area = float(np.sum(region) * abs(geotransform[1] * geotransform[5]))
            
            # 주요 위험 유형
            fog_in_region = fog_result['fog_probability'][region]
            ice_in_region = icing_result['icing_risk'][region]
            
            if np.mean(fog_in_region) > np.mean(ice_in_region):
                primary_hazard = 'fog'
            else:
                primary_hazard = 'icing'
            
            zones.append({
                'x': x, 'y': y,
                'max_risk': max_risk,
                'area_m2': area,
                'primary_hazard': primary_hazard,
                'avg_fog_risk': float(np.mean(fog_in_region)),
                'avg_icing_risk': float(np.mean(ice_in_region)),
            })
        
        # 위험도 순 정렬
        zones.sort(key=lambda z: z['max_risk'], reverse=True)
        
        return zones[:20]
    
    def _find_hotspots(self,
                      risk_array: np.ndarray,
                      geotransform: Tuple[float, ...],
                      threshold: float = 70) -> List[Dict]:
        """위험 핫스팟 탐지."""
        from scipy import ndimage
        
        high_risk = risk_array > threshold
        labeled, num_features = ndimage.label(high_risk)
        
        hotspots = []
        for i in range(1, num_features + 1):
            region = labeled == i
            if np.sum(region) == 0:
                continue
            
            center_y, center_x = ndimage.center_of_mass(region)
            x = geotransform[0] + center_x * geotransform[1]
            y = geotransform[3] + center_y * geotransform[5]
            
            hotspots.append({
                'x': x, 'y': y,
                'risk': float(np.max(risk_array[region])),
                'area_m2': float(np.sum(region) * abs(geotransform[1] * geotransform[5])),
            })
        
        hotspots.sort(key=lambda h: h['risk'], reverse=True)
        return hotspots


# ═══════════════════════════════════════════════════════════════════════
# 편의 함수
# ═══════════════════════════════════════════════════════════════════════

def generate_hazard_report(klam_results: Dict[str, np.ndarray],
                           weather: Dict[str, Any],
                           dem: np.ndarray,
                           land_use: np.ndarray,
                           geotransform: Tuple[float, ...],
                           output_format: str = 'text') -> str:
    """
    간편 위험도 보고서 생성.
    
    Args:
        klam_results: KLAM21-K 결과
        weather: 기상 조건
        dem, land_use, geotransform: 공간 데이터
        output_format: 'text' 또는 'html'
        
    Returns:
        보고서 문자열
    """
    model = IntegratedHazardModel()
    
    result = model.analyze(
        klam_results, weather, dem, land_use, geotransform
    )
    
    report = model.generate_report(result, geotransform)
    
    if output_format == 'html':
        return report.to_html()
    else:
        return report.to_text()


def create_weather_conditions(T_air: float,
                             RH: float,
                             hour: int = 4,
                             cloud_cover: float = 0.2,
                             precip: float = 0.0,
                             wind_speed: float = 1.0) -> Dict[str, Any]:
    """
    기상 조건 딕셔너리 생성 헬퍼.
    
    Args:
        T_air: 기온 (°C)
        RH: 상대습도 (%)
        hour: 시각 (0-23)
        cloud_cover: 운량 (0-1)
        precip: 강수량 (mm/h)
        wind_speed: 풍속 (m/s)
        
    Returns:
        기상 조건 딕셔너리
    """
    return {
        'T_air': T_air,
        'RH': RH,
        'hour': hour,
        'cloud_cover': cloud_cover,
        'precip': precip,
        'wind_speed': wind_speed,
    }
