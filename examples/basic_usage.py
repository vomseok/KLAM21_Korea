"""
KLAM21-K 사용 예제
==================
계절별 매개변수 조회, 토지피복 변환, 열손실 계산

실행: python examples/basic_usage.py
"""

import sys
sys.path.insert(0, '.')

import numpy as np
from klam21_korea.core import (
    get_korean_params,
    KoreanSeasonalParams,
    SEASONAL_ALPHA,
    KOREA_CLIMATE,
    GERMANY_CLIMATE,
    map_landcover_to_klam,
    get_heat_loss_array,
    LandUseClass,
    LAND_USE_PARAMS,
)


def example_1_seasonal_params():
    """예제 1: 계절별 매개변수 조회"""
    print("=" * 60)
    print("예제 1: 계절별 조정계수")
    print("=" * 60)
    
    for season in ['spring', 'summer', 'autumn', 'winter']:
        params = get_korean_params(season)
        print(params.summary())
        print()


def example_2_month_auto():
    """예제 2: 월 → 계절 자동 변환"""
    print("=" * 60)
    print("예제 2: 날짜 기반 자동 매개변수 설정")
    print("=" * 60)
    
    params = KoreanSeasonalParams()
    
    for month in [1, 4, 7, 10]:
        params.set_season_from_month(month)
        print(f"  {month}월 → α = {params.alpha:.2f}, "
              f"Pmax = {params.Pmax:.1f} W/m²")
    print()


def example_3_landcover():
    """예제 3: 토지피복지도 → KLAM 변환"""
    print("=" * 60)
    print("예제 3: 토지피복지도 → KLAM 토지이용 변환")
    print("=" * 60)
    
    # 가상의 5×5 토지피복 래스터 (환경부 중분류 코드)
    landcover = np.array([
        [310, 310, 310, 410, 410],  # 침엽수, 자연초지
        [310, 210, 210, 210, 420],  # 산림, 논, 인공초지
        [410, 210, 110, 110, 150],  # 초지, 논, 주거, 교통
        [710, 210, 110, 130, 150],  # 수역, 논, 주거, 상업, 교통
        [710, 710, 150, 130, 120],  # 수역, 교통, 상업, 공업
    ])
    
    # 여름(7월) 기준 변환
    klam_summer = map_landcover_to_klam(landcover, month=7)
    P_summer = get_heat_loss_array(klam_summer, Pmax=21.9)
    
    # 겨울(1월) 기준 변환
    klam_winter = map_landcover_to_klam(landcover, month=1)
    P_winter = get_heat_loss_array(klam_winter, Pmax=32.4)
    
    print(f"\n  여름 (7월, Pmax=21.9 W/m²) 열손실률:")
    print(f"  {np.array2string(P_summer, precision=1, floatmode='fixed')}")
    
    print(f"\n  겨울 (1월, Pmax=32.4 W/m²) 열손실률:")
    print(f"  {np.array2string(P_winter, precision=1, floatmode='fixed')}")
    
    # 논(210)의 계절 변화 확인
    paddy_summer = P_summer[1, 1]  # 논, 여름
    paddy_winter = P_winter[1, 1]  # 논, 겨울
    print(f"\n  논(210) 열손실률 변화:")
    print(f"    여름 (담수기): {paddy_summer:.1f} W/m² (a=0.17)")
    print(f"    겨울 (비담수기): {paddy_winter:.1f} W/m² (a=0.83)")
    print()


def example_4_climate_comparison():
    """예제 4: 한-독 기상 조건 비교"""
    print("=" * 60)
    print("예제 4: 한-독 기상 조건 비교 (1991-2020)")
    print("=" * 60)
    
    print(f"\n  {'계절':<6} {'한국 e':>7} {'독일 e':>7} {'한국 RH':>7} {'독일 RH':>7} {'α':>5}")
    print("  " + "-" * 42)
    for s in ['spring', 'summer', 'autumn', 'winter']:
        ke = KOREA_CLIMATE[s]['e']
        de = GERMANY_CLIMATE[s]['e']
        kr = KOREA_CLIMATE[s]['RH']
        dr = GERMANY_CLIMATE[s]['RH']
        a = SEASONAL_ALPHA[s]['alpha']
        sname = {'spring':'봄','summer':'여름','autumn':'가을','winter':'겨울'}[s]
        print(f"  {sname:<6} {ke:>6.1f}  {de:>6.1f}  {kr:>6}%  {dr:>6}%  {a:>5.2f}")
    print()


if __name__ == '__main__':
    example_1_seasonal_params()
    example_2_month_auto()
    example_3_landcover()
    example_4_climate_comparison()
