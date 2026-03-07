"""
KLAM_21-K v4.0.0 Verification Tests
=====================================
Ensures all parameter values match KOSAE manuscript v11 exactly.
Run: python -m pytest test_v4_verification.py -v
  or: python test_v4_verification.py
"""

import sys
sys.path.insert(0, '/home/claude/klam21k_v4')

import numpy as np
from klam21_korea.core import (
    KoreanSeasonalParams, get_korean_params,
    SEASONAL_ALPHA, KOREA_CLIMATE, GERMANY_CLIMATE,
    LandUseClass, LAND_USE_PARAMS, LANDCOVER_TO_KLAM,
    map_landcover_to_klam, get_a_array, get_heat_loss_array,
)


def test_seasonal_alpha_values():
    """Test α values match manuscript v11 Table 3."""
    expected = {'spring': 1.00, 'summer': 0.73, 'autumn': 0.95, 'winter': 1.08}
    for season, alpha in expected.items():
        assert SEASONAL_ALPHA[season]['alpha'] == alpha, \
            f"{season}: expected α={alpha}, got {SEASONAL_ALPHA[season]['alpha']}"
    print("✓ α values match manuscript Table 3")


def test_pmax_values():
    """Test Pmax = α × 30 matches manuscript v11 Table 4."""
    expected_pmax = {'spring': 30.0, 'summer': 21.9, 'autumn': 28.5, 'winter': 32.4}
    for season, pmax in expected_pmax.items():
        params = get_korean_params(season)
        assert abs(params.Pmax - pmax) < 0.1, \
            f"{season}: expected Pmax={pmax}, got {params.Pmax}"
    print("✓ Pmax values match manuscript Table 4")


def test_scaling_impact():
    """Test scaling impact matches manuscript v11 Table 4."""
    expected = {
        'spring': {'dPmax': 0, 'dH': 0.0, 'dv': 0.0},
        'summer': {'dPmax': -27, 'dH': -18.9, 'dv': -10.0},
        'autumn': {'dPmax': -5, 'dH': -3.4, 'dv': -1.7},
        'winter': {'dPmax': 8, 'dH': 5.3, 'dv': 2.6},
    }
    for season, exp in expected.items():
        params = get_korean_params(season)
        impact = params.get_scaling_impact()
        assert abs(impact['delta_Pmax_pct'] - exp['dPmax']) < 1.0, \
            f"{season} ΔPmax: expected {exp['dPmax']}, got {impact['delta_Pmax_pct']:.1f}"
        assert abs(impact['delta_H_pct'] - exp['dH']) < 0.5, \
            f"{season} ΔH: expected {exp['dH']}, got {impact['delta_H_pct']:.1f}"
        assert abs(impact['delta_v_pct'] - exp['dv']) < 0.5, \
            f"{season} Δv: expected {exp['dv']}, got {impact['delta_v_pct']:.1f}"
    print("✓ Scaling impacts match manuscript Table 4")


def test_climate_data_completeness():
    """Test climate data represents 360-month complete normals."""
    assert KOREA_CLIMATE['n_months'] == 360, "Korea data incomplete"
    assert GERMANY_CLIMATE['n_months'] == 360, "Germany data incomplete"
    assert KOREA_CLIMATE['period'] == '1991-2020'
    assert GERMANY_CLIMATE['period'] == '1991-2020'
    print("✓ Climate data completeness verified (360/360 months)")


def test_korea_climate_values():
    """Test Korean climate values match KMA ASOS 119 data."""
    kr = KOREA_CLIMATE
    # Verified values from KMA CSV
    assert kr['summer']['T'] == 24.5
    assert kr['summer']['e'] == 23.4
    assert kr['summer']['RH'] == 76
    assert kr['winter']['e'] == 3.9
    assert kr['winter']['Tmin'] == -5.1
    print("✓ Korean climate values match KMA ASOS 119")


def test_germany_climate_values():
    """Test German climate values match DWD 01420 data."""
    de = GERMANY_CLIMATE
    assert de['summer']['T'] == 19.7
    assert de['summer']['e'] == 14.5
    assert de['winter']['e'] == 6.4
    assert de['winter']['Tmin'] == -0.2
    print("✓ German climate values match DWD 01420")


def test_alpha_derivation():
    """Independently verify α from raw climate data."""
    sigma = 5.67e-8; eps_s = 0.95
    def brunt(e): return 0.52 + 0.065 * np.sqrt(e)
    
    for season in ['spring', 'summer', 'autumn', 'winter']:
        ke = KOREA_CLIMATE[season]['e']
        de = GERMANY_CLIMATE[season]['e']
        kTmin = KOREA_CLIMATE[season]['Tmin']
        dTmin = GERMANY_CLIMATE[season]['Tmin']
        
        ea_kr = brunt(ke); ea_de = brunt(de)
        
        # Controlled (288/285K)
        Lc_kr = eps_s*sigma*288**4 - ea_kr*sigma*285**4
        Lc_de = eps_s*sigma*288**4 - ea_de*sigma*285**4
        ctrl = Lc_kr / Lc_de
        
        # Realistic
        kTs = round(kTmin + 275.15); kTa = kTs - 3
        dTs = round(dTmin + 275.15); dTa = dTs - 3
        Lr_kr = eps_s*sigma*kTs**4 - ea_kr*sigma*kTa**4
        Lr_de = eps_s*sigma*dTs**4 - ea_de*sigma*dTa**4
        real = Lr_kr / Lr_de
        
        alpha_calc = round((ctrl + real) / 2, 2)
        alpha_stored = SEASONAL_ALPHA[season]['alpha']
        
        assert alpha_calc == alpha_stored, \
            f"{season}: calculated α={alpha_calc}, stored α={alpha_stored}"
    
    print("✓ α values independently verified from raw climate data")


def test_landcover_mapping():
    """Test land cover code → KLAM class mapping."""
    assert LANDCOVER_TO_KLAM[210] == LandUseClass.RICE_PADDY_WET
    assert LANDCOVER_TO_KLAM[310] == LandUseClass.FOREST
    assert LANDCOVER_TO_KLAM[120] == LandUseClass.DENSE_URBAN
    assert LANDCOVER_TO_KLAM[710] == LandUseClass.WATER
    assert len(LANDCOVER_TO_KLAM) == 21  # 22 subcategories minus 1 (대분류 없음)
    print("✓ Land cover mapping verified (21 subcategories)")


def test_rice_paddy_seasonal():
    """Test rice paddy seasonal switching."""
    lc = np.array([[210, 310], [110, 710]])
    
    # Summer (month 7): rice paddy should be WET
    result_summer = map_landcover_to_klam(lc, month=7)
    assert result_summer[0, 0] == LandUseClass.RICE_PADDY_WET
    
    # Winter (month 1): rice paddy should be DRY
    result_winter = map_landcover_to_klam(lc, month=1)
    assert result_winter[0, 0] == LandUseClass.RICE_PADDY_DRY
    
    print("✓ Rice paddy seasonal switching verified")


def test_a_values():
    """Test key a values match manuscript Table 5."""
    assert LAND_USE_PARAMS[LandUseClass.OPEN_SPACE].a == 1.00
    assert LAND_USE_PARAMS[LandUseClass.FOREST].a == 0.56
    assert LAND_USE_PARAMS[LandUseClass.RICE_PADDY_WET].a == 0.17
    assert LAND_USE_PARAMS[LandUseClass.RICE_PADDY_DRY].a == 0.83
    assert LAND_USE_PARAMS[LandUseClass.APARTMENT].a == 0.15
    assert LAND_USE_PARAMS[LandUseClass.WATER].a == 0.00
    print("✓ Land-use a values match manuscript Table 5")


def test_heat_loss_array():
    """Test spatial heat loss calculation."""
    klam = np.array([
        [LandUseClass.OPEN_SPACE, LandUseClass.FOREST],
        [LandUseClass.WATER, LandUseClass.RESIDENTIAL],
    ])
    
    # Summer Pmax = 21.9
    P = get_heat_loss_array(klam, Pmax=21.9)
    assert abs(P[0, 0] - 21.9) < 0.01  # open space: a=1.00
    assert abs(P[0, 1] - 21.9 * 0.56) < 0.1  # forest: a=0.56
    assert P[1, 0] == 0.0  # water: a=0.00
    print("✓ Heat loss array calculation verified")


def test_month_to_season():
    """Test automatic month → season mapping."""
    params = KoreanSeasonalParams()
    
    params.set_season_from_month(7)
    assert params.alpha == 0.73  # summer
    
    params.set_season_from_month(1)
    assert params.alpha == 1.08  # winter
    
    params.set_season_from_month(4)
    assert params.alpha == 1.00  # spring
    
    params.set_season_from_month(10)
    assert params.alpha == 0.95  # autumn
    
    print("✓ Month-to-season mapping verified")


# =============================================================================
# Run all tests
# =============================================================================
if __name__ == '__main__':
    print("=" * 60)
    print("KLAM21-K v4.0.0 Verification Suite")
    print("=" * 60)
    
    tests = [
        test_seasonal_alpha_values,
        test_pmax_values,
        test_scaling_impact,
        test_climate_data_completeness,
        test_korea_climate_values,
        test_germany_climate_values,
        test_alpha_derivation,
        test_landcover_mapping,
        test_rice_paddy_seasonal,
        test_a_values,
        test_heat_loss_array,
        test_month_to_season,
    ]
    
    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"✗ FAILED: {test.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ ERROR: {test.__name__}: {e}")
            failed += 1
    
    print()
    print(f"Results: {passed}/{passed+failed} passed")
    if failed == 0:
        print("ALL TESTS PASSED ✓")
    else:
        print(f"{failed} TESTS FAILED ✗")
