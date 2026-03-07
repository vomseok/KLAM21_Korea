"""
KLAM_21-K Korean Seasonal Adjustment Parameters
================================================
Verified seasonal adjustment factors (α) for adapting KLAM_21 to
Korean monsoon climate conditions.

Based on:
  - Stefan-Boltzmann / Brunt radiative cooling comparison
  - Korea: KMA ASOS 119 (Suwon), 1991-2020 climate normals
  - Germany: DWD 01420 (Frankfurt), 1991-2020 daily KL averages
  
Reference:
  Kwon, Y. (2026). Parameter adjustment rationale for adapting KLAM_21
  to Korean climate. KOSAE (submitted).

Version: 4.0.0 (2026-03-07)
  - Complete recalculation with verified KMA/DWD observational data
  - Previous versions used estimated values; v4 uses 360-month 
    complete climate normals from both stations

Changelog:
  v4.0.0: α = (1.00, 0.73, 0.95, 1.08) from verified data
  v3.x:   α = (1.04, 0.77, 1.01, 1.11) from estimated data [DEPRECATED]
  v1.x:   α = (1.00, 0.81, 1.12, 1.25) from preliminary analysis [DEPRECATED]
"""

from dataclasses import dataclass, field
from typing import Dict, Optional
import warnings


# =============================================================================
# Verified Climate Data (1991-2020, 30-year complete)
# =============================================================================

# Korea: KMA ASOS 119 (Suwon)
# Source: Korea Meteorological Administration Open Data Portal
#         (https://data.kma.go.kr), accessed 2026-03-07
# Variables: monthly mean temperature, mean minimum temperature,
#           mean vapor pressure, mean relative humidity,
#           mean ground surface temperature
KOREA_CLIMATE = {
    'station': 'KMA ASOS 119 (Suwon)',
    'period': '1991-2020',
    'n_months': 360,
    'spring': {'T': 11.7, 'Tmin': 6.4, 'e': 9.1, 'RH': 64, 'Tg': 13.0},
    'summer': {'T': 24.5, 'Tmin': 20.9, 'e': 23.4, 'RH': 76, 'Tg': 26.2},
    'autumn': {'T': 14.4, 'Tmin': 9.7, 'e': 12.5, 'RH': 70, 'Tg': 14.8},
    'winter': {'T': -0.6, 'Tmin': -5.1, 'e': 3.9, 'RH': 63, 'Tg': -0.1},
}

# Germany: DWD 01420 (Frankfurt/Main-Flughafen, WMO 10637)
# Source: DWD Climate Data Center, daily KL observations
#         (https://opendata.dwd.de/.../daily/kl/historical/)
#         Monthly averages computed from daily values.
#         Accessed 2026-03-07
GERMANY_CLIMATE = {
    'station': 'DWD 01420 (Frankfurt, WMO 10637)',
    'period': '1991-2020',
    'n_months': 360,
    'spring': {'T': 11.0, 'Tmin': 5.6, 'e': 8.8, 'RH': 67},
    'summer': {'T': 19.7, 'Tmin': 14.0, 'e': 14.5, 'RH': 65},
    'autumn': {'T': 10.8, 'Tmin': 6.9, 'e': 10.6, 'RH': 80},
    'winter': {'T': 2.8, 'Tmin': -0.2, 'e': 6.4, 'RH': 82},
}


# =============================================================================
# Verified Seasonal Adjustment Factors
# =============================================================================

# Derivation method:
#   εa = 0.52 + 0.065·√e  (Brunt, 1932)
#   L* = εs·σ·Ts⁴ - εa·σ·Ta⁴  (net longwave radiation loss)
#   Ts = Tmin + 275.15 K  (nocturnal surface temp ≈ mean min + 2K)
#   Ta = Ts - 3 K  (surface-air temperature difference)
#
#   Controlled comparison: fixed Ts=288K, Ta=285K (isolates vapor effect)
#   Realistic comparison: seasonal Ts, Ta (combined vapor + temp effect)
#   α = (controlled_ratio + realistic_ratio) / 2
#
# Sensitivity to Ts method:
#   Using ground temperature (Tg) instead of Tmin+2K: α varies ±0.02-0.04
#   Physical direction (summer/autumn < 1, winter > 1) is robust.

SEASONAL_ALPHA = {
    'spring': {
        'alpha': 1.00,       # (0.988 + 1.002) / 2 = 0.995 → 1.00
        'alpha_raw': 0.995,
        'ctrl_ratio': 0.988,
        'real_ratio': 1.002,
        'physical_rationale': 'Near-equivalent conditions between Korea and Germany',
    },
    'summer': {
        'alpha': 0.73,       # (0.700 + 0.766) / 2 = 0.733 → 0.73
        'alpha_raw': 0.733,
        'ctrl_ratio': 0.700,
        'real_ratio': 0.766,
        'physical_rationale': 'Monsoon humidity suppresses radiative cooling (Korea e=23.4 >> Germany e=14.5 hPa)',
    },
    'autumn': {
        'alpha': 0.95,       # (0.930 + 0.969) / 2 = 0.949 → 0.95
        'alpha_raw': 0.949,
        'ctrl_ratio': 0.930,
        'real_ratio': 0.969,
        'physical_rationale': 'Post-monsoon residual vapor suppresses cooling (Korea e=12.5 > Germany e=10.6 hPa)',
    },
    'winter': {
        'alpha': 1.08,       # (1.118 + 1.040) / 2 = 1.079 → 1.08
        'alpha_raw': 1.079,
        'ctrl_ratio': 1.118,
        'real_ratio': 1.040,
        'physical_rationale': 'Siberian anticyclone dryness enhances cooling (Korea e=3.9 << Germany e=6.4 hPa)',
    },
}


# =============================================================================
# Seasonal Parameters Dataclass
# =============================================================================

@dataclass
class KoreanSeasonalParams:
    """
    Korean seasonal adjustment parameters for KLAM_21-K.
    
    The adjustment factors (α) scale the German base Pmax (30 W/m²)
    to Korean conditions:
        Pmax_Korea = α × Pmax_Germany
    
    Verified against:
        - KMA ASOS 119 (Suwon) 1991-2020 monthly climate data (360 months)
        - DWD 01420 (Frankfurt) 1991-2020 daily climate data (360 months)
    
    Physical basis:
        Net longwave radiation comparison using Brunt (1932) emissivity
        formula with observed vapor pressure and temperature data.
    """
    
    # German base values (KLAM_21 original)
    Pmax_base: float = 30.0      # W/m² (Sievers, 2005)
    DeltaT0_base: float = 3.0    # K
    
    # Korean seasonal parameters
    SEASONAL_PARAMS: Dict = field(default_factory=lambda: {
        'spring': {
            'alpha': 1.00,
            'Pmax': 30.0,        # 30.0 × 1.00
            'DeltaT0': 3.0,      # 3.0 × 1.00
            'description': '봄 (3-5월): 한-독 동등 조건',
        },
        'summer': {
            'alpha': 0.73,
            'Pmax': 21.9,        # 30.0 × 0.73
            'DeltaT0': 2.19,     # 3.0 × 0.73
            'description': '여름 (6-8월): 몬순 습도에 의한 냉각 억제',
        },
        'autumn': {
            'alpha': 0.95,
            'Pmax': 28.5,        # 30.0 × 0.95
            'DeltaT0': 2.85,     # 3.0 × 0.95
            'description': '가을 (9-11월): 잔여 수증기에 의한 약한 억제',
        },
        'winter': {
            'alpha': 1.08,
            'Pmax': 32.4,        # 30.0 × 1.08
            'DeltaT0': 3.24,     # 3.0 × 1.08
            'description': '겨울 (12-2월): 시베리아 건조에 의한 냉각 강화',
        },
        'germany': {
            'alpha': 1.00,
            'Pmax': 30.0,
            'DeltaT0': 3.0,
            'description': 'Original German parameters (reference)',
        },
    })
    
    # Current active season
    _current_season: str = 'spring'
    
    @property
    def alpha(self) -> float:
        return self.SEASONAL_PARAMS[self._current_season]['alpha']
    
    @property
    def Pmax(self) -> float:
        return self.SEASONAL_PARAMS[self._current_season]['Pmax']
    
    @property
    def DeltaT0(self) -> float:
        return self.SEASONAL_PARAMS[self._current_season]['DeltaT0']
    
    def set_season(self, season: str) -> 'KoreanSeasonalParams':
        """
        Set the active season for parameter lookup.
        
        Args:
            season: 'spring', 'summer', 'autumn', 'winter', or 'germany'
            
        Returns:
            self (for method chaining)
        """
        season = season.lower().strip()
        if season not in self.SEASONAL_PARAMS:
            raise ValueError(
                f"Unknown season '{season}'. "
                f"Choose from: {list(self.SEASONAL_PARAMS.keys())}"
            )
        self._current_season = season
        return self
    
    def set_season_from_month(self, month: int) -> 'KoreanSeasonalParams':
        """
        Automatically determine season from month number.
        
        Args:
            month: 1-12
            
        Returns:
            self (for method chaining)
        """
        if month in (3, 4, 5):
            return self.set_season('spring')
        elif month in (6, 7, 8):
            return self.set_season('summer')
        elif month in (9, 10, 11):
            return self.set_season('autumn')
        elif month in (12, 1, 2):
            return self.set_season('winter')
        else:
            raise ValueError(f"Invalid month: {month}")
    
    def get_scaling_impact(self) -> Dict:
        """
        Calculate the impact of α on model outputs.
        
        Returns:
            Dict with ΔPmax%, ΔH%, Δv% changes from German baseline
        """
        a = self.alpha
        return {
            'alpha': a,
            'delta_Pmax_pct': (a - 1) * 100,
            'Pmax_Wm2': self.Pmax,
            'delta_H_pct': (a ** (2/3) - 1) * 100,  # H ∝ Pmax^(2/3)
            'delta_v_pct': (a ** (1/3) - 1) * 100,  # v ∝ Pmax^(1/3)
        }
    
    def summary(self) -> str:
        """Return human-readable summary of current parameters."""
        s = self._current_season
        p = self.SEASONAL_PARAMS[s]
        impact = self.get_scaling_impact()
        return (
            f"KLAM21-K v4.0.0 — Season: {s}\n"
            f"  {p['description']}\n"
            f"  α = {p['alpha']:.2f}, Pmax = {p['Pmax']:.1f} W/m², "
            f"ΔT₀ = {p['DeltaT0']:.2f} K\n"
            f"  Impact: ΔPmax = {impact['delta_Pmax_pct']:+.0f}%, "
            f"ΔH = {impact['delta_H_pct']:+.1f}%, "
            f"Δv = {impact['delta_v_pct']:+.1f}%"
        )


# =============================================================================
# Convenience function
# =============================================================================

def get_korean_params(season: str = 'spring') -> KoreanSeasonalParams:
    """
    Get Korean seasonal parameters for KLAM_21-K.
    
    Args:
        season: 'spring', 'summer', 'autumn', 'winter', or 'germany'
        
    Returns:
        KoreanSeasonalParams instance with the specified season active
        
    Example:
        >>> params = get_korean_params('summer')
        >>> print(params.alpha)  # 0.73
        >>> print(params.Pmax)   # 21.9
    """
    return KoreanSeasonalParams().set_season(season)


# =============================================================================
# Deprecation warning for old α values
# =============================================================================

_OLD_ALPHA_VALUES = {
    'v1.x': {'spring': 1.00, 'summer': 0.81, 'autumn': 1.12, 'winter': 1.25},
    'v3.x': {'spring': 1.04, 'summer': 0.77, 'autumn': 1.01, 'winter': 1.11},
}

def check_alpha_version(alpha_dict: Dict) -> Optional[str]:
    """Check if α values match a deprecated version."""
    for ver, old_vals in _OLD_ALPHA_VALUES.items():
        if all(abs(alpha_dict.get(s, 0) - old_vals[s]) < 0.01 for s in old_vals):
            warnings.warn(
                f"Detected deprecated α values from {ver}. "
                f"Please update to v4.0.0 values: "
                f"spring=1.00, summer=0.73, autumn=0.95, winter=1.08. "
                f"See KOSAE manuscript v11 for derivation.",
                DeprecationWarning, stacklevel=2
            )
            return ver
    return None
