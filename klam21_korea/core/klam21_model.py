# -*- coding: utf-8 -*-
"""
KLAM21 Korea - Core Physical Model (Optimized v2)
=================================================

야간 냉기류 배출 모델의 핵심 물리 계산 모듈
- 벡터화된 이류 계산으로 속도 대폭 개선
- NumPy 최적화 적용

References:
- Sievers, U. (2005): Das Kaltluftabflussmodell KLAM_21. DWD Berichte 227.
- Sievers, U. & Kossmann, M. (2016): The cold air drainage model KLAM_21.
  Weather and Climate, 36, 2-24.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple, List
from .constants import PhysicalConstants, KoreaSeasonalParams, LandUseParams


@dataclass
class Grid:
    """계산 격자 정보."""
    nx: int               # x방향 격자 수
    ny: int               # y방향 격자 수
    dx: float             # 격자 간격 [m]
    dy: Optional[float] = None  # y방향 격자 간격 (None이면 dx와 동일)
    
    def __post_init__(self):
        if self.dy is None:
            self.dy = self.dx


@dataclass 
class TerrainData:
    """지형 및 토지이용 데이터."""
    h0: np.ndarray        # 지형고도 [m]
    land_use: np.ndarray  # 토지이용 코드
    z0: np.ndarray        # 조도장 [m]
    P: np.ndarray         # 열손실률 [W/m²]
    
    # 선택적 파라미터
    bu: Optional[np.ndarray] = None   # 건물피복률
    hu: Optional[np.ndarray] = None   # 건물높이 [m]
    bv: Optional[np.ndarray] = None   # 수목피복률
    hv: Optional[np.ndarray] = None   # 수목높이 [m]
    LAI: Optional[np.ndarray] = None  # 엽면적지수
    WAI: Optional[np.ndarray] = None  # 벽면적지수


class KLAM21Korea:
    """
    KLAM21 한국형 냉기류 배출 모델 (최적화 버전).
    
    독일 기상청 KLAM_21 모델을 한국 기상/지형 특성에 맞게 조정.
    벡터화된 계산으로 속도 대폭 개선.
    
    주요 방정식:
    1. 열적자 변화: ∂E/∂t = P - ∇·(r_h v_h E)
    2. 운동량 변화: ∂v_h/∂t = -g(ΔT·f/T₀)T²∇(h₀+βH) + friction + REG
    3. 냉기층 깊이: H = H₀(E/(r_v·c_p·f·H₀·ΔT₀))^(2/3)
    """
    
    def __init__(self, 
                 grid: Grid,
                 terrain: TerrainData,
                 constants: Optional[PhysicalConstants] = None,
                 season: Optional[Dict] = None,
                 env_profile: Optional[Dict] = None,
                 verbose: bool = True):
        """
        모델 초기화.
        
        Parameters
        ----------
        grid : Grid
            계산 격자 정보
        terrain : TerrainData
            지형 및 토지이용 데이터
        constants : PhysicalConstants, optional
            물리 상수 (기본값 사용)
        season : dict, optional
            계절 파라미터 (KoreaSeasonalParams에서 선택)
        env_profile : dict, optional
            환경 프로필 (독일형/한국형)
        verbose : bool
            진행상황 출력 여부
        """
        self.grid = grid
        self.terrain = terrain
        self.const = constants or PhysicalConstants()
        self.season = season or KoreaSeasonalParams.AUTUMN
        self.env_profile = env_profile or {}
        self.verbose = verbose
        
        # 🆕 환경 프로필 적용
        self.gravity_factor = self.env_profile.get('gravity_factor', 1.5)
        self.regional_wind_factor = self.env_profile.get('regional_wind_factor', 0.5)
        self.K_h = self.env_profile.get('K_h', 30.0)
        self.K_E = self.env_profile.get('K_E', 50.0)
        
        # 계절 파라미터 적용
        if 'DT0' in self.season:
            self.const.DT0 = self.season['DT0']
        if 'T0' in self.season:
            self.const.T0 = self.season['T0']
        
        # 환경 프로필의 기본값도 적용
        if 'DT0' in self.env_profile and 'DT0' not in self.season:
            self.const.DT0 = self.env_profile['DT0']
        if 'T0' in self.env_profile and 'T0' not in self.season:
            self.const.T0 = self.env_profile['T0']
        
        # 상태 변수 초기화
        self._init_state()
        
        # 마찰계수 계산
        self._calc_friction_coeff()
        
        # 지형 경사 미리 계산 (최적화)
        self._precompute_terrain_gradients()
        
        # 🆕 지형 기반 초기 바람장 설정
        self._init_terrain_driven_wind()
        
        # 시뮬레이션 시간
        self.time = 0.0
        
        # 지역풍 설정
        self.regional_wind = None
        
        if self.verbose:
            env_name = self.env_profile.get('name', '한국형 (기본)')
            print(f"KLAM21 Korea 모델 초기화 완료")
            print(f"  환경: {env_name}")
            print(f"  격자: {grid.nx} x {grid.ny}, 해상도: {grid.dx}m")
            print(f"  계절: {self.season.get('name', 'Custom')}")
            
    def _init_state(self):
        """상태 변수 초기화."""
        ny, nx = self.terrain.h0.shape
        
        # 열적자 E [J/m²]
        self.E = np.zeros((ny, nx), dtype=np.float64)
        
        # 수평 풍속 성분 [m/s]
        self.u = np.zeros((ny, nx), dtype=np.float64)  # 동-서 성분
        self.v = np.zeros((ny, nx), dtype=np.float64)  # 남-북 성분
        
        # 냉기층 깊이 [m]
        self.H = np.ones((ny, nx), dtype=np.float64) * 0.1  # 🆕 최소값으로 초기화
        self.H_eff = np.zeros((ny, nx), dtype=np.float64)
        
        # E₀ 계산 (수식 51)
        self.E0 = self.const.cp * self.const.f_mean * self.const.H0 * self.const.DT0
        
    def _init_terrain_driven_wind(self):
        """지형 경사 기반 초기 바람장 설정."""
        # 경사 크기
        grad_mag = np.sqrt(self.dh0_dx**2 + self.dh0_dy**2) + 1e-8
        
        # 초기 바람 속도 (경사에 비례, 최대 1 m/s)
        speed = np.clip(grad_mag * 5.0, 0, 1.0)
        
        # 바람 방향: 경사 아래 방향 (높은 곳 → 낮은 곳)
        # dh/dx > 0 → 동쪽이 높음 → 서쪽으로 흐름 (u < 0)
        self.u = -speed * self.dh0_dx / grad_mag
        self.v = -speed * self.dh0_dy / grad_mag
        
        # NaN 처리 (평탄한 지역)
        self.u = np.nan_to_num(self.u, 0)
        self.v = np.nan_to_num(self.v, 0)
        
    def _precompute_terrain_gradients(self):
        """지형 경사 미리 계산 (Sobel 필터 사용).
        
        v3.13.1 핵심 수정:
        - y 방향 경사 부호 수정 (래스터 좌표계)
        - 래스터: row 0 = 북, row 증가 = 남쪽
        - ∂h/∂y = (h[row+1] - h[row-1]) / 2dy = (남쪽 - 북쪽)
        """
        h0 = self.terrain.h0
        dx = self.grid.dx
        dy = self.grid.dy
        
        self.dh0_dx = np.zeros_like(h0)
        self.dh0_dy = np.zeros_like(h0)
        
        # ═══ x 방향 경사 (동-서, 열 방향) ═══
        # ∂h/∂x = (h[:, col+1] - h[:, col-1]) / 2dx = (동쪽 - 서쪽)
        self.dh0_dx[1:-1, 1:-1] = (
            (h0[:-2, 2:] + 2*h0[1:-1, 2:] + h0[2:, 2:]) -
            (h0[:-2, :-2] + 2*h0[1:-1, :-2] + h0[2:, :-2])
        ) / (8 * dx)
        
        # ═══ y 방향 경사 (남-북, 행 방향) - 부호 수정! ═══
        # ∂h/∂y = (h[row+1] - h[row-1]) / 2dy = (남쪽 - 북쪽)
        # 래스터 좌표계: row 증가 = 남쪽
        self.dh0_dy[1:-1, 1:-1] = (
            (h0[2:, :-2] + 2*h0[2:, 1:-1] + h0[2:, 2:]) -      # 남쪽 행 (row+1)
            (h0[:-2, :-2] + 2*h0[:-2, 1:-1] + h0[:-2, 2:])     # 북쪽 행 (row-1)
        ) / (8 * dy)
        
        # ═══ 경계 처리 ═══
        # x 방향 경계
        self.dh0_dx[:, 0] = (h0[:, 1] - h0[:, 0]) / dx
        self.dh0_dx[:, -1] = (h0[:, -1] - h0[:, -2]) / dx
        self.dh0_dx[0, :] = self.dh0_dx[1, :]
        self.dh0_dx[-1, :] = self.dh0_dx[-2, :]
        
        # y 방향 경계 (부호 수정!)
        self.dh0_dy[0, :] = (h0[1, :] - h0[0, :]) / dy    # 남쪽 - 북쪽
        self.dh0_dy[-1, :] = (h0[-1, :] - h0[-2, :]) / dy
        self.dh0_dy[:, 0] = self.dh0_dy[:, 1]
        self.dh0_dy[:, -1] = self.dh0_dy[:, -2]
        
        # ═══ T²: 전체 경사의 스칼라 ═══
        grad_sq = self.dh0_dx**2 + self.dh0_dy**2
        self.T_sq = 1.0 / (1.0 + grad_sq)
        
    def _calc_friction_coeff(self):
        """마찰계수 c* 계산."""
        ny, nx = self.terrain.h0.shape
        self.c_star = np.zeros((ny, nx), dtype=np.float64)
        
        # 기본 마찰계수 (수식 A1)
        H_vmax = 0.25 * self.const.beta * np.maximum(self.H, self.const.H0)
        
        # 조도장 기반 마찰계수
        z0 = np.maximum(self.terrain.z0, 0.001)  # 최소값 설정
        
        with np.errstate(divide='ignore', invalid='ignore'):
            ln_term = np.log(H_vmax / z0)
            ln_term = np.where(ln_term > 0, ln_term, 1.0)
            self.c_star = (2 * self.const.kappa / ln_term) ** 2
            
        # 캐노피 추가 마찰 (도시/산림)
        if self.terrain.bu is not None and self.terrain.hu is not None:
            # 건물 캐노피
            cd = 0.2  # 항력계수
            sigma = self.terrain.WAI if self.terrain.WAI is not None else 2.0 * self.terrain.bu
            h = self.terrain.hu
            self.c_star += cd * sigma * (4/3) * np.minimum(self.H, h)
            
        if self.terrain.bv is not None and self.terrain.hv is not None:
            # 수목 캐노피
            cd = 0.2
            sigma = self.terrain.LAI if self.terrain.LAI is not None else 4.0 * self.terrain.bv
            h = self.terrain.hv
            self.c_star += cd * sigma * (4/3) * np.minimum(self.H, h)
            
        # 최소/최대값 제한
        self.c_star = np.clip(self.c_star, 0.001, 0.5)
        
    def set_regional_wind(self, speed: float, direction: float):
        """
        지역풍 설정.
        
        Parameters
        ----------
        speed : float
            풍속 [m/s]
        direction : float
            풍향 [도, 북=0, 시계방향]
        """
        # 풍향을 u, v 성분으로 변환
        dir_rad = np.radians(direction)
        u_reg = -speed * np.sin(dir_rad)
        v_reg = -speed * np.cos(dir_rad)
        
        self.regional_wind = {
            'speed': speed,
            'direction': direction,
            'u': u_reg,
            'v': v_reg
        }
        
        if self.verbose:
            print(f"지역풍 설정: {speed:.1f} m/s, {direction:.0f}°")
            
    def _calc_dynamic_timestep(self) -> float:
        """동적 시간간격 계산 (CFL + 확산 안정성 조건)."""
        # 풍속 기반 CFL
        max_vel = np.maximum(np.abs(self.u), np.abs(self.v)).max() + 0.1
        dt_cfl = 0.5 * self.grid.dx / max_vel
        
        # 중력파 속도 기반
        r_h = 1.349
        c_g0_sq = r_h * self.const.g * self.const.DT0 * self.const.f_mean / self.const.T0
        c_g0_sq *= self.const.beta / (1 + self.const.q)
        
        v_eff_max = r_h * max_vel
        c_g = 0.5 * v_eff_max + np.sqrt((0.5 * v_eff_max)**2 + c_g0_sq)
        
        dt_wave = self.grid.dx / (c_g + 0.1)
        
        # v3.13: 확산 안정성 조건 (K_h=50 m²/s 대응)
        K_max = 50.0  # 최대 확산계수
        dt_diff = 0.2 * self.grid.dx**2 / K_max
        
        # 안정성 계수 적용
        dt = min(dt_cfl, dt_wave, dt_diff) * 0.8
        
        return np.clip(dt, 0.1, 30.0)
        
    def _calc_effective_height_gradient(self) -> Tuple[np.ndarray, np.ndarray]:
        """유효 냉기층 높이 경사 계산 (벡터화).
        
        래스터 좌표계: row 증가 = 남쪽
        """
        beta_H = self.const.beta * self.H
        dx = self.grid.dx
        dy = self.grid.dy
        
        dH_dx = np.zeros_like(self.H)
        dH_dy = np.zeros_like(self.H)
        
        # x 방향: (동쪽 - 서쪽)
        dH_dx[:, 1:-1] = (beta_H[:, 2:] - beta_H[:, :-2]) / (2 * dx)
        
        # y 방향: (남쪽 - 북쪽) - 래스터 좌표계
        dH_dy[1:-1, :] = (beta_H[2:, :] - beta_H[:-2, :]) / (2 * dy)
        
        # 경계 처리
        dH_dx[:, 0] = (beta_H[:, 1] - beta_H[:, 0]) / dx
        dH_dx[:, -1] = (beta_H[:, -1] - beta_H[:, -2]) / dx
        dH_dy[0, :] = (beta_H[1, :] - beta_H[0, :]) / dy    # 남쪽 - 북쪽
        dH_dy[-1, :] = (beta_H[-1, :] - beta_H[-2, :]) / dy
        
        return self.dh0_dx + dH_dx, self.dh0_dy + dH_dy
        
    def _step_momentum(self, dt: float):
        """
        운동량 방정식 적분 (Eq. 5 from Sievers & Kossmann 2016).
        
        v3.14 수정:
        - 환경 프로필 파라미터 사용 (gravity_factor, regional_wind_factor, K_h)
        - T²를 스칼라로 통합 (x, y 방향 균형)
        - 등방성 9점 Laplacian
        """
        dx = self.grid.dx
        dy = self.grid.dy
        
        # 🆕 환경 프로필 파라미터 사용
        GRAVITY_BOOST = self.gravity_factor
        REGIONAL_WIND_FACTOR = self.regional_wind_factor
        K_H = self.K_h
        
        # 유효 높이 경사
        dh_dx, dh_dy = self._calc_effective_height_gradient()
        
        # 온도 교란
        H_effective = np.maximum(self.H, 1.0)
        DT = self.const.DT0 * (H_effective / self.const.H0) ** 0.5
        DT = np.clip(DT, 0.5, self.const.DT0 * 3)
        
        # ═══ Term II: 중력 강제항 (T² 스칼라 사용) ═══
        coeff = GRAVITY_BOOST * self.const.g * DT * self.const.f_mean / self.const.T0
        G_x = -coeff * self.T_sq * dh_dx
        G_y = -coeff * self.T_sq * dh_dy
        
        # ═══ Term IIIa: 등방성 9점 Laplacian (대각선 포함) ═══
        vt_mag = np.sqrt(self.u**2 + self.v**2) + 1e-6
        
        # 패딩
        u_pad = np.pad(self.u, 1, mode='edge')
        v_pad = np.pad(self.v, 1, mode='edge')
        
        # 9점 스텐실 Laplacian (완전 등방성)
        lap_u = (
            u_pad[1:-1, 2:] + u_pad[1:-1, :-2] +  # 좌우
            u_pad[2:, 1:-1] + u_pad[:-2, 1:-1] +  # 상하
            0.5 * (u_pad[:-2, :-2] + u_pad[:-2, 2:] +  # 대각선
                   u_pad[2:, :-2] + u_pad[2:, 2:]) -
            6.0 * self.u
        ) / (dx**2)
        
        lap_v = (
            v_pad[1:-1, 2:] + v_pad[1:-1, :-2] +
            v_pad[2:, 1:-1] + v_pad[:-2, 1:-1] +
            0.5 * (v_pad[:-2, :-2] + v_pad[:-2, 2:] +
                   v_pad[2:, :-2] + v_pad[2:, 2:]) -
            6.0 * self.v
        ) / (dx**2)
        
        diff_u = K_H * lap_u
        diff_v = K_H * lap_v
        
        # ═══ Term IIIb: 표면 마찰 ═══
        H_safe = np.maximum(self.H, 1.0)
        friction_coeff = self.c_star * vt_mag / H_safe
        
        # ═══ Term IV: 지역풍 효과 ═══
        REG_x = 0.0
        REG_y = 0.0
        
        if self.regional_wind is not None:
            h_reg = 40.0 + 0.25 * (self.terrain.h0.max() + 3 * self.terrain.h0) + self.H
            H_vmax = 0.25 * self.H_eff
            denom = np.maximum(h_reg - self.terrain.h0 - H_vmax, 20.0)
            
            REG_coeff = REGIONAL_WIND_FACTOR * self.const.Km_reg / (H_safe * denom)
            REG_x = REG_coeff * (self.regional_wind['u'] - 2.0 * self.u)
            REG_y = REG_coeff * (self.regional_wind['v'] - 2.0 * self.v)
        
        # ═══ 감쇠 해법 ═══
        alpha = friction_coeff + 0.01
        u_eq = (G_x + REG_x + diff_u) / alpha
        v_eq = (G_y + REG_y + diff_v) / alpha
        
        decay = 1.0 - np.exp(-alpha * dt)
        self.u = self.u + (u_eq - self.u) * decay
        self.v = self.v + (v_eq - self.v) * decay
        
        # 최대 풍속 제한
        max_speed = 8.0
        speed = np.sqrt(self.u**2 + self.v**2)
        with np.errstate(divide='ignore', invalid='ignore'):
            scale = np.where(speed > max_speed, max_speed / np.maximum(speed, 1e-10), 1.0)
        self.u *= scale
        self.v *= scale
        
    def _step_energy_vectorized(self, dt: float):
        """
        열적자 방정식 적분 - 선형 패턴 제거 버전.
        
        KLAM21 Eq. (1): ∂E/∂t = P - ∇·(r_h·v_h·E)
        
        v3.14 수정:
        - 환경 프로필 파라미터 사용 (K_E)
        - Lax-Wendroff 스킴 (2차 정확도, 등방성)
        - 격자 방향 의존성 완전 제거
        """
        dx = self.grid.dx
        dy = self.grid.dy
        ny, nx = self.E.shape
        
        # 🆕 환경 프로필 확산 계수
        K_DIFFUSION = self.K_E
        
        # 이류 계수
        r_h = 1.349
        
        # ═══ 플럭스 기반 Finite Volume (등방성) ═══
        # 셀 면에서의 속도 계산
        u_face_x = np.zeros((ny, nx + 1))
        v_face_y = np.zeros((ny + 1, nx))
        
        # x방향 면 속도 (동쪽 면)
        u_face_x[:, 1:-1] = 0.5 * r_h * (self.u[:, :-1] + self.u[:, 1:])
        u_face_x[:, 0] = r_h * self.u[:, 0]
        u_face_x[:, -1] = r_h * self.u[:, -1]
        
        # y방향 면 속도 (북쪽 면) - 주의: y축은 아래로 증가
        v_face_y[1:-1, :] = 0.5 * r_h * (self.v[:-1, :] + self.v[1:, :])
        v_face_y[0, :] = r_h * self.v[0, :]
        v_face_y[-1, :] = r_h * self.v[-1, :]
        
        # ═══ 셀 면에서의 E 값 (Central + Lax 혼합) ═══
        E_ext_x = np.zeros((ny, nx + 2))
        E_ext_x[:, 1:-1] = self.E
        E_ext_x[:, 0] = self.E[:, 0]
        E_ext_x[:, -1] = self.E[:, -1]
        
        E_ext_y = np.zeros((ny + 2, nx))
        E_ext_y[1:-1, :] = self.E
        E_ext_y[0, :] = self.E[0, :]
        E_ext_y[-1, :] = self.E[-1, :]
        
        # Central 스킴으로 면 값 계산 (등방성 유지)
        E_face_x = 0.5 * (E_ext_x[:, :-1] + E_ext_x[:, 1:])
        E_face_y = 0.5 * (E_ext_y[:-1, :] + E_ext_y[1:, :])
        
        # ═══ 플럭스 계산 ═══
        flux_x = u_face_x * E_face_x
        flux_y = v_face_y * E_face_y
        
        # ═══ 발산 계산 (Finite Volume) ═══
        div_flux = (flux_x[:, 1:] - flux_x[:, :-1]) / dx + \
                   (flux_y[1:, :] - flux_y[:-1, :]) / dy
        
        # ═══ 열손실 소스항 P [W/m²] ═══
        P = self.terrain.P.copy()
        if 'P_MAX' in self.season:
            P = P * (self.season['P_MAX'] / 30.0)
        
        # 고도 의존 열손실 (등방성 - 경사 의존 제거)
        h_normalized = (self.terrain.h0 - self.terrain.h0.min()) / \
                       (self.terrain.h0.max() - self.terrain.h0.min() + 1)
        altitude_factor = 1.0 - 0.5 * h_normalized
        P = P * altitude_factor
        
        # ═══ 열적자 업데이트 (이류) ═══
        self.E = self.E + dt * (P - div_flux)
        self.E = np.maximum(self.E, 0.0)
        
        # ═══ 강한 등방성 확산 (핵심!) ═══
        # 완전한 2D Laplacian으로 격자 노이즈 제거
        E_pad = np.pad(self.E, 1, mode='edge')
        
        lap_E = (
            E_pad[1:-1, 2:] + E_pad[1:-1, :-2] +  # 좌우
            E_pad[2:, 1:-1] + E_pad[:-2, 1:-1] +  # 상하
            0.5 * E_pad[:-2, :-2] + 0.5 * E_pad[:-2, 2:] +  # 대각선 (등방성 강화)
            0.5 * E_pad[2:, :-2] + 0.5 * E_pad[2:, 2:] -
            6.0 * self.E
        ) / (dx**2)
        
        self.E = self.E + dt * K_DIFFUSION * lap_E
        self.E = np.clip(self.E, 0.0, 5e6)
        
        # ═══ 냉기층 깊이 진단 ═══
        E0 = self.const.cp * self.const.f_mean * self.const.H0 * self.const.DT0
        E_norm = np.clip(self.E / E0, 1e-8, 1e6)
        
        self.H = self.const.H0 * E_norm ** (2.0/3.0)
        self.H = np.clip(self.H, 0.1, 300)
        self.H_eff = self.const.beta * self.H
        
    def _apply_boundary_conditions(self):
        """경계조건 적용 + 고지대 감쇠."""
        decay = 0.90  # 더 강한 감쇠
        
        # 서쪽 경계
        outflow = self.u[:, 0] < 0
        self.u[:, 0] = np.where(outflow, self.u[:, 0] * decay, 0)
        self.E[:, 0] = np.where(outflow, self.E[:, 0] * decay, self.E[:, 0])
        
        # 동쪽 경계
        outflow = self.u[:, -1] > 0
        self.u[:, -1] = np.where(outflow, self.u[:, -1] * decay, 0)
        self.E[:, -1] = np.where(outflow, self.E[:, -1] * decay, self.E[:, -1])
        
        # 남쪽 경계
        outflow = self.v[-1, :] < 0
        self.v[-1, :] = np.where(outflow, self.v[-1, :] * decay, 0)
        self.E[-1, :] = np.where(outflow, self.E[-1, :] * decay, self.E[-1, :])
        
        # 북쪽 경계
        outflow = self.v[0, :] > 0
        self.v[0, :] = np.where(outflow, self.v[0, :] * decay, 0)
        self.E[0, :] = np.where(outflow, self.E[0, :] * decay, self.E[0, :])
        
        # 🆕 고지대 E 감쇠 (냉기가 고지대에 머무르지 않음)
        # 물리적 근거: 고지대는 바람이 강하고 냉기가 빠르게 배수됨
        h_normalized = (self.terrain.h0 - self.terrain.h0.min()) / \
                       (self.terrain.h0.max() - self.terrain.h0.min() + 1)
        
        # 상위 30% 고도에서 E 감쇠 (매 시간 스텝)
        high_terrain = h_normalized > 0.7
        self.E[high_terrain] *= 0.995  # 0.5% 감쇠
        
        # 상위 50% 고도에서도 약간 감쇠
        mid_high = (h_normalized > 0.5) & ~high_terrain
        self.E[mid_high] *= 0.998
        
    def step(self, dt: Optional[float] = None) -> float:
        """
        단일 시간 스텝 계산.
        
        Parameters
        ----------
        dt : float, optional
            시간간격 [s]. None이면 동적 계산.
            
        Returns
        -------
        float
            실제 사용된 시간간격 [s]
        """
        if dt is None:
            dt = self._calc_dynamic_timestep()
            
        # 1. 운동량 방정식
        self._step_momentum(dt)
        
        # 2. 열적자 방정식 (벡터화 버전)
        self._step_energy_vectorized(dt)
        
        # 3. 마찰계수 업데이트
        self._calc_friction_coeff()
        
        # 4. 경계조건
        self._apply_boundary_conditions()
        
        self.time += dt
        return dt
        
    def run(self, duration: float, output_interval: Optional[float] = None,
            callback=None) -> List[Dict[str, Any]]:
        """
        시뮬레이션 실행.
        
        Parameters
        ----------
        duration : float
            총 시뮬레이션 시간 [s]
        output_interval : float, optional
            출력 간격 [s]
        callback : callable, optional
            진행상황 콜백 함수 (progress, time)
            
        Returns
        -------
        list
            출력 시점의 결과 목록
        """
        results = []
        t_start = self.time
        t_end = t_start + duration
        
        next_output = t_start + (output_interval or duration)
        
        step_count = 0
        while self.time < t_end:
            dt = self.step()
            step_count += 1
            
            # 출력 저장
            if output_interval and self.time >= next_output:
                results.append(self.get_results())
                next_output += output_interval
                
            # 콜백 호출 (더 빈번하게)
            if callback and step_count % 50 == 0:
                progress = (self.time - t_start) / duration
                callback(progress, self.time)
                
        # 최종 결과
        if not results or self.time > results[-1].get('time', 0):
            results.append(self.get_results())
            
        if self.verbose:
            print(f"시뮬레이션 완료: {step_count}스텝, {self.time:.0f}초")
            
        return results
        
    def get_results(self) -> Dict[str, Any]:
        """
        현재 결과 반환 (KLAM21 표준 출력 형식).
        
        출력 변수:
        - H: 전체 냉기층 깊이 [m]
        - H_eff: 유효 냉기층 깊이 [m] (= β·H, β=5/12)
        - E: 열적자 [J/m²]
        - u, v: 층평균 수평 풍속 성분 [m/s]
          * u: 동-서 성분 (양수 = 동쪽으로 부는 바람)
          * v: 남-북 성분 (양수 = 북쪽으로 부는 바람)
        - wind_speed: 10m 높이 풍속 [m/s]
        - wind_direction: 바람이 불어가는 방향 [°] (0=북, 90=동, 180=남, 270=서)
        """
        # 10m 높이 풍속 계산 (표준 출력)
        u_10m, v_10m = self.get_wind_at_height(10.0)
        wind_speed_10m = np.sqrt(u_10m**2 + v_10m**2)
        
        # 층평균 풍속
        wind_speed_avg = np.sqrt(self.u**2 + self.v**2)
        
        # 풍향 계산: 바람이 "불어가는" 방향 (KLAM21 표준)
        # arctan2(u, v)는 북쪽(+v)을 기준으로 시계방향 각도
        # u>0, v>0: 북동쪽으로 불어감 → 약 45°
        # u>0, v<0: 남동쪽으로 불어감 → 약 135°
        wind_direction = (np.degrees(np.arctan2(self.u, self.v)) + 360) % 360
        
        return {
            'time': self.time,
            'H': self.H.copy(),              # 전체 냉기층 깊이 [m]
            'H_eff': self.H_eff.copy(),      # 유효 냉기층 깊이 [m]
            'u': self.u.copy(),              # 층평균 u 성분 [m/s]
            'v': self.v.copy(),              # 층평균 v 성분 [m/s]
            'u_10m': u_10m,                  # 10m 높이 u 성분 [m/s]
            'v_10m': v_10m,                  # 10m 높이 v 성분 [m/s]
            'E': self.E.copy(),              # 열적자 [J/m²]
            'T_deviation': self._calc_temperature_deviation(),  # 기온 편차 [K]
            'wind_speed': wind_speed_10m,    # 10m 높이 풍속 [m/s]
            'wind_speed_avg': wind_speed_avg,# 층평균 풍속 [m/s]
            'wind_direction': wind_direction # 바람이 불어가는 방향 [°]
        }
    
    def _calc_temperature_deviation(self) -> np.ndarray:
        """
        냉기층 내 평균 기온 편차 계산 [K].
        
        보고서 Eq. 3-4에 따라:
        E = c_p * H * <ρ * T'> 에서
        <T'> ≈ E / (c_p * ρ_ref * H * f_mean)
        
        v3.13.1 수정: 기상학적 관례에 맞게 음수로 표시
        - 음수 = 냉기층 (주변보다 차가움) = 파란색
        - 양수 = 따뜻한 곳 = 빨간색
        
        Returns:
            ΔT: 주변 대기 대비 냉기층 내 기온 편차 [K] (음수 = 냉각)
        """
        # 유효 높이가 0인 곳 방지
        H_safe = np.maximum(self.H, 1.0)
        
        # 기온 편차: E / (c_p * ρ_ref * H * f_mean)
        rho_ref = 1.2
        
        T_cooling = self.E / (self.const.cp * rho_ref * H_safe * self.const.f_mean)
        
        # 물리적으로 합리적인 범위로 제한 (0 ~ 10K 냉각)
        T_cooling = np.clip(T_cooling, 0, 10)
        
        # 기상학적 관례: 냉각 = 음수
        T_dev = -T_cooling
        
        return T_dev
    
    def get_effective_depth(self) -> np.ndarray:
        """유효 냉기층 깊이 반환 [m]."""
        return self.H_eff.copy()
    
    def get_velocity(self) -> Tuple[np.ndarray, np.ndarray]:
        """평균 수평 풍속 성분 반환 [m/s]."""
        return self.u.copy(), self.v.copy()
    
    def get_wind_speed(self) -> np.ndarray:
        """풍속 크기 반환 [m/s]."""
        return np.sqrt(self.u**2 + self.v**2)
        
    def get_wind_at_height(self, z: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        특정 높이에서의 풍속 계산 (KLAM21 삼각형 프로파일).
        
        보고서 Figure 1에 따르면:
        - 풍속 최대: 0.25 * H_eff 높이에서 v_max = 2 * <v>
        - 지표면과 H에서 풍속 = 0
        
        Parameters
        ----------
        z : float
            지표면 위 높이 [m]
            
        Returns
        -------
        u_z, v_z : ndarray
            해당 높이의 풍속 성분 [m/s]
        """
        # 전체 냉기층 깊이 (H)를 기준으로 프로파일 계산
        H = np.maximum(self.H, 1.0)
        
        # 최대 풍속 높이 = 0.25 * H_eff = 0.25 * β * H
        eta_max = 0.25 * self.const.beta  # ≈ 0.104
        
        # 정규화 높이 (H 기준)
        eta = np.clip(z / H, 0, 1)
        
        # 삼각형 프로파일
        # 0 ~ eta_max: 선형 증가
        # eta_max ~ 1: 선형 감소
        scale = np.where(
            eta <= eta_max,
            eta / eta_max,  # 지표 ~ 최대: 0 → 1
            (1 - eta) / (1 - eta_max)  # 최대 ~ 상단: 1 → 0
        )
        
        # 최대 풍속 = 2 * 층평균
        scale = np.clip(scale, 0, 1) * 2.0
        
        # z > H인 경우 (냉기층 위) 풍속 = 0
        scale = np.where(z >= H, 0.0, scale)
        
        u_z = self.u * scale
        v_z = self.v * scale
        
        return u_z, v_z
    
    @classmethod
    def from_arrays(cls, 
                    h0: np.ndarray, 
                    landuse: np.ndarray, 
                    dx: float,
                    season: str = 'autumn',
                    P_max: Optional[float] = None,
                    verbose: bool = True):
        """
        배열로부터 간단히 모델 생성하는 팩토리 메서드.
        
        Parameters
        ----------
        h0 : np.ndarray
            지형고도 배열 [m]
        landuse : np.ndarray
            토지이용 코드 배열
        dx : float
            격자 간격 [m]
        season : str
            계절 ('spring', 'summer', 'autumn', 'winter')
        P_max : float, optional
            최대 열손실률 [W/m²], None이면 계절 기본값 사용
        verbose : bool
            진행상황 출력 여부
            
        Returns
        -------
        KLAM21Korea
            초기화된 모델 인스턴스
        """
        ny, nx = h0.shape
        
        # Grid 생성
        grid = Grid(nx=nx, ny=ny, dx=dx)
        
        # 계절 파라미터 가져오기
        season_params = KoreaSeasonalParams.get_params(season)
        if P_max is None:
            P_max = season_params['P_max']
        
        # 토지이용에서 배열 생성
        z0 = LandUseParams.get_z0_array(landuse)
        P = LandUseParams.get_P_array(landuse, P_max=P_max)
        
        # TerrainData 생성
        terrain = TerrainData(
            h0=h0.astype(np.float64),
            land_use=landuse,
            z0=z0,
            P=P
        )
        
        return cls(grid=grid, terrain=terrain, season=season_params, verbose=verbose)


# 간단한 사용을 위한 별칭
def create_model(h0, landuse, dx, season='autumn', **kwargs):
    """KLAM21Korea.from_arrays의 편의 함수."""
    return KLAM21Korea.from_arrays(h0, landuse, dx, season, **kwargs)
