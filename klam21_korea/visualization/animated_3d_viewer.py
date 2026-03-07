"""
animated_3d_viewer.py - KLAM21-K 3D 애니메이션 뷰어

지형 위에서 냉기류가 시간에 따라 흐르는 모습을 3D로 시각화.

주요 기능:
  - 3D 지형 메쉬 + 냉기층 볼륨 오버레이
  - 풍향/풍속 벡터 화살표 (시간별 업데이트)
  - 자동 재생 / 일시정지 / 스텝 이동
  - 다양한 시각화 변수 (H_eff, 풍속, 온도편차)
  - GIF 애니메이션 내보내기
  - 마우스 인터랙션 (회전/줌/이동)

Author: KLAM21-K Development Team
Version: 1.0.0
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import tempfile
import os
import logging

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════
# 의존성 확인
# ═══════════════════════════════════════════════════════════════════════════

HAS_PYVISTA = False
HAS_PYVISTAQT = False
HAS_QT = False

try:
    import pyvista as pv
    HAS_PYVISTA = True
except ImportError:
    pass

try:
    from pyvistaqt import QtInteractor
    HAS_PYVISTAQT = True
except ImportError:
    pass

try:
    from PyQt5.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QSlider, QLabel,
        QPushButton, QComboBox, QSpinBox, QDoubleSpinBox,
        QGroupBox, QCheckBox, QFileDialog, QProgressDialog,
        QFrame, QMessageBox, QSizePolicy
    )
    from PyQt5.QtCore import Qt, QTimer, pyqtSignal
    from PyQt5.QtGui import QFont
    HAS_QT = True
except ImportError:
    pass


# ═══════════════════════════════════════════════════════════════════════════
# 색상 맵 정의
# ═══════════════════════════════════════════════════════════════════════════

COLORMAPS = {
    '냉기층 (파랑)': 'Blues',
    '온도 (냉-온)': 'coolwarm',
    '풍속 (녹색)': 'Greens',
    '지형 (갈색)': 'terrain',
    '무지개': 'rainbow',
    '열화상': 'inferno',
}


# ═══════════════════════════════════════════════════════════════════════════
# 스트림라인 애니메이터
# ═══════════════════════════════════════════════════════════════════════════

class StreamlineAnimator:
    """
    스트림라인 애니메이션 생성기.
    냉기류의 흐름 경로를 시각화합니다.
    """
    
    def __init__(self, dem: np.ndarray, geotransform: Tuple[float, ...]):
        self.dem = dem
        self.gt = geotransform
        self.rows, self.cols = dem.shape
        
        # 좌표 그리드
        self.x_coords = self.gt[0] + np.arange(self.cols) * self.gt[1]
        self.y_coords = self.gt[3] + np.arange(self.rows) * self.gt[5]
        self.X, self.Y = np.meshgrid(self.x_coords, self.y_coords)
    
    def create_streamlines(self, 
                          u: np.ndarray, 
                          v: np.ndarray,
                          n_seeds: int = 80,
                          z_scale: float = 1.0) -> Optional[Any]:
        """
        스트림라인 생성.
        
        Args:
            u, v: 속도 성분
            n_seeds: 시드 포인트 수
            z_scale: 수직 과장
            
        Returns:
            스트림라인 PolyData 또는 None
        """
        if not HAS_PYVISTA:
            return None
        
        # 3D 벡터 필드 생성
        Z = self.dem * z_scale
        
        # StructuredGrid 생성
        grid = pv.StructuredGrid(self.X, self.Y, Z)
        
        # 벡터 데이터 추가
        vectors = np.zeros((u.size, 3))
        vectors[:, 0] = u.flatten(order='F')
        vectors[:, 1] = v.flatten(order='F')
        vectors[:, 2] = 0  # w 성분
        grid['velocity'] = vectors
        
        # 시드 포인트 생성 (흐름이 있는 곳에서)
        speed = np.sqrt(u**2 + v**2)
        speed_flat = speed.flatten()
        
        # 속도가 높은 곳에서 시드 선택
        threshold = np.percentile(speed_flat[speed_flat > 0], 50) if np.any(speed_flat > 0) else 0
        high_speed_mask = speed_flat > threshold
        
        if np.sum(high_speed_mask) < 10:
            indices = np.random.choice(len(speed_flat), min(n_seeds, len(speed_flat)), replace=False)
        else:
            high_indices = np.where(high_speed_mask)[0]
            indices = np.random.choice(high_indices, min(n_seeds, len(high_indices)), replace=False)
        
        # 시드 포인트
        seed_points = np.column_stack([
            self.X.flatten()[indices],
            self.Y.flatten()[indices],
            Z.flatten()[indices] + 5  # 지면 위 5m
        ])
        
        seeds = pv.PolyData(seed_points)
        
        try:
            streamlines = grid.streamlines_from_source(
                seeds,
                vectors='velocity',
                integration_direction='both',
                max_time=500,
                initial_step_length=self.gt[1] * 0.5,
                step_unit='l',
                max_steps=300
            )
            
            if streamlines.n_points > 0:
                streamlines['speed'] = np.linalg.norm(streamlines['velocity'], axis=1)
            
            return streamlines
            
        except Exception as e:
            logger.warning(f"스트림라인 생성 실패: {e}")
            return None


# ═══════════════════════════════════════════════════════════════════════════
# 파티클 애니메이터
# ═══════════════════════════════════════════════════════════════════════════

class ParticleAnimator:
    """
    파티클 애니메이션 생성기.
    냉기류 입자들의 이동을 시각화합니다.
    """
    
    def __init__(self, dem: np.ndarray, geotransform: Tuple[float, ...]):
        self.dem = dem
        self.gt = geotransform
        self.rows, self.cols = dem.shape
        
        # 좌표
        self.x_coords = self.gt[0] + np.arange(self.cols) * self.gt[1]
        self.y_coords = self.gt[3] + np.arange(self.rows) * self.gt[5]
        
        # 파티클 상태
        self.particles = None
        self.particle_ages = None
        self.particle_speeds = None
        self.max_age = 80  # ★ 수명 증가 (약 4초)
        self.trail_positions = None  # 궤적용
    
    def initialize_particles(self, n_particles: int = 500):
        """파티클 초기화."""
        # 랜덤 위치
        x = np.random.uniform(self.x_coords.min(), self.x_coords.max(), n_particles)
        y = np.random.uniform(self.y_coords.min(), self.y_coords.max(), n_particles)
        
        # DEM에서 z 좌표 보간
        xi = ((x - self.gt[0]) / self.gt[1]).astype(int)
        yi = ((y - self.gt[3]) / self.gt[5]).astype(int)
        xi = np.clip(xi, 0, self.cols - 1)
        yi = np.clip(yi, 0, self.rows - 1)
        z = self.dem[yi, xi]
        
        self.particles = np.column_stack([x, y, z])
        # ★ 나이를 분산시켜서 동시에 리셋되지 않도록
        self.particle_ages = np.random.randint(0, self.max_age, n_particles)
        self.particle_speeds = np.zeros(n_particles)
    
    def update_particles(self, 
                        u: np.ndarray, 
                        v: np.ndarray,
                        dt: float = 1.0,
                        z_scale: float = 1.0) -> Optional[Any]:
        """
        파티클 위치 업데이트.
        
        Args:
            u, v: 속도장
            dt: 시간 스텝
            z_scale: 수직 과장
            
        Returns:
            파티클 PolyData
        """
        if not HAS_PYVISTA:
            return None
            
        if self.particles is None:
            self.initialize_particles()
        
        # 각 파티클 위치에서 속도 보간
        xi = ((self.particles[:, 0] - self.gt[0]) / self.gt[1]).astype(int)
        yi = ((self.particles[:, 1] - self.gt[3]) / self.gt[5]).astype(int)
        xi = np.clip(xi, 0, self.cols - 1)
        yi = np.clip(yi, 0, self.rows - 1)
        
        # 속도 가져오기
        u_p = u[yi, xi]
        v_p = v[yi, xi]
        self.particle_speeds = np.sqrt(u_p**2 + v_p**2)
        
        # 위치 업데이트 (속도에 비례) - 이동량 조절
        move_scale = 10  # 이동 스케일
        self.particles[:, 0] += u_p * dt * self.gt[1] * move_scale
        self.particles[:, 1] += v_p * dt * abs(self.gt[5]) * move_scale
        
        # 노화
        self.particle_ages += 1
        
        # 오래된 파티클 또는 경계 밖 파티클 재초기화
        reset_mask = (
            (self.particle_ages > self.max_age) |
            (self.particles[:, 0] < self.x_coords.min()) |
            (self.particles[:, 0] > self.x_coords.max()) |
            (self.particles[:, 1] < self.y_coords.min()) |
            (self.particles[:, 1] > self.y_coords.max())
        )
        
        n_reset = np.sum(reset_mask)
        n_particles = len(self.particles)
        max_reset = max(1, n_particles // 20)  # ★ 한 번에 최대 5%만 리셋
        
        if n_reset > 0:
            # 한 번에 너무 많이 리셋하지 않음
            if n_reset > max_reset:
                # 가장 오래된 파티클만 리셋
                reset_indices = np.where(reset_mask)[0]
                ages_at_reset = self.particle_ages[reset_indices]
                oldest_indices = reset_indices[np.argsort(ages_at_reset)[-max_reset:]]
                reset_mask = np.zeros(n_particles, dtype=bool)
                reset_mask[oldest_indices] = True
                n_reset = max_reset
            
            self.particles[reset_mask, 0] = np.random.uniform(
                self.x_coords.min(), self.x_coords.max(), n_reset
            )
            self.particles[reset_mask, 1] = np.random.uniform(
                self.y_coords.min(), self.y_coords.max(), n_reset
            )
            # ★ 리셋된 파티클의 나이를 분산
            self.particle_ages[reset_mask] = np.random.randint(0, 10, n_reset)
        
        # Z 좌표 업데이트
        xi = ((self.particles[:, 0] - self.gt[0]) / self.gt[1]).astype(int)
        yi = ((self.particles[:, 1] - self.gt[3]) / self.gt[5]).astype(int)
        xi = np.clip(xi, 0, self.cols - 1)
        yi = np.clip(yi, 0, self.rows - 1)
        self.particles[:, 2] = self.dem[yi, xi] * z_scale + 10  # 지면 위 10m
        
        # PolyData 생성
        points = pv.PolyData(self.particles)
        points['speed'] = self.particle_speeds
        points['age'] = 1.0 - (self.particle_ages / self.max_age)  # 젊을수록 밝게
        
        return points


# ═══════════════════════════════════════════════════════════════════════════
# 3D 애니메이션 뷰어 클래스
# ═══════════════════════════════════════════════════════════════════════════

class Animated3DViewer(QWidget):
    """
    KLAM21-K 3D 애니메이션 뷰어.
    
    시간에 따른 냉기류 흐름을 3D로 동적 시각화.
    """
    
    # 시점 프리셋
    VIEW_PRESETS = {
        '조감도 (45°)': {'azimuth': -60, 'elevation': 45},
        '조감도 (60°)': {'azimuth': -60, 'elevation': 60},
        '측면 (남쪽)': {'azimuth': 0, 'elevation': 15},
        '측면 (동쪽)': {'azimuth': 90, 'elevation': 15},
        '정면 (북쪽)': {'azimuth': 180, 'elevation': 15},
        '위에서 (수직)': {'azimuth': 0, 'elevation': 90},
    }
    
    # 시그널
    frame_changed = pyqtSignal(int)
    animation_finished = pyqtSignal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        if not HAS_PYVISTA:
            raise RuntimeError("PyVista가 필요합니다. 설치: pip install pyvista")
        if not HAS_PYVISTAQT:
            raise RuntimeError("PyVistaQt가 필요합니다. 설치: pip install pyvistaqt")
        
        self.setWindowTitle("KLAM21-K 3D 애니메이션 뷰어")
        self.resize(1200, 800)
        
        # 데이터
        self.dem = None
        self.geotransform = None
        self.results = []
        self.n_frames = 0
        self.current_frame = 0
        
        # 좌표 그리드
        self.X = None
        self.Y = None
        
        # 메쉬 참조
        self.terrain_mesh = None
        self.cold_air_mesh = None
        self.vector_actor = None
        
        # 애니메이션 상태
        self.is_playing = False
        self.play_timer = QTimer()
        self.play_timer.timeout.connect(self._on_timer_tick)
        
        # 파티클 애니메이션 타이머
        self.particle_timer = QTimer()
        self.particle_timer.timeout.connect(self._update_particles)
        
        # 애니메이터
        self.streamline_animator = None
        self.particle_animator = None
        
        # 시각화 설정
        self.z_scale = 3.0
        self.vector_subsample = 15
        self.vector_scale = 30.0
        self.show_terrain = True
        self.show_cold_air = True
        self.show_vectors = True
        self.show_streamlines = False
        self.show_particles = True  # 파티클 기본 ON
        self.terrain_opacity = 1.0
        self.cold_air_opacity = 0.7
        self.current_variable = 'H_eff'
        self.current_cmap = 'Blues'
        
        # UI 구성
        self._setup_ui()
    
    def _setup_ui(self):
        """UI 구성."""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(5, 5, 5, 5)
        main_layout.setSpacing(5)
        
        # ═══ 상단: PyVista 3D 뷰어 ═══
        try:
            self.plotter = QtInteractor(self)
            self.plotter.set_background('white')
            self.plotter.add_axes()
            main_layout.addWidget(self.plotter.interactor, stretch=1)
        except Exception as e:
            logger.error(f"PyVista 초기화 실패: {e}")
            error_label = QLabel(f"3D 뷰어 초기화 실패:\n{str(e)}")
            error_label.setStyleSheet("color: red; padding: 20px;")
            main_layout.addWidget(error_label)
            return
        
        # ═══ 하단: 컨트롤 패널 ═══
        control_frame = QFrame()
        control_frame.setFrameStyle(QFrame.StyledPanel)
        control_frame.setMaximumHeight(200)
        control_layout = QVBoxLayout(control_frame)
        control_layout.setContentsMargins(10, 5, 10, 5)
        
        # ─── 시간 컨트롤 ───
        time_group = QGroupBox("⏱️ 시간 조절")
        time_layout = QHBoxLayout(time_group)
        
        # 처음으로
        self.btn_first = QPushButton("⏮")
        self.btn_first.setFixedWidth(40)
        self.btn_first.clicked.connect(self._go_first)
        time_layout.addWidget(self.btn_first)
        
        # 이전 프레임
        self.btn_prev = QPushButton("◀")
        self.btn_prev.setFixedWidth(40)
        self.btn_prev.clicked.connect(self._go_prev)
        time_layout.addWidget(self.btn_prev)
        
        # 재생/일시정지
        self.btn_play = QPushButton("▶ 재생")
        self.btn_play.setFixedWidth(80)
        self.btn_play.setCheckable(True)
        self.btn_play.clicked.connect(self._toggle_play)
        time_layout.addWidget(self.btn_play)
        
        # 다음 프레임
        self.btn_next = QPushButton("▶")
        self.btn_next.setFixedWidth(40)
        self.btn_next.clicked.connect(self._go_next)
        time_layout.addWidget(self.btn_next)
        
        # 마지막으로
        self.btn_last = QPushButton("⏭")
        self.btn_last.setFixedWidth(40)
        self.btn_last.clicked.connect(self._go_last)
        time_layout.addWidget(self.btn_last)
        
        time_layout.addSpacing(20)
        
        # 시간 슬라이더
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setMinimum(0)
        self.time_slider.setMaximum(0)
        self.time_slider.valueChanged.connect(self._on_slider_changed)
        time_layout.addWidget(self.time_slider, stretch=1)
        
        # 시간 표시
        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setMinimumWidth(120)
        self.time_label.setFont(QFont("Consolas", 11))
        time_layout.addWidget(self.time_label)
        
        # 재생 속도
        time_layout.addWidget(QLabel("속도:"))
        self.speed_spin = QSpinBox()
        self.speed_spin.setRange(50, 2000)
        self.speed_spin.setValue(300)
        self.speed_spin.setSuffix(" ms")
        self.speed_spin.setToolTip("프레임 간격 (ms)")
        time_layout.addWidget(self.speed_spin)
        
        control_layout.addWidget(time_group)
        
        # ─── 시각화 옵션 ───
        options_layout = QHBoxLayout()
        
        # 변수 선택
        var_group = QGroupBox("📊 표시 변수")
        var_layout = QHBoxLayout(var_group)
        
        self.var_combo = QComboBox()
        self.var_combo.addItems([
            '냉기층 깊이 (H_eff)',
            '풍속 (Speed)',
            '온도 편차 (T_dev)',
        ])
        self.var_combo.currentIndexChanged.connect(self._on_variable_changed)
        var_layout.addWidget(self.var_combo)
        
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(COLORMAPS.keys())
        self.cmap_combo.currentTextChanged.connect(self._on_cmap_changed)
        var_layout.addWidget(self.cmap_combo)
        
        options_layout.addWidget(var_group)
        
        # 표시 옵션
        display_group = QGroupBox("🎨 표시")
        display_layout = QHBoxLayout(display_group)
        
        self.chk_terrain = QCheckBox("🏔️ 지형")
        self.chk_terrain.setChecked(True)
        self.chk_terrain.stateChanged.connect(self._on_display_changed)
        display_layout.addWidget(self.chk_terrain)
        
        self.chk_cold_air = QCheckBox("❄️ 냉기층")
        self.chk_cold_air.setChecked(True)
        self.chk_cold_air.stateChanged.connect(self._on_display_changed)
        display_layout.addWidget(self.chk_cold_air)
        
        self.chk_vectors = QCheckBox("➡️ 풍향벡터")
        self.chk_vectors.setChecked(False)  # 기본 OFF
        self.chk_vectors.stateChanged.connect(self._on_display_changed)
        display_layout.addWidget(self.chk_vectors)
        
        self.chk_streamlines = QCheckBox("〰️ 스트림라인")
        self.chk_streamlines.setChecked(False)
        self.chk_streamlines.stateChanged.connect(self._on_display_changed)
        self.chk_streamlines.setToolTip("냉기류 흐름 경로 표시")
        display_layout.addWidget(self.chk_streamlines)
        
        self.chk_particles = QCheckBox("💨 파티클")
        self.chk_particles.setChecked(True)  # 기본 ON
        self.chk_particles.stateChanged.connect(self._on_particles_toggled)
        self.chk_particles.setToolTip("냉기류 입자 애니메이션")
        display_layout.addWidget(self.chk_particles)
        
        options_layout.addWidget(display_group)
        
        # 시점 선택
        view_group = QGroupBox("👁️ 시점")
        view_layout = QHBoxLayout(view_group)
        
        self.view_combo = QComboBox()
        self.view_combo.addItems(self.VIEW_PRESETS.keys())
        self.view_combo.currentTextChanged.connect(self._on_view_changed)
        view_layout.addWidget(self.view_combo)
        
        self.btn_reset_view = QPushButton("초기화")
        self.btn_reset_view.clicked.connect(self._reset_view)
        view_layout.addWidget(self.btn_reset_view)
        
        options_layout.addWidget(view_group)
        
        # 내보내기
        export_group = QGroupBox("💾 내보내기")
        export_layout = QHBoxLayout(export_group)
        
        self.btn_export_gif = QPushButton("🎬 GIF 저장")
        self.btn_export_gif.clicked.connect(self._export_gif)
        export_layout.addWidget(self.btn_export_gif)
        
        self.btn_screenshot = QPushButton("📷 스크린샷")
        self.btn_screenshot.clicked.connect(self._save_screenshot)
        export_layout.addWidget(self.btn_screenshot)
        
        options_layout.addWidget(export_group)
        
        options_layout.addStretch()
        control_layout.addLayout(options_layout)
        
        main_layout.addWidget(control_frame)
    
    def set_data(self, dem: np.ndarray, 
                 geotransform: Tuple[float, ...],
                 results: List[Dict[str, np.ndarray]]):
        """
        시뮬레이션 데이터 설정.
        
        Args:
            dem: DEM 배열
            geotransform: GDAL geotransform
            results: KLAM21-K 결과 리스트 [{H, u, v, T_deviation, time}, ...]
        """
        self.dem = dem
        self.geotransform = geotransform
        self.results = results
        self.n_frames = len(results)
        self.current_frame = 0
        
        # 좌표 그리드 생성
        rows, cols = dem.shape
        x_coords = geotransform[0] + np.arange(cols) * geotransform[1]
        y_coords = geotransform[3] + np.arange(rows) * geotransform[5]
        self.X, self.Y = np.meshgrid(x_coords, y_coords)
        
        # 애니메이터 초기화
        self.streamline_animator = StreamlineAnimator(dem, geotransform)
        self.particle_animator = ParticleAnimator(dem, geotransform)
        self.particle_animator.initialize_particles(800)  # 더 많은 파티클
        
        # 슬라이더 범위 설정
        self.time_slider.setMaximum(max(0, self.n_frames - 1))
        self.time_slider.setValue(0)
        
        # 초기 렌더링
        self._render_frame(0)
        self._update_time_label()
        
        # 시점 설정
        self._on_view_changed(self.view_combo.currentText())
        
        # 파티클 애니메이션 자동 시작
        if self.chk_particles.isChecked():
            self.particle_timer.start(33)  # 30 FPS (더 부드럽게)
        
        # 🆕 자동 재생 시작 (2초 후)
        QTimer.singleShot(2000, self._start_auto_play)
    
    def _get_frame_data(self, frame_idx: int) -> Dict[str, Any]:
        """특정 프레임 데이터 반환."""
        if frame_idx < 0 or frame_idx >= self.n_frames:
            frame_idx = 0
        
        r = self.results[frame_idx]
        H = r.get('H', np.zeros_like(self.dem))
        H_eff = r.get('H_eff', H * (5/12))
        u = r.get('u', np.zeros_like(self.dem))
        v = r.get('v', np.zeros_like(self.dem))
        T_dev = r.get('T_deviation', np.zeros_like(self.dem))
        time_sec = r.get('time', frame_idx * 600)  # 기본 10분 간격
        
        speed = np.sqrt(u**2 + v**2)
        
        return {
            'H': H,
            'H_eff': H_eff,
            'u': u,
            'v': v,
            'speed': speed,
            'T_deviation': T_dev,
            'time_sec': time_sec,
            'time_min': time_sec / 60,
        }
    
    def _render_frame(self, frame_idx: int):
        """특정 프레임 렌더링 (파티클 연속성 유지)."""
        if self.dem is None or not hasattr(self, 'plotter'):
            return
        
        try:
            data = self._get_frame_data(frame_idx)
            
            # ★ 파티클 제외하고 개별 actor만 제거 (연속성 유지)
            actors_to_remove = ['terrain', 'cold_air', 'vectors', 'streamlines', 'time_text', 'auto_play_info']
            for actor_name in actors_to_remove:
                try:
                    self.plotter.remove_actor(actor_name)
                except:
                    pass
            
            # 지형 메쉬
            if self.show_terrain:
                Z_terrain = self.dem * self.z_scale
                terrain_grid = pv.StructuredGrid(self.X, self.Y, Z_terrain)
                terrain_grid['고도'] = self.dem.flatten(order='F')
                
                self.plotter.add_mesh(
                    terrain_grid,
                    scalars='고도',
                    cmap='terrain',
                    opacity=self.terrain_opacity,
                    show_scalar_bar=False,
                    name='terrain'
                )
            
            # 냉기층 메쉬 (지형 위에 오버레이)
            if self.show_cold_air:
                # 냉기층 상단 높이
                cold_air_top = self.dem + data['H_eff']
                Z_cold = cold_air_top * self.z_scale
                
                cold_grid = pv.StructuredGrid(self.X, self.Y, Z_cold)
                
                # 표시 변수 선택
                var_idx = self.var_combo.currentIndex()
                if var_idx == 0:
                    scalar_data = data['H_eff']
                    scalar_name = '냉기층 깊이 [m]'
                elif var_idx == 1:
                    scalar_data = data['speed']
                    scalar_name = '풍속 [m/s]'
                else:
                    scalar_data = data['T_deviation']
                    scalar_name = '온도 편차 [K]'
                
                cold_grid[scalar_name] = scalar_data.flatten(order='F')
                
                self.plotter.add_mesh(
                    cold_grid,
                    scalars=scalar_name,
                    cmap=self.current_cmap,
                    opacity=self.cold_air_opacity,
                    show_scalar_bar=True,
                    scalar_bar_args={'title': scalar_name, 'vertical': True},
                    name='cold_air'
                )
            
            # 풍향 벡터
            if self.show_vectors:
                self._add_wind_vectors(data)
            
            # 스트림라인 (흐름 경로)
            if self.show_streamlines and self.streamline_animator is not None:
                self._add_streamlines(data)
            
            # 축 추가
            self.plotter.add_axes()
            
            # 시간 텍스트
            time_min = data['time_min']
            hours = int(time_min // 60)
            mins = int(time_min % 60)
            self.plotter.add_text(
                f"시간: {hours:02d}:{mins:02d}",
                position='upper_left',
                font_size=12,
                color='black',
                name='time_text'
            )
            
            self.plotter.update()
            
        except Exception as e:
            logger.error(f"프레임 렌더링 실패: {e}")
            import traceback
            traceback.print_exc()
    
    def _add_wind_vectors(self, data: Dict):
        """풍향 벡터 추가."""
        try:
            # 서브샘플링
            step = self.vector_subsample
            rows, cols = self.dem.shape
            
            # 서브샘플 인덱스
            y_idx = np.arange(step//2, rows, step)
            x_idx = np.arange(step//2, cols, step)
            
            # 좌표
            X_sub = self.X[np.ix_(y_idx, x_idx)]
            Y_sub = self.Y[np.ix_(y_idx, x_idx)]
            Z_sub = (self.dem[np.ix_(y_idx, x_idx)] + data['H_eff'][np.ix_(y_idx, x_idx)]) * self.z_scale
            
            # 벡터 성분
            u_sub = data['u'][np.ix_(y_idx, x_idx)]
            v_sub = data['v'][np.ix_(y_idx, x_idx)]
            w_sub = np.zeros_like(u_sub)  # 수직 성분 없음
            
            # 화살표 크기 (풍속 비례)
            speed_sub = data['speed'][np.ix_(y_idx, x_idx)]
            
            # 시작점
            points = np.column_stack([
                X_sub.flatten(),
                Y_sub.flatten(),
                Z_sub.flatten()
            ])
            
            # 방향 벡터 (정규화)
            directions = np.column_stack([
                u_sub.flatten(),
                v_sub.flatten(),
                w_sub.flatten()
            ])
            
            # 유효한 벡터만 선택
            magnitudes = np.linalg.norm(directions, axis=1)
            valid = magnitudes > 0.01
            
            if np.sum(valid) > 0:
                points_valid = points[valid]
                directions_valid = directions[valid]
                magnitudes_valid = magnitudes[valid]
                
                # 정규화
                directions_norm = directions_valid / magnitudes_valid[:, np.newaxis]
                
                # PyVista 화살표 생성
                arrows = pv.PolyData(points_valid)
                arrows['vectors'] = directions_norm * self.vector_scale
                arrows['speed'] = magnitudes_valid
                
                # 화살표 글리프
                glyphs = arrows.glyph(
                    orient='vectors',
                    scale='speed',
                    factor=self.vector_scale,
                    geom=pv.Arrow()
                )
                
                self.plotter.add_mesh(
                    glyphs,
                    scalars='speed',
                    cmap='Greens',
                    show_scalar_bar=False,
                    name='vectors'
                )
                
        except Exception as e:
            logger.warning(f"벡터 추가 실패: {e}")
    
    def _update_time_label(self):
        """시간 레이블 업데이트."""
        if self.n_frames == 0:
            self.time_label.setText("--:-- / --:--")
            return
        
        # 현재 시간
        current_data = self._get_frame_data(self.current_frame)
        current_min = current_data['time_min']
        cur_h, cur_m = int(current_min // 60), int(current_min % 60)
        
        # 총 시간
        last_data = self._get_frame_data(self.n_frames - 1)
        total_min = last_data['time_min']
        tot_h, tot_m = int(total_min // 60), int(total_min % 60)
        
        self.time_label.setText(f"{cur_h:02d}:{cur_m:02d} / {tot_h:02d}:{tot_m:02d}")
    
    # ═══ 재생 컨트롤 ═══
    
    def _start_auto_play(self):
        """자동 재생 시작 (데이터 로드 후 자동 호출)."""
        if self.n_frames > 1 and not self.is_playing:
            self._play()
            # 안내 메시지
            self.plotter.add_text(
                "▶ 자동 재생 시작 | 마우스로 회전/줌 가능",
                position='lower_left',
                font_size=10,
                color='green',
                name='auto_play_info'
            )
            # 3초 후 안내 메시지 제거
            QTimer.singleShot(3000, lambda: self._remove_auto_play_info())
    
    def _remove_auto_play_info(self):
        """자동 재생 안내 메시지 제거."""
        try:
            self.plotter.remove_actor('auto_play_info')
        except:
            pass
    
    def _toggle_play(self):
        """재생/일시정지 토글."""
        if self.is_playing:
            self._pause()
        else:
            self._play()
    
    def _play(self):
        """재생 시작."""
        if self.n_frames <= 1:
            return
        
        self.is_playing = True
        self.btn_play.setText("⏸ 일시정지")
        self.btn_play.setChecked(True)
        self.play_timer.start(self.speed_spin.value())
    
    def _pause(self):
        """일시정지."""
        self.is_playing = False
        self.btn_play.setText("▶ 재생")
        self.btn_play.setChecked(False)
        self.play_timer.stop()
    
    def _on_timer_tick(self):
        """타이머 틱 - 다음 프레임."""
        next_frame = self.current_frame + 1
        
        if next_frame >= self.n_frames:
            # 끝에 도달하면 처음으로 (루프)
            next_frame = 0
        
        self.current_frame = next_frame
        self.time_slider.blockSignals(True)
        self.time_slider.setValue(next_frame)
        self.time_slider.blockSignals(False)
        
        self._render_frame(next_frame)
        self._update_time_label()
        self.frame_changed.emit(next_frame)
    
    def _on_slider_changed(self, value):
        """슬라이더 값 변경."""
        self.current_frame = value
        self._render_frame(value)
        self._update_time_label()
        self.frame_changed.emit(value)
    
    def _go_first(self):
        """처음 프레임으로."""
        self.time_slider.setValue(0)
    
    def _go_prev(self):
        """이전 프레임."""
        new_val = max(0, self.current_frame - 1)
        self.time_slider.setValue(new_val)
    
    def _go_next(self):
        """다음 프레임."""
        new_val = min(self.n_frames - 1, self.current_frame + 1)
        self.time_slider.setValue(new_val)
    
    def _go_last(self):
        """마지막 프레임으로."""
        self.time_slider.setValue(self.n_frames - 1)
    
    # ═══ 옵션 변경 ═══
    
    def _on_variable_changed(self, index):
        """표시 변수 변경."""
        self._render_frame(self.current_frame)
    
    def _on_cmap_changed(self, cmap_name):
        """색상 맵 변경."""
        self.current_cmap = COLORMAPS.get(cmap_name, 'Blues')
        self._render_frame(self.current_frame)
    
    def _on_display_changed(self):
        """표시 옵션 변경."""
        self.show_terrain = self.chk_terrain.isChecked()
        self.show_cold_air = self.chk_cold_air.isChecked()
        self.show_vectors = self.chk_vectors.isChecked()
        self.show_streamlines = self.chk_streamlines.isChecked()
        self._render_frame(self.current_frame)
    
    def _on_particles_toggled(self, state):
        """파티클 애니메이션 토글."""
        self.show_particles = bool(state)
        if self.show_particles and self.particle_animator is not None:
            self.particle_timer.start(50)
        else:
            self.particle_timer.stop()
            # 파티클 제거
            try:
                self.plotter.remove_actor('particles')
                self.plotter.update()
            except Exception:
                pass
    
    def _add_streamlines(self, data: Dict):
        """스트림라인 추가."""
        if self.streamline_animator is None:
            return
        
        try:
            streamlines = self.streamline_animator.create_streamlines(
                data['u'], data['v'],
                n_seeds=60,
                z_scale=self.z_scale
            )
            
            if streamlines is not None and streamlines.n_points > 0:
                self.plotter.add_mesh(
                    streamlines,
                    scalars='speed',
                    cmap='plasma',
                    line_width=2,
                    show_scalar_bar=False,
                    name='streamlines'
                )
        except Exception as e:
            logger.warning(f"스트림라인 추가 실패: {e}")
    
    def _update_particles(self):
        """파티클 위치 업데이트 (실시간) - 별도 렌더링 사이클."""
        if not self.show_particles or self.particle_animator is None:
            return
        
        if self.dem is None or not self.results:
            return
        
        try:
            data = self._get_frame_data(self.current_frame)
            
            # 파티클 위치 업데이트 (작은 dt로 부드럽게)
            particles = self.particle_animator.update_particles(
                data['u'], data['v'],
                dt=0.3,  # 더 작은 시간 스텝
                z_scale=self.z_scale
            )
            
            if particles is not None and particles.n_points > 0:
                # ★ 파티클만 업데이트 (다른 요소 건드리지 않음)
                try:
                    self.plotter.remove_actor('particles')
                except:
                    pass
                
                # 파티클 포인트 크기를 속도에 따라 조절
                speeds = particles['speed']
                sizes = 4 + (speeds / (speeds.max() + 0.01)) * 6  # 4~10
                
                self.plotter.add_mesh(
                    particles,
                    scalars='speed',
                    cmap='plasma',
                    point_size=8,
                    render_points_as_spheres=True,
                    show_scalar_bar=False,
                    opacity=0.9,  # 약간 투명하게
                    name='particles'
                )
                
                # ★ 전체 렌더링 갱신 없이 파티클만 갱신
                # self.plotter.update()는 호출하지 않음 - 자동 갱신됨
                
        except Exception as e:
            pass  # 조용히 실패
    
    def _on_view_changed(self, view_name):
        """시점 변경."""
        if view_name in self.VIEW_PRESETS:
            preset = self.VIEW_PRESETS[view_name]
            try:
                self.plotter.camera_position = 'iso'
                self.plotter.camera.azimuth = preset['azimuth']
                self.plotter.camera.elevation = preset['elevation']
                self.plotter.reset_camera()
                self.plotter.update()
            except Exception as e:
                logger.warning(f"시점 변경 실패: {e}")
    
    def _reset_view(self):
        """시점 초기화."""
        try:
            self.plotter.reset_camera()
            self.plotter.camera_position = 'iso'
            self.plotter.update()
        except Exception:
            pass
    
    # ═══ 내보내기 ═══
    
    def _export_gif(self):
        """GIF 애니메이션 내보내기."""
        if self.n_frames < 2:
            QMessageBox.warning(self, "알림", "프레임이 2개 이상 필요합니다.")
            return
        
        # 저장 경로 선택
        filepath, _ = QFileDialog.getSaveFileName(
            self, "GIF 저장", "", "GIF 파일 (*.gif)"
        )
        
        if not filepath:
            return
        
        if not filepath.endswith('.gif'):
            filepath += '.gif'
        
        try:
            # 진행 대화상자
            progress = QProgressDialog("GIF 생성 중...", "취소", 0, self.n_frames, self)
            progress.setWindowModality(Qt.WindowModal)
            progress.show()
            
            # 임시 폴더에 프레임 저장
            temp_dir = tempfile.mkdtemp()
            frame_paths = []
            
            for i in range(self.n_frames):
                if progress.wasCanceled():
                    break
                
                progress.setValue(i)
                progress.setLabelText(f"프레임 {i+1}/{self.n_frames} 렌더링 중...")
                
                # 프레임 렌더링
                self._render_frame(i)
                
                # 스크린샷 저장
                frame_path = os.path.join(temp_dir, f"frame_{i:04d}.png")
                self.plotter.screenshot(frame_path)
                frame_paths.append(frame_path)
            
            progress.setLabelText("GIF 생성 중...")
            
            # GIF 생성 (imageio 사용)
            try:
                import imageio
                
                images = []
                for fp in frame_paths:
                    images.append(imageio.imread(fp))
                
                duration = self.speed_spin.value() / 1000.0  # ms -> sec
                imageio.mimsave(filepath, images, duration=duration, loop=0)
                
                progress.close()
                QMessageBox.information(self, "완료", f"GIF 저장 완료:\n{filepath}")
                
            except ImportError:
                progress.close()
                QMessageBox.warning(
                    self, "경고", 
                    "imageio 라이브러리가 필요합니다.\n"
                    "설치: pip install imageio"
                )
            
            # 임시 파일 정리
            for fp in frame_paths:
                try:
                    os.remove(fp)
                except:
                    pass
            try:
                os.rmdir(temp_dir)
            except:
                pass
                
        except Exception as e:
            QMessageBox.critical(self, "오류", f"GIF 생성 실패:\n{str(e)}")
    
    def _save_screenshot(self):
        """현재 프레임 스크린샷 저장."""
        filepath, _ = QFileDialog.getSaveFileName(
            self, "스크린샷 저장", "", "PNG 파일 (*.png);;JPEG 파일 (*.jpg)"
        )
        
        if filepath:
            try:
                self.plotter.screenshot(filepath)
                QMessageBox.information(self, "완료", f"스크린샷 저장 완료:\n{filepath}")
            except Exception as e:
                QMessageBox.critical(self, "오류", f"저장 실패:\n{str(e)}")
    
    def closeEvent(self, event):
        """창 닫기 이벤트."""
        self._pause()
        # 파티클 타이머 정지
        if hasattr(self, 'particle_timer'):
            self.particle_timer.stop()
        if hasattr(self, 'plotter'):
            try:
                self.plotter.close()
            except:
                pass
        super().closeEvent(event)


# ═══════════════════════════════════════════════════════════════════════════
# 편의 함수
# ═══════════════════════════════════════════════════════════════════════════

def create_animated_3d_viewer(dem: np.ndarray,
                              geotransform: Tuple[float, ...],
                              results: List[Dict],
                              parent=None) -> Optional[Animated3DViewer]:
    """
    3D 애니메이션 뷰어 생성 및 데이터 설정.
    
    Args:
        dem: DEM 배열
        geotransform: GDAL geotransform
        results: KLAM21-K 결과 리스트
        parent: 부모 위젯
    
    Returns:
        Animated3DViewer 인스턴스 또는 None
    """
    if not HAS_PYVISTA or not HAS_PYVISTAQT:
        return None
    
    try:
        viewer = Animated3DViewer(parent)
        viewer.set_data(dem, geotransform, results)
        return viewer
    except Exception as e:
        logger.error(f"3D 뷰어 생성 실패: {e}")
        return None


def check_3d_animation_available() -> Dict[str, bool]:
    """3D 애니메이션 기능 가용성 확인."""
    return {
        'pyvista': HAS_PYVISTA,
        'pyvistaqt': HAS_PYVISTAQT,
        'qt': HAS_QT,
        'available': HAS_PYVISTA and HAS_PYVISTAQT and HAS_QT,
    }
