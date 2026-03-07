"""
integrated_3d_viewer.py - KLAM21-K 통합 3D 뷰어 v2

개선 사항:
  - 유체처럼 흐르는 입자 시스템 (궤적 없이 점만)
  - 단면도 분석 내장 (3D 뷰어 내에서 바로 표시)
  - 부드러운 프레임 전환 (보간)
  - 냉기층 볼륨 + 온도 지표면

Author: KLAM21-K Development Team
Version: 2.1.0
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════
# 의존성 확인
# ═══════════════════════════════════════════════════════════════════════════

HAS_PYVISTA = False
HAS_PYVISTAQT = False
HAS_QT = False
HAS_MATPLOTLIB = False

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
        QSplitter, QFrame, QMessageBox, QSizePolicy
    )
    from PyQt5.QtCore import Qt, QTimer, pyqtSignal
    from PyQt5.QtGui import QFont
    HAS_QT = True
except ImportError:
    pass

try:
    import matplotlib
    matplotlib.use('Qt5Agg')
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    pass


# ═══════════════════════════════════════════════════════════════════════════
# 유체 입자 시스템
# ═══════════════════════════════════════════════════════════════════════════

class FluidParticleSystem:
    """
    유체 흐름 입자 시스템.
    
    - 많은 수의 작은 입자 (점)
    - 부드러운 속도 스무딩
    - 속도에 따른 투명도/크기 변화
    - 궤적 없이 점만 표시
    - v3.13.1: 줌에 따른 입자 수 동적 조절
    """
    
    def __init__(self, dem: np.ndarray, geotransform: Tuple[float, ...],
                 n_particles: int = 3000):
        self.dem = dem
        self.gt = geotransform
        self.rows, self.cols = dem.shape
        self.base_n_particles = n_particles
        self.n_particles = n_particles
        
        # 좌표 범위
        self.x_min = self.gt[0]
        self.x_max = self.gt[0] + self.cols * self.gt[1]
        self.y_min = self.gt[3] + self.rows * self.gt[5]
        self.y_max = self.gt[3]
        
        # 입자 상태
        self.positions = None
        self.velocities = None
        self.ages = None
        self.max_age = 50
        
        # 🆕 v3.14.1: 궤적 효과 (잔상)
        self.trail_length = 3  # 궤적 길이
        self.trail_history = []  # 과거 위치 저장
        
        self._initialize()
    
    def set_particle_count(self, zoom_factor: float):
        """줌 레벨에 따라 입자 수 조절.
        
        줌인하면 입자 수 감소, 줌아웃하면 입자 수 증가.
        """
        # zoom_factor가 크면 줌인 상태
        # 줌인: 입자 수 감소 (밀도 유지)
        # 줌아웃: 입자 수 증가
        new_n = int(self.base_n_particles / max(zoom_factor, 0.5))
        new_n = np.clip(new_n, 500, 5000)
        
        if abs(new_n - self.n_particles) > 200:  # 변화가 클 때만 조절
            self.n_particles = new_n
            self._initialize()
    
    def _initialize(self):
        """입자 초기화."""
        x = np.random.uniform(self.x_min, self.x_max, self.n_particles)
        y = np.random.uniform(self.y_min, self.y_max, self.n_particles)
        
        xi = np.clip(((x - self.gt[0]) / self.gt[1]).astype(int), 0, self.cols - 1)
        yi = np.clip(((y - self.gt[3]) / self.gt[5]).astype(int), 0, self.rows - 1)
        z = self.dem[yi, xi]
        
        self.positions = np.column_stack([x, y, z])
        self.velocities = np.zeros((self.n_particles, 2))
        self.ages = np.random.randint(0, self.max_age, self.n_particles)
        
        # 궤적 초기화
        self.trail_history = []
    
    def update(self, u: np.ndarray, v: np.ndarray, 
               z_scale: float = 1.0, dt: float = 0.5) -> Optional[Any]:
        """입자 업데이트.
        
        v3.14.1 수정:
        - y 방향 부호 수정 (래스터 좌표계)
        - v > 0 → 남쪽 이동 → y 좌표 감소
        - 1.5배 빠른 속도
        - 궤적 효과 추가
        """
        if not HAS_PYVISTA:
            return None
        
        # 🆕 현재 위치 저장 (궤적용)
        if self.positions is not None:
            self.trail_history.append(self.positions.copy())
            if len(self.trail_history) > self.trail_length:
                self.trail_history.pop(0)
        
        # 속도 보간
        xi = np.clip(((self.positions[:, 0] - self.gt[0]) / self.gt[1]).astype(int), 
                     0, self.cols - 1)
        yi = np.clip(((self.positions[:, 1] - self.gt[3]) / self.gt[5]).astype(int), 
                     0, self.rows - 1)
        
        u_p = u[yi, xi]
        v_p = v[yi, xi]
        
        # 속도 스무딩
        alpha = 0.25
        self.velocities[:, 0] = (1 - alpha) * self.velocities[:, 0] + alpha * u_p
        self.velocities[:, 1] = (1 - alpha) * self.velocities[:, 1] + alpha * v_p
        
        # 위치 업데이트 (🆕 1.5배 빠른 속도)
        # x 방향: u > 0 → 동쪽 → x 증가
        # y 방향: v > 0 → 남쪽 → y 감소 (지리좌표계, gt[5] < 0)
        speed_factor = 9.0 * dt  # 6.0 → 9.0 (1.5배)
        self.positions[:, 0] += self.velocities[:, 0] * self.gt[1] * speed_factor
        self.positions[:, 1] += self.velocities[:, 1] * self.gt[5] * speed_factor  # gt[5] 부호 그대로 사용
        
        # 나이 증가
        self.ages += 1
        
        # 재생성
        respawn = (
            (self.positions[:, 0] < self.x_min) |
            (self.positions[:, 0] > self.x_max) |
            (self.positions[:, 1] < self.y_min) |
            (self.positions[:, 1] > self.y_max) |
            (self.ages > self.max_age)
        )
        
        n_respawn = np.sum(respawn)
        if n_respawn > 0:
            self.positions[respawn, 0] = np.random.uniform(self.x_min, self.x_max, n_respawn)
            self.positions[respawn, 1] = np.random.uniform(self.y_min, self.y_max, n_respawn)
            self.velocities[respawn] = 0
            self.ages[respawn] = 0
        
        # Z 좌표
        xi = np.clip(((self.positions[:, 0] - self.gt[0]) / self.gt[1]).astype(int), 
                     0, self.cols - 1)
        yi = np.clip(((self.positions[:, 1] - self.gt[3]) / self.gt[5]).astype(int), 
                     0, self.rows - 1)
        self.positions[:, 2] = (self.dem[yi, xi] + 2) * z_scale
        
        # 속력
        speeds = np.sqrt(self.velocities[:, 0]**2 + self.velocities[:, 1]**2)
        max_speed = max(np.percentile(speeds, 90), 0.05)
        
        # PolyData (점만)
        particles = pv.PolyData(self.positions)
        particles['speed'] = speeds
        particles['opacity'] = np.clip(speeds / max_speed * 0.8 + 0.2, 0.3, 1.0)
        
        return particles


# ═══════════════════════════════════════════════════════════════════════════
# 프레임 보간기
# ═══════════════════════════════════════════════════════════════════════════

class FrameInterpolator:
    """프레임 간 부드러운 보간."""
    
    def __init__(self, results: List[Dict], n_interp: int = 4):
        self.results = results
        self.n_interp = n_interp
        self.n_original = len(results)
        self.n_total = max(1, (self.n_original - 1) * (n_interp + 1) + 1)
    
    def get_frame(self, frame_idx: int) -> Dict[str, np.ndarray]:
        """보간된 프레임 반환."""
        if self.n_original <= 1:
            return self.results[0] if self.results else {}
        
        frames_per_segment = self.n_interp + 1
        segment_idx = min(frame_idx // frames_per_segment, self.n_original - 2)
        local_idx = frame_idx % frames_per_segment
        t = local_idx / frames_per_segment
        
        r1 = self.results[segment_idx]
        r2 = self.results[min(segment_idx + 1, self.n_original - 1)]
        
        interpolated = {}
        for key in ['H', 'H_eff', 'u', 'v', 'T_deviation']:
            if key in r1 and key in r2:
                interpolated[key] = r1[key] * (1 - t) + r2[key] * t
            elif key in r1:
                interpolated[key] = r1[key]
        
        t1 = r1.get('time', segment_idx * 600)
        t2 = r2.get('time', (segment_idx + 1) * 600)
        interpolated['time'] = t1 * (1 - t) + t2 * t
        
        return interpolated


# ═══════════════════════════════════════════════════════════════════════════
# 단면도 분석기
# ═══════════════════════════════════════════════════════════════════════════

class CrossSectionAnalyzer:
    """단면도 분석 - 냉기층 수직 구조."""
    
    def __init__(self, dem: np.ndarray, geotransform: Tuple[float, ...],
                 results: List[Dict], n_samples: int = 100):
        self.dem = dem
        self.gt = geotransform
        self.results = results
        self.n_samples = n_samples
        self.rows, self.cols = dem.shape
    
    def compute_section(self, x1: float, y1: float, x2: float, y2: float,
                       frame_idx: int = 0) -> Dict[str, np.ndarray]:
        """단면 계산."""
        # 단면 경로 샘플링
        distances = np.linspace(0, 1, self.n_samples)
        x_path = x1 + (x2 - x1) * distances
        y_path = y1 + (y2 - y1) * distances
        
        # 인덱스 변환
        xi = np.clip(((x_path - self.gt[0]) / self.gt[1]).astype(int), 0, self.cols - 1)
        yi = np.clip(((y_path - self.gt[3]) / self.gt[5]).astype(int), 0, self.rows - 1)
        
        # 지형 고도
        terrain = self.dem[yi, xi]
        
        # 실제 거리 (m)
        total_dist = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        dist_axis = distances * total_dist
        
        # 결과 데이터
        if frame_idx < len(self.results):
            r = self.results[frame_idx]
            H = r.get('H', np.zeros_like(self.dem))
            H_eff = r.get('H_eff', H * (5/12))
            T_dev = r.get('T_deviation', np.zeros_like(self.dem))
            
            h_section = H[yi, xi]
            h_eff_section = H_eff[yi, xi]
            t_section = T_dev[yi, xi]
        else:
            h_section = np.zeros(self.n_samples)
            h_eff_section = np.zeros(self.n_samples)
            t_section = np.zeros(self.n_samples)
        
        return {
            'distance': dist_axis,
            'terrain': terrain,
            'H': h_section,
            'H_eff': h_eff_section,
            'T_deviation': t_section,
            'cold_air_top': terrain + h_eff_section,
        }


# ═══════════════════════════════════════════════════════════════════════════
# 통합 3D 뷰어
# ═══════════════════════════════════════════════════════════════════════════

class Integrated3DViewer(QWidget):
    """
    KLAM21-K 통합 3D 뷰어 v2.
    
    - 유체 입자 시스템 (점만, 궤적 없음)
    - 단면도 분석 내장
    - 부드러운 애니메이션
    """
    
    VIEW_PRESETS = {
        '조감도 (45°)': {'azimuth': -60, 'elevation': 45},
        '조감도 (60°)': {'azimuth': -60, 'elevation': 60},
        '측면 (남쪽)': {'azimuth': 0, 'elevation': 15},
        '위에서': {'azimuth': 0, 'elevation': 90},
    }
    
    frame_changed = pyqtSignal(int)
    section_selected = pyqtSignal(float, float, float, float)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        if not HAS_PYVISTA or not HAS_PYVISTAQT:
            raise RuntimeError("PyVista 필요: pip install pyvista pyvistaqt")
        
        self.setWindowTitle("KLAM21-K 통합 3D 뷰어")
        self.resize(1400, 950)
        
        # 데이터
        self.dem = None
        self.geotransform = None
        self.results = []
        self.interpolator = None
        self.n_frames = 0
        self.current_frame = 0
        self.X = None
        self.Y = None
        
        # 입자 시스템
        self.particle_system = None
        self._particle_actor = None  # ★ 입자 메쉬 재사용용
        
        # 단면 분석
        self.section_analyzer = None
        self.section_start = None
        self.section_end = None
        self.section_mode = False
        
        # 애니메이션
        self.is_playing = False
        self.play_timer = QTimer()
        self.play_timer.timeout.connect(self._on_timer_tick)
        
        self.particle_timer = QTimer()
        self.particle_timer.timeout.connect(self._update_particles)
        
        # 설정
        self.z_scale = 3.0
        self.show_terrain = True
        self.show_cold_volume = True
        self.show_particles = True
        self.show_temp = True
        self.interp_frames = 8  # 🆕 보간 프레임 증가 (더 부드러운 전환)
        
        self._setup_ui()
    
    def _setup_ui(self):
        """UI 구성."""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(5, 5, 5, 5)
        
        # ═══ 메인 스플리터 (3D 뷰어 + 단면도) ═══
        splitter = QSplitter(Qt.Vertical)
        
        # ─── 3D 뷰어 ───
        viewer_widget = QWidget()
        viewer_layout = QVBoxLayout(viewer_widget)
        viewer_layout.setContentsMargins(0, 0, 0, 0)
        
        self.plotter = QtInteractor(viewer_widget)
        self.plotter.set_background('white')
        self.plotter.add_axes()
        
        # 🆕 클릭 이벤트 설정 (enable_point_picking 사용)
        # track_click_position 대신 enable_surface_point_picking 사용
        self.plotter.enable_surface_point_picking(
            callback=self._on_surface_click,
            show_message=False,
            show_point=True,
            point_size=15,
            color='red'
        )
        
        viewer_layout.addWidget(self.plotter.interactor)
        
        splitter.addWidget(viewer_widget)
        
        # ─── 단면도 패널 ───
        if HAS_MATPLOTLIB:
            section_widget = QWidget()
            section_layout = QVBoxLayout(section_widget)
            section_layout.setContentsMargins(5, 5, 5, 5)
            
            section_header = QHBoxLayout()
            section_header.addWidget(QLabel("📐 단면도 분석"))
            self.section_status = QLabel("단면 미설정 - '📐 단면 선택' 버튼 클릭 후 3D 뷰어에서 두 점 지정")
            self.section_status.setStyleSheet("color: #666;")
            section_header.addWidget(self.section_status)
            section_header.addStretch()
            section_layout.addLayout(section_header)
            
            # Matplotlib 캔버스
            self.section_fig = Figure(figsize=(12, 2.5))
            self.section_canvas = FigureCanvasQTAgg(self.section_fig)
            self.section_canvas.setMinimumHeight(180)
            section_layout.addWidget(self.section_canvas)
            
            splitter.addWidget(section_widget)
            splitter.setSizes([700, 200])
        
        main_layout.addWidget(splitter, stretch=1)
        
        # ═══ 컨트롤 패널 ═══
        control_layout = QVBoxLayout()
        control_layout.setContentsMargins(0, 5, 0, 0)
        
        # ─── 시간 컨트롤 ───
        time_layout = QHBoxLayout()
        
        self.btn_first = QPushButton("⏮")
        self.btn_first.setFixedWidth(35)
        self.btn_first.clicked.connect(lambda: self.time_slider.setValue(0))
        time_layout.addWidget(self.btn_first)
        
        self.btn_prev = QPushButton("◀")
        self.btn_prev.setFixedWidth(35)
        self.btn_prev.clicked.connect(lambda: self.time_slider.setValue(max(0, self.current_frame - 1)))
        time_layout.addWidget(self.btn_prev)
        
        self.btn_play = QPushButton("▶ 재생")
        self.btn_play.setFixedWidth(80)
        self.btn_play.setCheckable(True)
        self.btn_play.clicked.connect(self._toggle_play)
        time_layout.addWidget(self.btn_play)
        
        self.btn_next = QPushButton("▶")
        self.btn_next.setFixedWidth(35)
        self.btn_next.clicked.connect(lambda: self.time_slider.setValue(min(self.n_frames - 1, self.current_frame + 1)))
        time_layout.addWidget(self.btn_next)
        
        self.btn_last = QPushButton("⏭")
        self.btn_last.setFixedWidth(35)
        self.btn_last.clicked.connect(lambda: self.time_slider.setValue(self.n_frames - 1))
        time_layout.addWidget(self.btn_last)
        
        time_layout.addSpacing(10)
        
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setMinimum(0)
        self.time_slider.valueChanged.connect(self._on_slider_changed)
        time_layout.addWidget(self.time_slider, stretch=1)
        
        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setMinimumWidth(90)
        self.time_label.setFont(QFont("Consolas", 10))
        time_layout.addWidget(self.time_label)
        
        time_layout.addWidget(QLabel("속도:"))
        self.speed_spin = QSpinBox()
        self.speed_spin.setRange(30, 500)
        self.speed_spin.setValue(80)
        self.speed_spin.setSuffix("ms")
        time_layout.addWidget(self.speed_spin)
        
        control_layout.addLayout(time_layout)
        
        # ─── 옵션 ───
        options_layout = QHBoxLayout()
        
        # 표시 요소
        self.chk_terrain = QCheckBox("🏔️ 지형")
        self.chk_terrain.setChecked(True)
        self.chk_terrain.stateChanged.connect(self._on_display_changed)
        options_layout.addWidget(self.chk_terrain)
        
        self.chk_volume = QCheckBox("❄️ 냉기층")
        self.chk_volume.setChecked(True)
        self.chk_volume.stateChanged.connect(self._on_display_changed)
        options_layout.addWidget(self.chk_volume)
        
        self.chk_particles = QCheckBox("💨 바람입자")
        self.chk_particles.setChecked(True)
        self.chk_particles.stateChanged.connect(self._on_particles_changed)
        options_layout.addWidget(self.chk_particles)
        
        self.chk_temp = QCheckBox("🌡️ 온도")
        self.chk_temp.setChecked(True)
        self.chk_temp.stateChanged.connect(self._on_display_changed)
        options_layout.addWidget(self.chk_temp)
        
        options_layout.addSpacing(10)
        
        # 🆕 컬러맵 선택
        options_layout.addWidget(QLabel("팔레트:"))
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems([
            'coolwarm',    # 파랑-흰-빨강 (기본)
            'RdBu_r',      # 빨강-흰-파랑 (역)
            'seismic',     # 파랑-흰-빨강 (강조)
            'bwr',         # 파랑-흰-빨강 (균형)
            'RdYlBu_r',    # 빨강-노랑-파랑
            'Spectral_r',  # 스펙트럼 (역)
            'turbo',       # 터보 (Google)
            'viridis',     # 비리디스 (보라-초록-노랑)
            'plasma',      # 플라즈마 (보라-노랑)
            'inferno',     # 인페르노 (검정-빨강-노랑)
        ])
        self.cmap_combo.setCurrentText('coolwarm')
        self.cmap_combo.currentTextChanged.connect(self._on_cmap_changed)
        self.cmap_combo.setToolTip("온도 색상표 선택")
        options_layout.addWidget(self.cmap_combo)
        
        options_layout.addSpacing(10)
        
        # 수직 과장
        options_layout.addWidget(QLabel("수직과장:"))
        self.z_scale_spin = QDoubleSpinBox()
        self.z_scale_spin.setRange(1.0, 15.0)
        self.z_scale_spin.setValue(3.0)
        self.z_scale_spin.setSingleStep(0.5)
        self.z_scale_spin.setSuffix("x")
        self.z_scale_spin.valueChanged.connect(self._on_z_scale_changed)
        options_layout.addWidget(self.z_scale_spin)
        
        # 시점
        options_layout.addWidget(QLabel("시점:"))
        self.view_combo = QComboBox()
        self.view_combo.addItems(self.VIEW_PRESETS.keys())
        self.view_combo.currentTextChanged.connect(self._on_view_changed)
        options_layout.addWidget(self.view_combo)
        
        options_layout.addSpacing(15)
        
        # 단면 선택
        self.btn_section = QPushButton("📐 단면 선택")
        self.btn_section.setCheckable(True)
        self.btn_section.setToolTip(
            "📐 단면 분석 사용법:\n"
            "1. 이 버튼을 클릭 (주황색 활성화)\n"
            "2. 3D 지형 위에서 시작점 클릭\n"
            "3. 끝점 클릭 → 자동으로 단면도 생성\n\n"
            "💡 지형 표면을 직접 클릭하세요!"
        )
        self.btn_section.clicked.connect(self._toggle_section_mode)
        self.btn_section.setStyleSheet("background-color: #FF9800; color: white; font-weight: bold;")
        options_layout.addWidget(self.btn_section)
        
        options_layout.addStretch()
        
        # 내보내기
        self.btn_image = QPushButton("📷")
        self.btn_image.setToolTip("이미지 저장")
        self.btn_image.clicked.connect(self._export_image)
        options_layout.addWidget(self.btn_image)
        
        self.btn_gif = QPushButton("🎬")
        self.btn_gif.setToolTip("GIF 저장")
        self.btn_gif.clicked.connect(self._export_gif)
        options_layout.addWidget(self.btn_gif)
        
        control_layout.addLayout(options_layout)
        
        main_layout.addLayout(control_layout)
    
    def set_data(self, dem: np.ndarray, geotransform: Tuple[float, ...],
                 results: List[Dict[str, np.ndarray]]):
        """데이터 설정."""
        self.dem = dem
        self.geotransform = geotransform
        self.results = results
        
        self.interpolator = FrameInterpolator(results, n_interp=self.interp_frames)
        self.n_frames = self.interpolator.n_total
        self.current_frame = 0
        
        rows, cols = dem.shape
        x_coords = geotransform[0] + np.arange(cols) * geotransform[1]
        y_coords = geotransform[3] + np.arange(rows) * geotransform[5]
        self.X, self.Y = np.meshgrid(x_coords, y_coords)
        
        # 입자 시스템
        self.particle_system = FluidParticleSystem(dem, geotransform, n_particles=2500)
        
        # 단면 분석기
        self.section_analyzer = CrossSectionAnalyzer(dem, geotransform, results)
        
        # 슬라이더
        self.time_slider.setMaximum(max(0, self.n_frames - 1))
        self.time_slider.setValue(0)
        
        # 초기 렌더링
        self._render_frame(0)
        self._update_time_label()
        self._on_view_changed(self.view_combo.currentText())
        
        # 입자 타이머
        if self.chk_particles.isChecked():
            self.particle_timer.start(35)  # ~28 FPS
        
        # 자동 재생
        QTimer.singleShot(1500, self._auto_play)
    
    def _auto_play(self):
        """자동 재생."""
        if self.n_frames > 1 and not self.is_playing:
            self._play()
    
    def _render_frame(self, frame_idx: int):
        """프레임 렌더링."""
        if self.dem is None or self.interpolator is None:
            return
        
        try:
            data = self.interpolator.get_frame(frame_idx)
            z_scale = self.z_scale_spin.value()
            
            # 기존 actor 제거
            for name in ['terrain', 'temp_surface', 'cold_volume', 'time_text', 'section_line']:
                try:
                    self.plotter.remove_actor(name)
                except:
                    pass
            
            # 지형
            if self.chk_terrain.isChecked():
                Z_terrain = self.dem * z_scale
                terrain_grid = pv.StructuredGrid(self.X, self.Y, Z_terrain)
                self.plotter.add_mesh(
                    terrain_grid, color='tan', opacity=0.25,
                    show_scalar_bar=False, name='terrain'
                )
            
            # 온도 (지표면)
            if self.chk_temp.isChecked():
                T_dev = data.get('T_deviation', np.zeros_like(self.dem))
                Z_temp = self.dem * z_scale + 0.3
                temp_grid = pv.StructuredGrid(self.X, self.Y, Z_temp)
                temp_grid['온도편차'] = T_dev.flatten(order='F')
                
                # 🆕 선택된 컬러맵 사용
                selected_cmap = self.cmap_combo.currentText() if hasattr(self, 'cmap_combo') else 'coolwarm'
                
                self.plotter.add_mesh(
                    temp_grid, scalars='온도편차', cmap=selected_cmap,
                    clim=[-8, 2], opacity=0.85, show_scalar_bar=True,
                    scalar_bar_args={
                        'title': '(K)', 'vertical': True,
                        'position_x': 0.02, 'position_y': 0.3,
                        'width': 0.05, 'height': 0.4,
                        'title_font_size': 12, 'label_font_size': 10,
                        'n_labels': 5, 'fmt': '%.1f'
                    },
                    name='temp_surface'
                )
            
            # 냉기층 볼륨
            if self.chk_volume.isChecked():
                H_eff = data.get('H_eff', data.get('H', np.zeros_like(self.dem)) * (5/12))
                Z_top = (self.dem + H_eff) * z_scale
                
                volume_grid = pv.StructuredGrid(self.X, self.Y, Z_top)
                volume_grid['냉기층'] = H_eff.flatten(order='F')
                
                self.plotter.add_mesh(
                    volume_grid, scalars='냉기층', cmap='Blues',
                    opacity=0.45, show_scalar_bar=True,
                    scalar_bar_args={
                        'title': '냉기층 [m]', 'vertical': True,
                        'position_x': 0.90, 'position_y': 0.3,
                        'width': 0.06, 'height': 0.35
                    },
                    name='cold_volume'
                )
            
            # 단면 라인
            if self.section_start and self.section_end:
                self._draw_section_line(z_scale)
            
            # 시간 텍스트
            time_sec = data.get('time', 0)
            h, m = int(time_sec // 3600), int((time_sec % 3600) // 60)
            self.plotter.add_text(
                f"시간: {h:02d}:{m:02d}",
                position='upper_left', font_size=11,
                color='black', name='time_text'
            )
            
            self.plotter.update()
            
            # 단면도 업데이트
            if self.section_start and self.section_end and HAS_MATPLOTLIB:
                self._update_section_plot(frame_idx)
            
        except Exception as e:
            logger.error(f"렌더링 실패: {e}")
    
    def _update_particles(self):
        """입자 업데이트.
        
        v3.15.2: 
        - 메쉬 재사용으로 점멸 감소
        - 줌 스케일에 따라 입자 크기/수 조절
        - 궤적 효과 (잔상) 추가
        """
        if not self.chk_particles.isChecked() or self.particle_system is None:
            return
        
        if self.dem is None or self.interpolator is None:
            return
        
        try:
            data = self.interpolator.get_frame(self.current_frame)
            u = data.get('u', np.zeros_like(self.dem))
            v = data.get('v', np.zeros_like(self.dem))
            z_scale = self.z_scale_spin.value()
            
            # ═══ 줌 스케일에 따른 입자 크기/수 조절 ═══
            zoom_factor = 1.0
            point_size = 4
            
            try:
                cam_pos = np.array(self.plotter.camera.position)
                cam_focal = np.array(self.plotter.camera.focal_point)
                cam_dist = np.linalg.norm(cam_pos - cam_focal)
                
                # 기본 거리 추정 (DEM 크기 기반)
                base_dist = max(self.dem.shape) * abs(self.geotransform[1]) * 1.5
                zoom_factor = base_dist / max(cam_dist, 100)
                
                # 입자 크기: 줌인하면 커짐 (3~12)
                point_size = int(np.clip(4 * zoom_factor, 3, 12))
                
                # 입자 수: 줌인하면 감소 (밀도 유지)
                self.particle_system.set_particle_count(zoom_factor)
            except:
                pass
            
            particles = self.particle_system.update(u, v, z_scale, dt=0.35)
            
            if particles is not None and particles.n_points > 0:
                # ★ 기존 메쉬가 있으면 points만 업데이트 (점멸 감소)
                if hasattr(self, '_particle_actor') and self._particle_actor is not None:
                    try:
                        # 기존 메쉬의 points 업데이트
                        old_mesh = self._particle_actor.GetMapper().GetInput()
                        if old_mesh is not None and old_mesh.GetNumberOfPoints() == particles.n_points:
                            # 점 수가 같으면 위치만 업데이트
                            for i in range(particles.n_points):
                                old_mesh.GetPoints().SetPoint(i, particles.points[i])
                            old_mesh.GetPoints().Modified()
                            self.plotter.update()
                            return
                    except:
                        pass
                
                # 메쉬 재생성이 필요한 경우
                try:
                    self.plotter.remove_actor('particles')
                    self.plotter.remove_actor('particle_trail')
                except:
                    pass
                
                # 🆕 궤적 (잔상) 렌더링
                if hasattr(self.particle_system, 'trail_history') and len(self.particle_system.trail_history) > 1:
                    try:
                        # 궤적 점 합치기
                        trail_points = []
                        
                        for i, hist in enumerate(self.particle_system.trail_history):
                            trail_points.append(hist)
                        
                        if trail_points:
                            all_trails = np.vstack(trail_points)
                            all_trails[:, 2] = all_trails[:, 2] * z_scale + 30  # 살짝 위에
                            
                            trail_cloud = pv.PolyData(all_trails)
                            
                            # 궤적은 작은 크기, 반투명
                            self.plotter.add_mesh(
                                trail_cloud,
                                color='lightblue',
                                point_size=max(2, point_size // 2),
                                render_points_as_spheres=True,
                                show_scalar_bar=False,
                                opacity=0.3,
                                name='particle_trail'
                            )
                    except Exception as e:
                        pass
                
                # 현재 입자 렌더링
                self._particle_actor = self.plotter.add_mesh(
                    particles,
                    color='white',
                    point_size=point_size,
                    render_points_as_spheres=True,
                    show_scalar_bar=False,
                    opacity=0.9,
                    name='particles'
                )
            
            self.plotter.update()
            
        except Exception as e:
            logger.warning(f"입자 업데이트 실패: {e}")
    
    def _draw_section_line(self, z_scale: float):
        """단면 라인 그리기."""
        x1, y1 = self.section_start
        x2, y2 = self.section_end
        
        xi1 = int(np.clip((x1 - self.geotransform[0]) / self.geotransform[1], 0, self.dem.shape[1] - 1))
        yi1 = int(np.clip((y1 - self.geotransform[3]) / self.geotransform[5], 0, self.dem.shape[0] - 1))
        xi2 = int(np.clip((x2 - self.geotransform[0]) / self.geotransform[1], 0, self.dem.shape[1] - 1))
        yi2 = int(np.clip((y2 - self.geotransform[3]) / self.geotransform[5], 0, self.dem.shape[0] - 1))
        
        z1 = self.dem[yi1, xi1] * z_scale + 30
        z2 = self.dem[yi2, xi2] * z_scale + 30
        
        line = pv.Line([x1, y1, z1], [x2, y2, z2])
        self.plotter.add_mesh(line, color='red', line_width=5, name='section_line')
    
    def _update_section_plot(self, frame_idx: int):
        """단면도 그래프 업데이트."""
        if not HAS_MATPLOTLIB or self.section_analyzer is None:
            return
        
        if not self.section_start or not self.section_end:
            return
        
        try:
            # 원본 프레임 인덱스 계산
            original_idx = min(frame_idx // (self.interp_frames + 1), len(self.results) - 1)
            
            section_data = self.section_analyzer.compute_section(
                self.section_start[0], self.section_start[1],
                self.section_end[0], self.section_end[1],
                original_idx
            )
            
            # 그래프 그리기
            self.section_fig.clf()
            ax = self.section_fig.add_subplot(111)
            
            dist = section_data['distance']
            terrain = section_data['terrain']
            cold_top = section_data['cold_air_top']
            
            # 지형 채우기
            ax.fill_between(dist, 0, terrain, color='burlywood', alpha=0.8, label='지형')
            
            # 냉기층 채우기
            ax.fill_between(dist, terrain, cold_top, color='lightblue', alpha=0.6, label='냉기층')
            
            # 라인
            ax.plot(dist, terrain, 'k-', linewidth=1.5)
            ax.plot(dist, cold_top, 'b-', linewidth=1.5)
            
            ax.set_xlabel('거리 [m]')
            ax.set_ylabel('고도 [m]')
            ax.set_title(f'수직 단면도 (시간: {original_idx * 10}분)', fontsize=10)
            ax.legend(loc='upper right', fontsize=8)
            ax.grid(True, alpha=0.3)
            
            # Y축 범위
            y_min = max(0, terrain.min() - 20)
            y_max = cold_top.max() + 30
            ax.set_ylim(y_min, y_max)
            
            self.section_fig.tight_layout()
            self.section_canvas.draw()
            
            self.section_status.setText(
                f"✅ 단면: ({self.section_start[0]:.0f},{self.section_start[1]:.0f}) → "
                f"({self.section_end[0]:.0f},{self.section_end[1]:.0f}), 거리: {dist[-1]:.0f}m"
            )
            self.section_status.setStyleSheet("color: #006600;")
            
        except Exception as e:
            logger.error(f"단면도 업데이트 실패: {e}")
    
    # ═══ 이벤트 핸들러 ═══
    
    def _on_surface_click(self, point):
        """표면 클릭 이벤트 (단면 선택용)."""
        if not self.section_mode:
            return  # 단면 선택 모드가 아니면 무시
        
        if point is None:
            return
        
        try:
            x, y, z = point
            
            if self.section_start is None:
                self.section_start = (x, y)
                self.btn_section.setText("📐 두 번째 점...")
                self.section_status.setText(f"시작점: ({x:.0f}, {y:.0f}) - 끝점을 클릭하세요")
                self.section_status.setStyleSheet("color: #0066aa;")
            else:
                self.section_end = (x, y)
                self.section_mode = False
                self.btn_section.setChecked(False)
                self.btn_section.setText("📐 단면 선택")
                
                # 시그널
                self.section_selected.emit(
                    self.section_start[0], self.section_start[1],
                    self.section_end[0], self.section_end[1]
                )
                
                # 렌더링 + 단면도
                self._render_frame(self.current_frame)
                
        except Exception as e:
            logger.warning(f"클릭 처리 오류: {e}")
    
    def _toggle_section_mode(self, checked):
        """단면 선택 모드."""
        self.section_mode = checked
        if checked:
            self.section_start = None
            self.section_end = None
            self.btn_section.setText("📐 첫 번째 점...")
            self.section_status.setText("3D 뷰어에서 시작점을 클릭하세요")
        else:
            self.btn_section.setText("📐 단면 선택")
    
    def _on_slider_changed(self, value):
        """슬라이더 변경."""
        self.current_frame = value
        self._render_frame(value)
        self._update_time_label()
        self.frame_changed.emit(value)
    
    def _update_time_label(self):
        """시간 레이블."""
        if not self.interpolator or not self.results:
            return
        
        data = self.interpolator.get_frame(self.current_frame)
        cur = data.get('time', 0)
        total = self.results[-1].get('time', len(self.results) * 600) if self.results else 0
        
        self.time_label.setText(
            f"{int(cur//3600):02d}:{int((cur%3600)//60):02d} / "
            f"{int(total//3600):02d}:{int((total%3600)//60):02d}"
        )
    
    def _toggle_play(self):
        if self.is_playing:
            self._pause()
        else:
            self._play()
    
    def _play(self):
        if self.n_frames <= 1:
            return
        self.is_playing = True
        self.btn_play.setText("⏸")
        self.btn_play.setChecked(True)
        self.play_timer.start(self.speed_spin.value())
    
    def _pause(self):
        self.is_playing = False
        self.btn_play.setText("▶ 재생")
        self.btn_play.setChecked(False)
        self.play_timer.stop()
    
    def _on_timer_tick(self):
        next_frame = (self.current_frame + 1) % self.n_frames
        self.time_slider.setValue(next_frame)
    
    def _on_display_changed(self):
        self._render_frame(self.current_frame)
    
    def _on_cmap_changed(self, cmap_name):
        """컬러맵 변경 시 다시 렌더링."""
        self._render_frame(self.current_frame)
    
    def _on_particles_changed(self):
        if self.chk_particles.isChecked():
            if not self.particle_timer.isActive():
                self.particle_timer.start(35)
        else:
            self.particle_timer.stop()
            try:
                self.plotter.remove_actor('particles')
            except:
                pass
            self.plotter.update()
    
    def _on_z_scale_changed(self, value):
        self.z_scale = value
        self._render_frame(self.current_frame)
    
    def _on_view_changed(self, name):
        if name in self.VIEW_PRESETS:
            preset = self.VIEW_PRESETS[name]
            try:
                self.plotter.camera_position = 'iso'
                self.plotter.camera.azimuth = preset['azimuth']
                self.plotter.camera.elevation = preset['elevation']
                self.plotter.reset_camera()
                self.plotter.update()
            except:
                pass
    
    def _export_image(self):
        path, _ = QFileDialog.getSaveFileName(self, "이미지 저장", "klam21_3d.png", "PNG (*.png)")
        if path:
            self.plotter.screenshot(path)
            QMessageBox.information(self, "저장", f"저장 완료: {path}")
    
    def _export_gif(self):
        """GIF 애니메이션 저장.
        
        v3.15.2: imageio 대신 Pillow 사용 (QGIS 기본 설치)
        """
        path, _ = QFileDialog.getSaveFileName(self, "GIF 저장", "klam21.gif", "GIF (*.gif)")
        if not path:
            return
        
        progress = QProgressDialog("GIF 생성 중...", "취소", 0, self.n_frames, self)
        progress.setWindowModality(Qt.WindowModal)
        
        try:
            import tempfile, os
            temp_dir = tempfile.mkdtemp()
            frames = []
            
            was_active = self.particle_timer.isActive()
            self.particle_timer.stop()
            
            for i in range(0, self.n_frames, 2):  # 매 2프레임
                if progress.wasCanceled():
                    break
                self._render_frame(i)
                self.plotter.update()
                frame_path = os.path.join(temp_dir, f"f_{i:04d}.png")
                self.plotter.screenshot(frame_path)
                frames.append(frame_path)
                progress.setValue(i)
            
            # ★ Pillow로 GIF 생성 (QGIS 기본 포함)
            try:
                from PIL import Image
                images = [Image.open(f) for f in frames]
                if images:
                    images[0].save(
                        path,
                        save_all=True,
                        append_images=images[1:],
                        duration=83,  # ~12 FPS
                        loop=0
                    )
                    QMessageBox.information(self, "저장", f"GIF 저장: {path}")
            except ImportError:
                # Pillow도 없으면 imageio 시도
                try:
                    import imageio
                    img_list = [imageio.imread(f) for f in frames]
                    imageio.mimsave(path, img_list, fps=12)
                    QMessageBox.information(self, "저장", f"GIF 저장: {path}")
                except ImportError:
                    QMessageBox.warning(self, "오류", 
                        "GIF 저장을 위해 Pillow 또는 imageio가 필요합니다.\n"
                        "QGIS Python 콘솔에서:\n"
                        "  pip install Pillow\n"
                        "또는\n"
                        "  pip install imageio")
            
            for f in frames:
                try:
                    os.remove(f)
                except:
                    pass
            
            if was_active and self.chk_particles.isChecked():
                self.particle_timer.start(35)
            
            self._render_frame(self.current_frame)
            
        except Exception as e:
            QMessageBox.critical(self, "오류", str(e))
        finally:
            progress.close()
    
    def get_section_coords(self):
        if self.section_start and self.section_end:
            return (*self.section_start, *self.section_end)
        return None
    
    def closeEvent(self, event):
        self.play_timer.stop()
        self.particle_timer.stop()
        try:
            self.plotter.close()
        except:
            pass
        super().closeEvent(event)


# ═══════════════════════════════════════════════════════════════════════════
# 팩토리 함수
# ═══════════════════════════════════════════════════════════════════════════

def create_integrated_3d_viewer():
    if not HAS_PYVISTA or not HAS_PYVISTAQT:
        return None
    return Integrated3DViewer()

def check_3d_viewer_available():
    return {
        'pyvista': HAS_PYVISTA,
        'pyvistaqt': HAS_PYVISTAQT,
        'matplotlib': HAS_MATPLOTLIB,
        'available': HAS_PYVISTA and HAS_PYVISTAQT,
    }
