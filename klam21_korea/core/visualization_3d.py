"""
visualization_3d.py - KLAM21-K 3D 시계열 시각화 모듈

냉기류 시뮬레이션 결과를 3차원으로 시각화:
  - 지형(DEM) 위에 냉기층 깊이 표현
  - 바람장 벡터 3D 화살표
  - 시간 슬라이더로 애니메이션
  - 마우스로 자유로운 시점 조절

Author: KLAM21-K Development Team
Version: 3.0.0
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging

logger = logging.getLogger(__name__)

# Matplotlib imports
try:
    import matplotlib
    matplotlib.use('Qt5Agg')
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
    from mpl_toolkits.mplot3d import Axes3D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.colors import Normalize, LightSource
    from matplotlib import cm
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# PyQt5 imports
try:
    from PyQt5.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
        QSlider, QLabel, QPushButton, QComboBox, QSpinBox,
        QCheckBox, QGroupBox, QSplitter, QFrame, QDoubleSpinBox,
        QSizePolicy, QToolButton, QButtonGroup, QRadioButton
    )
    from PyQt5.QtCore import Qt, QTimer, pyqtSignal
    from PyQt5.QtGui import QIcon
    HAS_PYQT = True
except ImportError:
    HAS_PYQT = False


class KLAM3DViewer(QWidget):
    """
    KLAM21-K 시뮬레이션 결과 3D 시각화 위젯.
    
    기능:
    - 지형 + 냉기층 깊이 3D 표면
    - 바람장 벡터 3D 화살표
    - 시간 슬라이더 애니메이션
    - 마우스 드래그로 자유 회전
    - 다양한 시점 프리셋
    - 단면도 (횡단면/종단면)
    """
    
    # 시점 변경 시그널
    viewChanged = pyqtSignal(float, float)  # (azimuth, elevation)
    timeChanged = pyqtSignal(int)  # time_step
    
    # 시점 프리셋
    VIEW_PRESETS = {
        '조감도 (북서)': (-45, 45),
        '조감도 (북동)': (45, 45),
        '조감도 (남서)': (-135, 45),
        '조감도 (남동)': (135, 45),
        '정면 (남→북)': (0, 15),
        '측면 (서→동)': (-90, 15),
        '측면 (동→서)': (90, 15),
        '상공 (직하)': (0, 90),
        '저각 (지표면)': (-45, 5),
    }
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        if not HAS_MATPLOTLIB or not HAS_PYQT:
            raise RuntimeError("Matplotlib 또는 PyQt5가 필요합니다.")
        
        # 데이터 저장
        self.dem = None
        self.x_coords = None
        self.y_coords = None
        self.time_series = []  # [{H_eff, u, v, time}, ...]
        self.current_step = 0
        
        # 시각화 설정
        self.show_terrain = True
        self.show_coldair = True
        self.show_vectors = True
        self.vector_scale = 1.0
        self.vector_density = 10  # 격자 간격
        self.coldair_alpha = 0.7
        self.terrain_alpha = 0.9
        self.vertical_exaggeration = 3.0
        
        # 컬러맵
        self.terrain_cmap = 'terrain'
        self.coldair_cmap = 'Blues'
        
        # 3D 객체 참조
        self._terrain_surf = None
        self._coldair_surf = None
        self._wind_quiver = None
        
        # 애니메이션 타이머
        self._animation_timer = QTimer()
        self._animation_timer.timeout.connect(self._animation_step)
        self._is_playing = False
        self._play_speed = 500  # ms per frame
        
        self._init_ui()
        
    def _init_ui(self):
        """UI 초기화."""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(5, 5, 5, 5)
        
        # ───────────────────────────────────────────
        # 상단: 3D 캔버스
        # ───────────────────────────────────────────
        self.figure = Figure(figsize=(10, 8), dpi=100)
        self.figure.patch.set_facecolor('#2b2b2b')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        # 3D 축 생성
        self.ax = self.figure.add_subplot(111, projection='3d')
        self.ax.set_facecolor('#1e1e1e')
        self._style_axes()
        
        # 네비게이션 툴바 (회전/확대 등)
        self.toolbar = NavigationToolbar(self.canvas, self)
        
        main_layout.addWidget(self.toolbar)
        main_layout.addWidget(self.canvas, stretch=1)
        
        # ───────────────────────────────────────────
        # 하단: 컨트롤 패널
        # ───────────────────────────────────────────
        control_frame = QFrame()
        control_frame.setFrameStyle(QFrame.StyledPanel)
        control_layout = QVBoxLayout(control_frame)
        
        # 행 1: 시간 컨트롤
        time_group = QGroupBox("시간 컨트롤")
        time_layout = QHBoxLayout(time_group)
        
        self.play_btn = QPushButton("▶ 재생")
        self.play_btn.setCheckable(True)
        self.play_btn.clicked.connect(self._toggle_play)
        time_layout.addWidget(self.play_btn)
        
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setMinimum(0)
        self.time_slider.setMaximum(0)
        self.time_slider.valueChanged.connect(self._on_time_changed)
        time_layout.addWidget(self.time_slider, stretch=1)
        
        self.time_label = QLabel("00:00")
        self.time_label.setMinimumWidth(80)
        time_layout.addWidget(self.time_label)
        
        time_layout.addWidget(QLabel("속도:"))
        self.speed_spin = QSpinBox()
        self.speed_spin.setRange(100, 2000)
        self.speed_spin.setValue(500)
        self.speed_spin.setSuffix(" ms")
        self.speed_spin.valueChanged.connect(self._on_speed_changed)
        time_layout.addWidget(self.speed_spin)
        
        control_layout.addWidget(time_group)
        
        # 행 2: 시점 컨트롤
        view_group = QGroupBox("시점 조절")
        view_layout = QHBoxLayout(view_group)
        
        view_layout.addWidget(QLabel("프리셋:"))
        self.view_preset_combo = QComboBox()
        self.view_preset_combo.addItems(self.VIEW_PRESETS.keys())
        self.view_preset_combo.currentTextChanged.connect(self._apply_view_preset)
        view_layout.addWidget(self.view_preset_combo)
        
        view_layout.addWidget(QLabel("방위각:"))
        self.azim_spin = QDoubleSpinBox()
        self.azim_spin.setRange(-180, 180)
        self.azim_spin.setValue(-45)
        self.azim_spin.valueChanged.connect(self._on_view_spin_changed)
        view_layout.addWidget(self.azim_spin)
        
        view_layout.addWidget(QLabel("고도각:"))
        self.elev_spin = QDoubleSpinBox()
        self.elev_spin.setRange(0, 90)
        self.elev_spin.setValue(45)
        self.elev_spin.valueChanged.connect(self._on_view_spin_changed)
        view_layout.addWidget(self.elev_spin)
        
        view_layout.addWidget(QLabel("수직과장:"))
        self.exag_spin = QDoubleSpinBox()
        self.exag_spin.setRange(1.0, 20.0)
        self.exag_spin.setValue(3.0)
        self.exag_spin.setSingleStep(0.5)
        self.exag_spin.valueChanged.connect(self._on_exaggeration_changed)
        view_layout.addWidget(self.exag_spin)
        
        control_layout.addWidget(view_group)
        
        # 행 3: 표시 옵션
        display_group = QGroupBox("표시 옵션")
        display_layout = QHBoxLayout(display_group)
        
        self.terrain_check = QCheckBox("지형")
        self.terrain_check.setChecked(True)
        self.terrain_check.stateChanged.connect(self._on_display_changed)
        display_layout.addWidget(self.terrain_check)
        
        self.coldair_check = QCheckBox("냉기층")
        self.coldair_check.setChecked(True)
        self.coldair_check.stateChanged.connect(self._on_display_changed)
        display_layout.addWidget(self.coldair_check)
        
        self.vector_check = QCheckBox("바람장")
        self.vector_check.setChecked(True)
        self.vector_check.stateChanged.connect(self._on_display_changed)
        display_layout.addWidget(self.vector_check)
        
        display_layout.addWidget(QLabel("벡터 밀도:"))
        self.density_spin = QSpinBox()
        self.density_spin.setRange(3, 30)
        self.density_spin.setValue(10)
        self.density_spin.valueChanged.connect(self._on_vector_density_changed)
        display_layout.addWidget(self.density_spin)
        
        display_layout.addWidget(QLabel("벡터 스케일:"))
        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(0.1, 10.0)
        self.scale_spin.setValue(1.0)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.valueChanged.connect(self._on_vector_scale_changed)
        display_layout.addWidget(self.scale_spin)
        
        display_layout.addStretch()
        
        # 단면도 버튼
        self.cross_section_btn = QPushButton("📊 단면도")
        self.cross_section_btn.clicked.connect(self._show_cross_section)
        display_layout.addWidget(self.cross_section_btn)
        
        # 내보내기 버튼
        self.export_btn = QPushButton("💾 이미지 저장")
        self.export_btn.clicked.connect(self._export_image)
        display_layout.addWidget(self.export_btn)
        
        control_layout.addWidget(display_group)
        
        main_layout.addWidget(control_frame)
        
        # 초기 뷰 설정
        self._apply_view_preset('조감도 (북서)')
        
    def _style_axes(self):
        """3D 축 스타일 설정."""
        self.ax.xaxis.pane.fill = False
        self.ax.yaxis.pane.fill = False
        self.ax.zaxis.pane.fill = False
        
        self.ax.xaxis.pane.set_edgecolor('gray')
        self.ax.yaxis.pane.set_edgecolor('gray')
        self.ax.zaxis.pane.set_edgecolor('gray')
        
        self.ax.tick_params(colors='white', labelsize=8)
        self.ax.xaxis.label.set_color('white')
        self.ax.yaxis.label.set_color('white')
        self.ax.zaxis.label.set_color('white')
        
    # ─────────────────────────────────────────────────
    # 데이터 설정
    # ─────────────────────────────────────────────────
    
    def set_terrain(self, dem: np.ndarray, 
                    x_coords: Optional[np.ndarray] = None,
                    y_coords: Optional[np.ndarray] = None):
        """
        지형 데이터 설정.
        
        Args:
            dem: 2D DEM 배열 (rows, cols)
            x_coords: X 좌표 배열 (cols,) - None이면 인덱스 사용
            y_coords: Y 좌표 배열 (rows,) - None이면 인덱스 사용
        """
        self.dem = dem.copy()
        
        if x_coords is None:
            self.x_coords = np.arange(dem.shape[1])
        else:
            self.x_coords = x_coords
            
        if y_coords is None:
            self.y_coords = np.arange(dem.shape[0])
        else:
            self.y_coords = y_coords
            
    def set_time_series(self, results: List[Dict[str, Any]]):
        """
        시계열 결과 설정.
        
        Args:
            results: [
                {
                    'H_eff': 2D array,  # 냉기층 유효깊이
                    'u': 2D array,      # 동서 풍속
                    'v': 2D array,      # 남북 풍속
                    'time': float,      # 시뮬레이션 시간 (초)
                    'time_str': str,    # 표시용 시간 문자열 (선택)
                },
                ...
            ]
        """
        self.time_series = results
        
        if results:
            self.time_slider.setMaximum(len(results) - 1)
            self.time_slider.setValue(0)
            self._update_time_label(0)
            self.update_plot()
        else:
            self.time_slider.setMaximum(0)
            
    def add_timestep(self, H_eff: np.ndarray, u: np.ndarray, v: np.ndarray,
                     time: float, time_str: Optional[str] = None):
        """
        시계열에 스텝 추가 (실시간 업데이트용).
        """
        step_data = {
            'H_eff': H_eff.copy(),
            'u': u.copy(),
            'v': v.copy(),
            'time': time,
            'time_str': time_str or f"{time/3600:.1f}h",
        }
        self.time_series.append(step_data)
        self.time_slider.setMaximum(len(self.time_series) - 1)
        
    def clear_data(self):
        """모든 데이터 초기화."""
        self.dem = None
        self.x_coords = None
        self.y_coords = None
        self.time_series = []
        self.current_step = 0
        self.time_slider.setMaximum(0)
        self.ax.clear()
        self._style_axes()
        self.canvas.draw()
        
    # ─────────────────────────────────────────────────
    # 3D 플롯 업데이트
    # ─────────────────────────────────────────────────
    
    def update_plot(self):
        """현재 타임스텝의 3D 플롯 업데이트."""
        if self.dem is None:
            return
            
        # 축 클리어
        self.ax.clear()
        self._style_axes()
        
        # 메쉬그리드 생성
        X, Y = np.meshgrid(self.x_coords, self.y_coords)
        Z_terrain = self.dem * self.vertical_exaggeration
        
        # 1. 지형 표면
        if self.show_terrain:
            self._plot_terrain(X, Y, Z_terrain)
            
        # 2. 냉기층 + 바람장
        if self.time_series and self.current_step < len(self.time_series):
            step_data = self.time_series[self.current_step]
            H_eff = step_data['H_eff']
            
            if self.show_coldair:
                Z_coldair = (self.dem + H_eff) * self.vertical_exaggeration
                self._plot_coldair(X, Y, Z_terrain, Z_coldair, H_eff)
                
            if self.show_vectors:
                u = step_data['u']
                v = step_data['v']
                self._plot_wind_vectors(X, Y, Z_terrain, H_eff, u, v)
                
        # 축 범위 및 라벨
        self._set_axes_limits(X, Y, Z_terrain)
        
        # 시점 적용
        self.ax.view_init(elev=self.elev_spin.value(), 
                         azim=self.azim_spin.value())
        
        # 다시 그리기
        self.figure.tight_layout()
        self.canvas.draw()
        
    def _plot_terrain(self, X, Y, Z):
        """지형 표면 플롯."""
        # LightSource로 음영 생성
        ls = LightSource(azdeg=315, altdeg=45)
        
        # 컬러맵 + 음영
        cmap = cm.get_cmap(self.terrain_cmap)
        norm = Normalize(vmin=Z.min(), vmax=Z.max())
        colors = cmap(norm(Z))
        illuminated = ls.shade_rgb(colors[:, :, :3], Z)
        
        # 표면 플롯
        self._terrain_surf = self.ax.plot_surface(
            X, Y, Z,
            facecolors=illuminated,
            alpha=self.terrain_alpha,
            linewidth=0,
            antialiased=True,
            shade=False
        )
        
    def _plot_coldair(self, X, Y, Z_base, Z_top, H_eff):
        """냉기층 표면 플롯."""
        # 냉기층 깊이를 컬러로
        cmap = cm.get_cmap(self.coldair_cmap)
        norm = Normalize(vmin=0, vmax=max(H_eff.max(), 1))
        colors = cmap(norm(H_eff))
        
        # 냉기층 상단 표면
        self._coldair_surf = self.ax.plot_surface(
            X, Y, Z_top,
            facecolors=colors,
            alpha=self.coldair_alpha,
            linewidth=0,
            antialiased=True,
            shade=True
        )
        
        # 컬러바
        if not hasattr(self, '_coldair_cbar') or self._coldair_cbar is None:
            mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
            mappable.set_array(H_eff)
            self._coldair_cbar = self.figure.colorbar(
                mappable, ax=self.ax, shrink=0.5, aspect=15,
                label='냉기층 깊이 (m)', pad=0.1
            )
            self._coldair_cbar.ax.yaxis.label.set_color('white')
            self._coldair_cbar.ax.tick_params(colors='white')
            
    def _plot_wind_vectors(self, X, Y, Z_base, H_eff, u, v):
        """바람장 3D 벡터 플롯."""
        # 다운샘플링
        step = self.vector_density
        rows, cols = X.shape
        
        # 격자점 추출
        xi = np.arange(0, cols, step)
        yi = np.arange(0, rows, step)
        
        Xv = X[::step, ::step]
        Yv = Y[::step, ::step]
        Zv = (Z_base[::step, ::step] + 
              H_eff[::step, ::step] * 0.5 * self.vertical_exaggeration)
        
        Uv = u[::step, ::step] * self.vector_scale
        Vv = v[::step, ::step] * self.vector_scale
        Wv = np.zeros_like(Uv)  # 수직 성분 (간단히 0)
        
        # 풍속 크기로 색상
        speed = np.sqrt(Uv**2 + Vv**2)
        
        # Quiver 플롯
        self._wind_quiver = self.ax.quiver(
            Xv, Yv, Zv, Uv, Vv, Wv,
            length=50 * self.vector_scale,
            normalize=True,
            color='yellow',
            alpha=0.8,
            arrow_length_ratio=0.3,
            linewidth=1.0
        )
        
    def _set_axes_limits(self, X, Y, Z):
        """축 범위 및 라벨 설정."""
        self.ax.set_xlim(X.min(), X.max())
        self.ax.set_ylim(Y.min(), Y.max())
        
        z_range = Z.max() - Z.min()
        self.ax.set_zlim(Z.min() - z_range * 0.1, 
                        Z.max() + z_range * 0.5)
        
        self.ax.set_xlabel('X (m)', fontsize=9, labelpad=10)
        self.ax.set_ylabel('Y (m)', fontsize=9, labelpad=10)
        self.ax.set_zlabel('고도 (m)', fontsize=9, labelpad=10)
        
        if self.time_series and self.current_step < len(self.time_series):
            time_str = self.time_series[self.current_step].get(
                'time_str', f"Step {self.current_step}"
            )
            self.ax.set_title(f'KLAM21-K 냉기류 시뮬레이션 - {time_str}',
                             fontsize=11, color='white', pad=20)
                             
    # ─────────────────────────────────────────────────
    # 이벤트 핸들러
    # ─────────────────────────────────────────────────
    
    def _on_time_changed(self, value):
        """시간 슬라이더 변경."""
        self.current_step = value
        self._update_time_label(value)
        self.update_plot()
        self.timeChanged.emit(value)
        
    def _update_time_label(self, step):
        """시간 레이블 업데이트."""
        if self.time_series and step < len(self.time_series):
            time_str = self.time_series[step].get('time_str', '')
            if time_str:
                self.time_label.setText(time_str)
            else:
                t = self.time_series[step].get('time', 0)
                h = int(t // 3600)
                m = int((t % 3600) // 60)
                self.time_label.setText(f"{h:02d}:{m:02d}")
        else:
            self.time_label.setText("--:--")
            
    def _toggle_play(self):
        """애니메이션 재생/정지 토글."""
        if self._is_playing:
            self._animation_timer.stop()
            self._is_playing = False
            self.play_btn.setText("▶ 재생")
        else:
            self._animation_timer.start(self._play_speed)
            self._is_playing = True
            self.play_btn.setText("⏸ 정지")
            
    def _animation_step(self):
        """애니메이션 한 프레임."""
        next_step = (self.current_step + 1) % max(len(self.time_series), 1)
        self.time_slider.setValue(next_step)
        
    def _on_speed_changed(self, value):
        """재생 속도 변경."""
        self._play_speed = value
        if self._is_playing:
            self._animation_timer.setInterval(value)
            
    def _apply_view_preset(self, preset_name):
        """시점 프리셋 적용."""
        if preset_name in self.VIEW_PRESETS:
            azim, elev = self.VIEW_PRESETS[preset_name]
            self.azim_spin.blockSignals(True)
            self.elev_spin.blockSignals(True)
            self.azim_spin.setValue(azim)
            self.elev_spin.setValue(elev)
            self.azim_spin.blockSignals(False)
            self.elev_spin.blockSignals(False)
            
            self.ax.view_init(elev=elev, azim=azim)
            self.canvas.draw()
            self.viewChanged.emit(azim, elev)
            
    def _on_view_spin_changed(self):
        """시점 스핀박스 변경."""
        self.ax.view_init(elev=self.elev_spin.value(),
                         azim=self.azim_spin.value())
        self.canvas.draw()
        
    def _on_exaggeration_changed(self, value):
        """수직 과장 비율 변경."""
        self.vertical_exaggeration = value
        self.update_plot()
        
    def _on_display_changed(self, state):
        """표시 옵션 변경."""
        self.show_terrain = self.terrain_check.isChecked()
        self.show_coldair = self.coldair_check.isChecked()
        self.show_vectors = self.vector_check.isChecked()
        self.update_plot()
        
    def _on_vector_density_changed(self, value):
        """벡터 밀도 변경."""
        self.vector_density = value
        self.update_plot()
        
    def _on_vector_scale_changed(self, value):
        """벡터 스케일 변경."""
        self.vector_scale = value
        self.update_plot()
        
    def _show_cross_section(self):
        """단면도 다이얼로그 표시."""
        if self.dem is None:
            return
            
        dialog = CrossSectionDialog(
            self.dem, self.x_coords, self.y_coords,
            self.time_series, self.current_step,
            parent=self
        )
        dialog.exec_()
        
    def _export_image(self):
        """현재 뷰 이미지로 저장."""
        from PyQt5.QtWidgets import QFileDialog
        
        path, _ = QFileDialog.getSaveFileName(
            self, "3D 이미지 저장", "",
            "PNG (*.png);;JPEG (*.jpg);;PDF (*.pdf);;SVG (*.svg)"
        )
        if path:
            self.figure.savefig(path, dpi=150, facecolor=self.figure.get_facecolor(),
                               edgecolor='none', bbox_inches='tight')
            logger.info(f"3D 이미지 저장: {path}")


class CrossSectionDialog(QWidget):
    """
    단면도 다이얼로그 - 횡단면/종단면 2D 표시.
    """
    
    def __init__(self, dem, x_coords, y_coords, time_series, current_step, parent=None):
        super().__init__(parent)
        self.setWindowTitle("KLAM21-K 단면도")
        self.setMinimumSize(800, 500)
        
        self.dem = dem
        self.x_coords = x_coords
        self.y_coords = y_coords
        self.time_series = time_series
        self.current_step = current_step
        
        self._init_ui()
        self._update_plot()
        
    def _init_ui(self):
        layout = QVBoxLayout(self)
        
        # 컨트롤
        ctrl_layout = QHBoxLayout()
        
        ctrl_layout.addWidget(QLabel("단면 방향:"))
        self.direction_combo = QComboBox()
        self.direction_combo.addItems(["동서 (X방향)", "남북 (Y방향)"])
        self.direction_combo.currentIndexChanged.connect(self._update_plot)
        ctrl_layout.addWidget(self.direction_combo)
        
        ctrl_layout.addWidget(QLabel("위치:"))
        self.position_slider = QSlider(Qt.Horizontal)
        self.position_slider.setMinimum(0)
        self.position_slider.setMaximum(100)
        self.position_slider.setValue(50)
        self.position_slider.valueChanged.connect(self._update_plot)
        ctrl_layout.addWidget(self.position_slider, stretch=1)
        
        self.pos_label = QLabel("50%")
        ctrl_layout.addWidget(self.pos_label)
        
        layout.addLayout(ctrl_layout)
        
        # 플롯
        self.figure = Figure(figsize=(10, 5))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)
        
    def _update_plot(self):
        """단면도 업데이트."""
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        
        direction = self.direction_combo.currentIndex()  # 0: X, 1: Y
        pos_pct = self.position_slider.value() / 100.0
        self.pos_label.setText(f"{int(pos_pct*100)}%")
        
        rows, cols = self.dem.shape
        
        if direction == 0:  # X방향 (동서)
            row_idx = int(pos_pct * (rows - 1))
            x_line = self.x_coords
            terrain_line = self.dem[row_idx, :]
            xlabel = 'X (m)'
            title_dir = f'Y = {self.y_coords[row_idx]:.0f} m'
        else:  # Y방향 (남북)
            col_idx = int(pos_pct * (cols - 1))
            x_line = self.y_coords
            terrain_line = self.dem[:, col_idx]
            xlabel = 'Y (m)'
            title_dir = f'X = {self.x_coords[col_idx]:.0f} m'
            
        # 지형 플롯
        ax.fill_between(x_line, 0, terrain_line, 
                       color='saddlebrown', alpha=0.7, label='지형')
        ax.plot(x_line, terrain_line, 'k-', linewidth=1)
        
        # 냉기층
        if self.time_series and self.current_step < len(self.time_series):
            H_eff = self.time_series[self.current_step]['H_eff']
            
            if direction == 0:
                h_line = H_eff[row_idx, :]
            else:
                h_line = H_eff[:, col_idx]
                
            coldair_top = terrain_line + h_line
            
            ax.fill_between(x_line, terrain_line, coldair_top,
                           color='royalblue', alpha=0.5, label='냉기층')
            ax.plot(x_line, coldair_top, 'b-', linewidth=1.5)
            
        ax.set_xlabel(xlabel)
        ax.set_ylabel('고도 (m)')
        ax.set_title(f'단면도 - {title_dir}')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        self.figure.tight_layout()
        self.canvas.draw()
        
    def exec_(self):
        """모달 다이얼로그로 표시."""
        from PyQt5.QtWidgets import QDialog
        
        dialog = QDialog(self.parent())
        dialog.setWindowTitle(self.windowTitle())
        dialog.setMinimumSize(self.minimumSize())
        
        layout = QVBoxLayout(dialog)
        layout.addWidget(self)
        
        dialog.exec_()


# ═══════════════════════════════════════════════════════════════════════
# 단독 테스트용 데모
# ═══════════════════════════════════════════════════════════════════════

def create_demo_data():
    """테스트용 데모 데이터 생성."""
    # 100x100 합성 지형
    x = np.linspace(0, 5000, 100)
    y = np.linspace(0, 5000, 100)
    X, Y = np.meshgrid(x, y)
    
    # 골짜기 지형
    dem = (
        200 +  # 기본 고도
        100 * np.sin(X / 1500) * np.cos(Y / 1500) +  # 언덕
        50 * np.exp(-((X - 2500)**2 + (Y - 2500)**2) / 2e6)  # 중앙 봉우리
    )
    
    # 시계열 (10 스텝)
    time_series = []
    for i in range(10):
        t = i * 3600  # 1시간 간격
        
        # 냉기층 깊이 (밤이 깊어질수록 증가)
        H_base = 10 + i * 5
        H_eff = H_base * (1 + 0.3 * np.sin(X / 1000) * np.cos(Y / 1200))
        H_eff = np.maximum(H_eff, 0)
        
        # 바람 (지형 경사 방향)
        dz_dx = np.gradient(dem, x, axis=1)
        dz_dy = np.gradient(dem, y, axis=0)
        speed_factor = 0.3 * (1 + i * 0.1)
        u = -dz_dx * speed_factor
        v = -dz_dy * speed_factor
        
        time_series.append({
            'H_eff': H_eff,
            'u': u,
            'v': v,
            'time': t,
            'time_str': f"{18 + i}:00",
        })
        
    return dem, x, y, time_series


if __name__ == '__main__':
    import sys
    from PyQt5.QtWidgets import QApplication
    
    app = QApplication(sys.argv)
    
    # 뷰어 생성
    viewer = KLAM3DViewer()
    viewer.setWindowTitle("KLAM21-K 3D 뷰어 테스트")
    viewer.resize(1200, 800)
    
    # 데모 데이터 로드
    dem, x, y, time_series = create_demo_data()
    viewer.set_terrain(dem, x, y)
    viewer.set_time_series(time_series)
    
    viewer.show()
    sys.exit(app.exec_())
