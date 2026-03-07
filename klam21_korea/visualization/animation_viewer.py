"""
KLAM21-K 애니메이션 뷰어
별도 창에서 애니메이션을 확대해서 보고 세부 설정을 조정하는 뷰어.

Author: Yongseok Kwon
"""

import numpy as np
from typing import Dict, List, Optional, Any

from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QLabel, QPushButton, QSlider, QSpinBox,
    QDoubleSpinBox, QComboBox, QCheckBox, QColorDialog,
    QTabWidget, QWidget, QFileDialog, QProgressDialog,
    QSplitter, QFrame
)
from qgis.PyQt.QtCore import Qt, QTimer
from qgis.PyQt.QtGui import QColor

try:
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
    from matplotlib.figure import Figure
    from matplotlib.colors import BoundaryNorm, ListedColormap, LinearSegmentedColormap
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    
    # ★ Windows 한글 폰트 설정
    font_candidates = ['Malgun Gothic', 'NanumGothic', 'NanumBarunGothic', 
                       'Gulim', 'Batang', 'AppleGothic', 'DejaVu Sans']
    
    for font_name in font_candidates:
        try:
            fonts = [f.name for f in fm.fontManager.ttflist]
            if font_name in fonts:
                plt.rcParams['font.family'] = font_name
                break
        except:
            continue
    
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 10
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


class AnimationViewerDialog(QDialog):
    """확대 애니메이션 뷰어 with detailed settings."""
    
    def __init__(self, parent=None, results=None, dem_data=None, geotransform=None):
        super().__init__(parent)
        self.results = results or []
        self.dem_data = dem_data
        self.geotransform = geotransform
        self.current_frame = 0
        self.animation_timer = None
        self.colorbar = None  # colorbar reference
        
        # Default settings
        self.settings = {
            'arrow_density': 20,
            'arrow_scale': 120,
            'arrow_width': 0.003,
            'arrow_color': '#000000',
            'arrow_alpha': 0.7,
            'show_arrows': True,
            'show_terrain': True,
            'colormap_alpha': 0.7,
            'min_wind_speed': 0.05,
            'colorbar_shrink': 0.8,
        }
        
        self.setWindowTitle("KLAM21-K 애니메이션 뷰어")
        
        # ★ Adjust window size based on data aspect ratio
        self._adjust_window_size()
        
        self._setup_ui()
        
        if self.results:
            self._update_display()
    
    def _adjust_window_size(self):
        """Adjust window size based on data aspect ratio."""
        base_width = 1200
        base_height = 800
        
        if self.dem_data is not None:
            data_height, data_width = self.dem_data.shape
            aspect_ratio = data_width / data_height
            
            # Calculate window size maintaining aspect ratio
            # Add 350 for control panel on the right
            panel_width = 350
            
            if aspect_ratio > 1.5:  # Wide terrain
                canvas_width = base_width - panel_width
                canvas_height = int(canvas_width / aspect_ratio)
                final_height = max(600, canvas_height + 150)  # Add space for controls
                self.resize(base_width, final_height)
            elif aspect_ratio < 0.7:  # Tall terrain
                canvas_height = base_height - 150
                canvas_width = int(canvas_height * aspect_ratio)
                final_width = canvas_width + panel_width
                self.resize(final_width, base_height)
            else:  # Square-ish terrain
                self.resize(base_width, base_height)
        else:
            self.resize(base_width, base_height)
        
        self.setMinimumSize(900, 600)
    
    def _setup_ui(self):
        """UI 구성."""
        layout = QHBoxLayout(self)
        
        # ═══ 왼쪽: Preview 영역 ═══
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        if HAS_MATPLOTLIB:
            # Matplotlib 캔버스
            self.figure = Figure(figsize=(10, 8), dpi=100)
            self.canvas = FigureCanvasQTAgg(self.figure)
            self.ax = self.figure.add_subplot(111)
            
            # 툴바
            self.toolbar = NavigationToolbar2QT(self.canvas, self)
            left_layout.addWidget(self.toolbar)
            left_layout.addWidget(self.canvas, 1)
        else:
            label = QLabel("Matplotlib이 필요합니다.")
            label.setAlignment(Qt.AlignCenter)
            left_layout.addWidget(label)
        
        # 재생 컨트롤
        ctrl_frame = QFrame()
        ctrl_layout = QHBoxLayout(ctrl_frame)
        ctrl_layout.setContentsMargins(0, 5, 0, 5)
        
        self.btn_prev = QPushButton("◀◀")
        self.btn_prev.clicked.connect(self._prev_frame)
        ctrl_layout.addWidget(self.btn_prev)
        
        self.btn_play = QPushButton("▶️ 재생")
        self.btn_play.clicked.connect(self._toggle_play)
        ctrl_layout.addWidget(self.btn_play)
        
        self.btn_next = QPushButton("▶▶")
        self.btn_next.clicked.connect(self._next_frame)
        ctrl_layout.addWidget(self.btn_next)
        
        ctrl_layout.addWidget(QLabel("  시간:"))
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setMinimum(0)
        self.time_slider.setMaximum(max(0, len(self.results) - 1))
        self.time_slider.valueChanged.connect(self._on_slider_changed)
        ctrl_layout.addWidget(self.time_slider, 1)
        
        self.time_label = QLabel("0.0 시간")
        self.time_label.setMinimumWidth(80)
        ctrl_layout.addWidget(self.time_label)
        
        ctrl_layout.addWidget(QLabel("  속도:"))
        self.speed_combo = QComboBox()
        self.speed_combo.addItems(["0.5x", "1x", "2x", "4x"])
        self.speed_combo.setCurrentIndex(1)
        ctrl_layout.addWidget(self.speed_combo)
        
        left_layout.addWidget(ctrl_frame)
        
        # ═══ 오른쪽: 설정 패널 ═══
        right_panel = QWidget()
        right_panel.setMaximumWidth(320)
        right_panel.setMinimumWidth(280)
        right_layout = QVBoxLayout(right_panel)
        
        # 변수 선택
        var_group = QGroupBox("📊 표시 변수")
        var_layout = QVBoxLayout(var_group)
        
        self.var_combo = QComboBox()
        self.var_combo.addItems([
            "유효 냉기층 깊이 (H_eff)",
            "Wind Speed (wind_speed)",
            "Wind Dir (wind_direction)",
            "Temp 편차 (T_deviation)"
        ])
        self.var_combo.currentIndexChanged.connect(self._update_display)
        var_layout.addWidget(self.var_combo)
        
        right_layout.addWidget(var_group)
        
        # 설정 탭
        settings_tabs = QTabWidget()
        
        # ─── 화살표 설정 탭 ───
        arrow_tab = QWidget()
        arrow_layout = QVBoxLayout(arrow_tab)
        
        self.show_arrows_check = QCheckBox("바람 화살표 표시")
        self.show_arrows_check.setChecked(True)
        self.show_arrows_check.stateChanged.connect(self._on_settings_changed)
        arrow_layout.addWidget(self.show_arrows_check)
        
        grid = QGridLayout()
        
        grid.addWidget(QLabel("밀도:"), 0, 0)
        self.arrow_density_spin = QSpinBox()
        self.arrow_density_spin.setRange(5, 50)
        self.arrow_density_spin.setValue(20)
        self.arrow_density_spin.setToolTip("값이 클수록 화살표가 촘촘함")
        self.arrow_density_spin.valueChanged.connect(self._on_settings_changed)
        grid.addWidget(self.arrow_density_spin, 0, 1)
        
        grid.addWidget(QLabel("크기:"), 1, 0)
        self.arrow_scale_spin = QSpinBox()
        self.arrow_scale_spin.setRange(50, 300)
        self.arrow_scale_spin.setValue(120)
        self.arrow_scale_spin.setToolTip("값이 클수록 화살표가 작아짐")
        self.arrow_scale_spin.valueChanged.connect(self._on_settings_changed)
        grid.addWidget(self.arrow_scale_spin, 1, 1)
        
        grid.addWidget(QLabel("두께:"), 2, 0)
        self.arrow_width_spin = QDoubleSpinBox()
        self.arrow_width_spin.setRange(0.001, 0.02)
        self.arrow_width_spin.setSingleStep(0.001)
        self.arrow_width_spin.setDecimals(3)
        self.arrow_width_spin.setValue(0.003)
        self.arrow_width_spin.valueChanged.connect(self._on_settings_changed)
        grid.addWidget(self.arrow_width_spin, 2, 1)
        
        grid.addWidget(QLabel("투명도:"), 3, 0)
        self.arrow_alpha_spin = QDoubleSpinBox()
        self.arrow_alpha_spin.setRange(0.1, 1.0)
        self.arrow_alpha_spin.setSingleStep(0.1)
        self.arrow_alpha_spin.setDecimals(1)
        self.arrow_alpha_spin.setValue(0.7)
        self.arrow_alpha_spin.valueChanged.connect(self._on_settings_changed)
        grid.addWidget(self.arrow_alpha_spin, 3, 1)
        
        grid.addWidget(QLabel("색상:"), 4, 0)
        self.arrow_color_btn = QPushButton("■ 검정")
        self.arrow_color_btn.setStyleSheet("background-color: #000000; color: white;")
        self.arrow_color_btn.clicked.connect(self._choose_arrow_color)
        grid.addWidget(self.arrow_color_btn, 4, 1)
        
        grid.addWidget(QLabel("최소 Wind Speed:"), 5, 0)
        self.min_wind_spin = QDoubleSpinBox()
        self.min_wind_spin.setRange(0.0, 1.0)
        self.min_wind_spin.setSingleStep(0.05)
        self.min_wind_spin.setDecimals(2)
        self.min_wind_spin.setValue(0.05)
        self.min_wind_spin.setSuffix(" m/s")
        self.min_wind_spin.setToolTip("이 Wind Speed 이하는 화살표 표시 안 함")
        self.min_wind_spin.valueChanged.connect(self._on_settings_changed)
        grid.addWidget(self.min_wind_spin, 5, 1)
        
        arrow_layout.addLayout(grid)
        arrow_layout.addStretch()
        settings_tabs.addTab(arrow_tab, "🏹 화살표")
        
        # ─── 색상 설정 탭 ───
        color_tab = QWidget()
        color_layout = QVBoxLayout(color_tab)
        
        self.show_terrain_check = QCheckBox("지형 배경 표시")
        self.show_terrain_check.setChecked(True)
        self.show_terrain_check.stateChanged.connect(self._on_settings_changed)
        color_layout.addWidget(self.show_terrain_check)
        
        grid2 = QGridLayout()
        
        # 🆕 컬러맵 선택
        grid2.addWidget(QLabel("컬러맵:"), 0, 0)
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems([
            "기본 (분류형)",
            "coolwarm",
            "RdBu_r",
            "seismic",
            "Spectral_r",
            "turbo",
            "viridis",
            "plasma",
            "inferno",
            "YlGnBu",
            "RdYlGn_r"
        ])
        self.cmap_combo.currentIndexChanged.connect(self._on_settings_changed)
        grid2.addWidget(self.cmap_combo, 0, 1)
        
        grid2.addWidget(QLabel("데이터 투명도:"), 1, 0)
        self.data_alpha_spin = QDoubleSpinBox()
        self.data_alpha_spin.setRange(0.1, 1.0)
        self.data_alpha_spin.setSingleStep(0.1)
        self.data_alpha_spin.setDecimals(1)
        self.data_alpha_spin.setValue(0.7)
        self.data_alpha_spin.valueChanged.connect(self._on_settings_changed)
        grid2.addWidget(self.data_alpha_spin, 1, 1)
        
        grid2.addWidget(QLabel("컬러바 크기:"), 2, 0)
        self.colorbar_spin = QDoubleSpinBox()
        self.colorbar_spin.setRange(0.3, 1.0)
        self.colorbar_spin.setSingleStep(0.1)
        self.colorbar_spin.setDecimals(1)
        self.colorbar_spin.setValue(0.8)
        self.colorbar_spin.valueChanged.connect(self._on_settings_changed)
        grid2.addWidget(self.colorbar_spin, 2, 1)
        
        color_layout.addLayout(grid2)
        color_layout.addStretch()
        settings_tabs.addTab(color_tab, "🎨 색상")
        
        right_layout.addWidget(settings_tabs)
        
        # ─── 저장 버튼 ───
        save_group = QGroupBox("💾 저장")
        save_layout = QVBoxLayout(save_group)
        
        self.btn_save_png = QPushButton("🖼️ 현재 프레임 PNG 저장")
        self.btn_save_png.clicked.connect(self._save_png)
        save_layout.addWidget(self.btn_save_png)
        
        self.btn_save_gif = QPushButton("📷 GIF Animation 저장")
        self.btn_save_gif.clicked.connect(self._save_gif)
        save_layout.addWidget(self.btn_save_gif)
        
        right_layout.addWidget(save_group)
        
        # 프레임 정보
        info_group = QGroupBox("📊 현재 프레임 정보")
        info_layout = QVBoxLayout(info_group)
        self.info_label = QLabel("데이터 로드 대기 중...")
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet("font-size: 10pt;")
        info_layout.addWidget(self.info_label)
        right_layout.addWidget(info_group)
        
        right_layout.addStretch()
        
        # 닫기 버튼
        self.btn_close = QPushButton("닫기")
        self.btn_close.clicked.connect(self.close)
        right_layout.addWidget(self.btn_close)
        
        # 스플리터로 배치
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        
        layout.addWidget(splitter)
    
    def _on_settings_changed(self):
        """설정 변경 시 업데이트."""
        self.settings['show_arrows'] = self.show_arrows_check.isChecked()
        self.settings['arrow_density'] = self.arrow_density_spin.value()
        self.settings['arrow_scale'] = self.arrow_scale_spin.value()
        self.settings['arrow_width'] = self.arrow_width_spin.value()
        self.settings['arrow_alpha'] = self.arrow_alpha_spin.value()
        self.settings['min_wind_speed'] = self.min_wind_spin.value()
        self.settings['show_terrain'] = self.show_terrain_check.isChecked()
        self.settings['colormap_alpha'] = self.data_alpha_spin.value()
        self.settings['colorbar_shrink'] = self.colorbar_spin.value()
        
        self._update_display()
    
    def _choose_arrow_color(self):
        """화살표 색상 선택."""
        color = QColorDialog.getColor(QColor(self.settings['arrow_color']), self)
        if color.isValid():
            self.settings['arrow_color'] = color.name()
            self.arrow_color_btn.setStyleSheet(
                f"background-color: {color.name()}; "
                f"color: {'white' if color.lightness() < 128 else 'black'};"
            )
            self.arrow_color_btn.setText(f"■ {color.name()}")
            self._update_display()
    
    def _on_slider_changed(self, value):
        """슬라이더 변경."""
        self.current_frame = value
        if self.results and value < len(self.results):
            hours = self.results[value]['time'] / 3600
            self.time_label.setText(f"{hours:.1f} 시간")
        self._update_display()
    
    def _prev_frame(self):
        """이전 프레임."""
        if self.current_frame > 0:
            self.time_slider.setValue(self.current_frame - 1)
    
    def _next_frame(self):
        """다음 프레임."""
        if self.current_frame < len(self.results) - 1:
            self.time_slider.setValue(self.current_frame + 1)
    
    def _toggle_play(self):
        """재생/정지."""
        if self.animation_timer is None:
            speed_map = {0: 2000, 1: 1000, 2: 500, 3: 250}
            interval = speed_map[self.speed_combo.currentIndex()]
            
            self.animation_timer = QTimer()
            self.animation_timer.timeout.connect(self._anim_tick)
            self.animation_timer.start(interval)
            self.btn_play.setText("⏸️ 정지")
        else:
            self.animation_timer.stop()
            self.animation_timer = None
            self.btn_play.setText("▶️ 재생")
    
    def _anim_tick(self):
        """Animation 틱."""
        if self.current_frame < len(self.results) - 1:
            self.time_slider.setValue(self.current_frame + 1)
        else:
            self.time_slider.setValue(0)
    
    def _update_display(self):
        """화면 업데이트."""
        if not HAS_MATPLOTLIB or not self.results:
            return
        
        if self.current_frame >= len(self.results):
            return
        
        result = self.results[self.current_frame]
        var_idx = self.var_combo.currentIndex()
        
        # 변수 선택
        var_map = {
            0: ('H_eff', 'm', '유효 냉기층 깊이'),
            1: ('wind_speed', 'm/s', 'Cold Air Wind Speed'),
            2: ('wind_direction', '°', 'Cold Air Wind Dir'),
            3: ('T_deviation', 'K', 'Temp 편차')
        }
        
        var_name, unit, title = var_map[var_idx]
        
        # 데이터 존재 확인
        if var_name not in result:
            self.info_label.setText(f"❌ {var_name} 데이터 없음")
            return
        
        data = result[var_name]
        hours = result['time'] / 3600
        
        # ★ Figure 전체 초기화 (colorbar 누적 완전 방지)
        self.figure.clf()
        self.ax = self.figure.add_subplot(111)
        self.colorbar = None
        
        # 지형 배경
        if self.settings['show_terrain'] and self.dem_data is not None:
            terrain_img = self._create_terrain_image(self.dem_data)
            self.ax.imshow(terrain_img, origin='upper', aspect='equal')
        
        # 데이터 시각화
        if var_idx == 0:  # H_eff
            im = self._plot_cold_air_depth(data)
        elif var_idx == 1:  # wind_speed
            im = self._plot_wind_speed(data)
        elif var_idx == 2:  # wind_direction
            speed = result.get('wind_speed', None)
            im = self._plot_wind_direction(data, speed)
        else:  # T_deviation
            im = self._plot_temperature_deviation(data)
        
        # 바람 벡터
        if self.settings['show_arrows'] and 'u' in result and 'v' in result:
            self._add_wind_vectors(result)
        
        # 컬러바 추가 (단 1개만)
        if im is not None:
            self.colorbar = self.figure.colorbar(im, ax=self.ax, 
                                         shrink=self.settings['colorbar_shrink'],
                                         extend='max')
            self.colorbar.set_label(f'{title} [{unit}]', fontsize=9)
        
        self.ax.set_title(f'{title}\nSimulation {hours:.1f}시간 후', fontsize=11)
        self.ax.axis('off')
        
        self.figure.tight_layout()
        self.canvas.draw()
        
        # 정보 업데이트
        info = (
            f"시간: {hours:.1f} 시간\n"
            f"변수: {var_name}\n"
            f"최소값: {data.min():.2f} {unit}\n"
            f"최대값: {data.max():.2f} {unit}\n"
            f"평균값: {data.mean():.2f} {unit}"
        )
        self.info_label.setText(info)
    
    def _create_terrain_image(self, dem):
        """지형 배경 이미지 생성."""
        from scipy import ndimage
        
        # 정규화
        dem_min, dem_max = dem.min(), dem.max()
        if dem_max - dem_min > 0:
            dem_norm = (dem - dem_min) / (dem_max - dem_min)
        else:
            dem_norm = np.zeros_like(dem)
        
        # Hillshade
        dx = ndimage.sobel(dem, axis=1)
        dy = ndimage.sobel(dem, axis=0)
        
        azimuth = np.radians(315)
        altitude = np.radians(45)
        
        slope = np.arctan(np.sqrt(dx**2 + dy**2))
        aspect = np.arctan2(-dy, dx)
        
        hillshade = (np.cos(altitude) * np.cos(slope) + 
                    np.sin(altitude) * np.sin(slope) * np.cos(azimuth - aspect))
        hillshade = np.clip(hillshade, 0, 1)
        
        # 색상
        terrain_colors = [
            (0.0, '#228B22'), (0.2, '#90EE90'), (0.4, '#FFFF99'),
            (0.6, '#DEB887'), (0.8, '#CD853F'), (1.0, '#8B4513'),
        ]
        
        colors = [c[1] for c in terrain_colors]
        positions = [c[0] for c in terrain_colors]
        cmap = LinearSegmentedColormap.from_list('terrain_kr', list(zip(positions, colors)))
        
        terrain_rgb = cmap(dem_norm)[:, :, :3]
        
        for i in range(3):
            terrain_rgb[:, :, i] = terrain_rgb[:, :, i] * (0.5 + 0.5 * hillshade)
        
        return terrain_rgb
    
    def _plot_cold_air_depth(self, H_eff):
        """냉기층 깊이 표시."""
        # 🆕 컬러맵 선택 확인
        cmap_idx = self.cmap_combo.currentIndex() if hasattr(self, 'cmap_combo') else 0
        cmap_name = self.cmap_combo.currentText() if cmap_idx > 0 else None
        
        if cmap_idx == 0:
            # 기본 분류형 컬러맵 - 범례와 일치하도록
            bounds = [0, 2, 5, 15, 30, 60, 150, 300]
            colors = [
                '#FFCCCC', '#FF6666', '#FF9900', '#FFFF00',
                '#66FF66', '#00CCFF', '#0066FF'
            ]
            cmap = ListedColormap(colors)
            cmap.set_bad(color='none')
            cmap.set_under(color='#F8F8F8')
            norm = BoundaryNorm(bounds, cmap.N)
        else:
            # 연속형 컬러맵
            cmap = plt.get_cmap(cmap_name).copy()
            cmap.set_bad(color='none')
            norm = plt.Normalize(vmin=0, vmax=150)
        
        # NaN 처리
        H_clean = np.where(np.isnan(H_eff), 0, H_eff)
        H_masked = np.ma.masked_where(H_clean < 0.1, H_clean)
        
        return self.ax.imshow(H_masked, cmap=cmap, norm=norm,
                              origin='upper', aspect='equal',
                              alpha=self.settings['colormap_alpha'])
    
    def _plot_wind_speed(self, speed):
        """Wind Speed 표시."""
        # 🆕 컬러맵 선택 확인
        cmap_idx = self.cmap_combo.currentIndex() if hasattr(self, 'cmap_combo') else 0
        cmap_name = self.cmap_combo.currentText() if cmap_idx > 0 else None
        
        if cmap_idx == 0:
            # 기본 분류형 컬러맵 - 0.0부터 시작하도록 수정
            bounds = [0, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
            colors = ['#F0F0F0', '#E0FFE0', '#80FF80', '#00FF00',
                      '#FFFF00', '#FFA500', '#FF4500', '#FF0000', '#800000']
            cmap = ListedColormap(colors)
            cmap.set_bad(color='none')  # 마스킹 영역 투명
            cmap.set_under(color='#F0F0F0')  # 범위 미만은 회색
            norm = BoundaryNorm(bounds, cmap.N)
        else:
            # 연속형 컬러맵
            cmap = plt.get_cmap(cmap_name).copy()
            cmap.set_bad(color='none')
            norm = plt.Normalize(vmin=0, vmax=5)
        
        # NaN 처리
        speed_clean = np.where(np.isnan(speed), 0, speed)
        speed_masked = np.ma.masked_where(speed_clean < 0.01, speed_clean)
        
        return self.ax.imshow(speed_masked, cmap=cmap, norm=norm,
                              origin='upper', aspect='equal',
                              alpha=self.settings['colormap_alpha'])
    
    def _plot_wind_direction(self, wind_dir, speed=None):
        """Wind Dir 표시."""
        if speed is not None:
            wind_dir_masked = np.ma.masked_where(speed < 0.05, wind_dir)
        else:
            wind_dir_masked = wind_dir
        
        return self.ax.imshow(wind_dir_masked, cmap='hsv',
                              vmin=0, vmax=360,
                              origin='upper', aspect='equal',
                              alpha=self.settings['colormap_alpha'])
    
    def _plot_temperature_deviation(self, T_dev):
        """Temp 편차 표시 (냉각 정도).
        
        v3.15.2: 음수 값(냉각) 처리 수정
        - T_deviation은 음수(냉각)이므로 절대값으로 변환하여 표시
        - 또는 음수 범례 사용
        """
        # ★ 음수 값을 양수로 변환 (냉각 강도 표시)
        T_abs = np.abs(T_dev)
        
        # Temp 편차 색상: 파랑(강한 냉각) → 흰색(약한 냉각)
        bounds = [0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0]
        colors = [
            '#FFFFFF',  # 0-0.5K: 흰색 (거의 냉각 없음)
            '#E0F0FF',  # 0.5-1K: 매우 연한 파랑
            '#B0D8FF',  # 1-2K: 연한 파랑
            '#80C0FF',  # 2-3K: 하늘색
            '#40A0FF',  # 3-5K: 파랑
            '#0080FF',  # 5-7K: 진한 파랑
            '#0040CC',  # 7-10K: 남색
            '#000080',  # 10-15K: 진한 남색
        ]
        
        cmap = ListedColormap(colors)
        cmap.set_bad(color='none')  # NaN 투명
        norm = BoundaryNorm(bounds, cmap.N)
        
        # 0.1K 미만은 마스킹
        T_masked = np.ma.masked_where(T_abs < 0.1, T_abs)
        
        return self.ax.imshow(T_masked, cmap=cmap, norm=norm,
                              origin='upper', aspect='equal',
                              alpha=self.settings['colormap_alpha'])
    
    def _add_wind_vectors(self, result):
        """바람 벡터 추가."""
        u = result.get('u')
        v = result.get('v')
        speed = result.get('wind_speed')
        
        if u is None or v is None:
            return
        
        ny, nx = u.shape
        
        # 밀도에서 서브샘플링 간격 계산
        density = self.settings['arrow_density']
        subsample = max(3, 55 - density)
        
        y_idx = np.arange(subsample//2, ny, subsample)
        x_idx = np.arange(subsample//2, nx, subsample)
        X, Y = np.meshgrid(x_idx, y_idx)
        
        U = u[Y, X]
        V = v[Y, X]
        
        # 최소 Wind Speed 마스킹
        if speed is not None:
            S = speed[Y, X]
            mask = S < self.settings['min_wind_speed']
            U = np.ma.array(U, mask=mask)
            V = np.ma.array(V, mask=mask)
        
        self.ax.quiver(
            X, Y, U, -V,
            color=self.settings['arrow_color'],
            scale=self.settings['arrow_scale'],
            width=self.settings['arrow_width'],
            headwidth=3,
            headlength=4,
            alpha=self.settings['arrow_alpha'],
            pivot='middle'
        )
    
    def _save_png(self):
        """PNG 저장."""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "PNG 이미지 저장", "", "PNG 파일 (*.png)"
        )
        
        if file_path:
            if not file_path.lower().endswith('.png'):
                file_path += '.png'
            self.figure.savefig(file_path, dpi=150, bbox_inches='tight',
                               facecolor='white', edgecolor='none')
            self.info_label.setText(f"✓ 저장됨: {file_path}")
    
    def _save_gif(self):
        """GIF Animation 저장."""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "GIF Animation 저장", "", "GIF 파일 (*.gif)"
        )
        
        if not file_path:
            return
        
        if not file_path.lower().endswith('.gif'):
            file_path += '.gif'
        
        try:
            from PIL import Image
            import io
            
            progress = QProgressDialog("GIF 생성 중...", "취소", 0, len(self.results), self)
            progress.setWindowModality(Qt.WindowModal)
            progress.show()
            
            frames = []
            original_frame = self.current_frame
            
            for i in range(len(self.results)):
                if progress.wasCanceled():
                    break
                
                progress.setValue(i)
                
                self.current_frame = i
                self._update_display()
                
                buf = io.BytesIO()
                self.figure.savefig(buf, format='png', dpi=100,
                                   bbox_inches='tight', facecolor='white')
                buf.seek(0)
                img = Image.open(buf)
                frames.append(img.copy())
                buf.close()
            
            self.current_frame = original_frame
            self._update_display()
            self.time_slider.setValue(original_frame)
            
            progress.setValue(len(self.results))
            
            if frames:
                frames[0].save(
                    file_path,
                    save_all=True,
                    append_images=frames[1:],
                    duration=500,
                    loop=0
                )
                self.info_label.setText(f"✓ GIF 저장됨: {file_path}\n({len(frames)}개 프레임)")
            
            progress.close()
            
        except ImportError:
            from qgis.PyQt.QtWidgets import QMessageBox
            QMessageBox.warning(self, "알림",
                "PIL/Pillow가 필요합니다.\n"
                "OSGeo4W Shell에서: pip install Pillow")
        except Exception as e:
            from qgis.PyQt.QtWidgets import QMessageBox
            QMessageBox.critical(self, "오류", f"GIF 저장 실패:\n{str(e)}")
    
    def closeEvent(self, event):
        """창 닫기."""
        if self.animation_timer:
            self.animation_timer.stop()
            self.animation_timer = None
        event.accept()
