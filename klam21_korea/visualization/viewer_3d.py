"""
viewer_3d.py - KLAM21-K 3D 시계열 시각화 모듈

냉기류 시뮬레이션 결과를 3차원으로 시각화하고,
시간에 따른 변화를 인터랙티브하게 탐색할 수 있는 뷰어.

주요 기능:
  - 3D 지형 위 냉기층 깊이 시각화
  - 풍향/풍속 벡터 표시 (화살표)
  - 시간 슬라이더로 애니메이션
  - 마우스 드래그로 회전/줌/이동
  - 다양한 시점 프리셋 (조감도, 측면, 등)
  - 색상 맵 선택 및 범위 조절
  - GIF/MP4 애니메이션 내보내기

Author: KLAM21-K Development Team
Version: 3.0.0
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
import tempfile
import os
import logging

logger = logging.getLogger(__name__)

# PyVista 가용성 확인
try:
    import pyvista as pv
    from pyvista import themes
    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False
    logger.warning("PyVista가 설치되지 않음. 3D 시각화 기능 제한됨.")

# PyVistaQt 가용성 확인 (QGIS 통합용)
try:
    from pyvistaqt import QtInteractor, BackgroundPlotter
    HAS_PYVISTAQT = True
except ImportError:
    HAS_PYVISTAQT = False

# matplotlib 3D (fallback)
try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
    HAS_MPL3D = True
except ImportError:
    HAS_MPL3D = False

# PyQt5
try:
    from PyQt5.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QSlider, QLabel,
        QPushButton, QComboBox, QSpinBox, QDoubleSpinBox,
        QGroupBox, QCheckBox, QFileDialog, QProgressDialog,
        QSplitter, QFrame, QToolButton, QButtonGroup
    )
    from PyQt5.QtCore import Qt, QTimer, pyqtSignal
    from PyQt5.QtGui import QIcon
    HAS_QT = True
except ImportError:
    HAS_QT = False


# ═══════════════════════════════════════════════════════════════════════
# 3D 데이터 준비 클래스
# ═══════════════════════════════════════════════════════════════════════

class KLAM3DDataPreparer:
    """
    KLAM21-K 시뮬레이션 결과를 3D 시각화용 데이터로 변환.
    """
    
    def __init__(self, dem: np.ndarray, 
                 geotransform: Tuple[float, ...],
                 results: List[Dict[str, np.ndarray]]):
        """
        Args:
            dem: DEM 배열 (rows, cols)
            geotransform: (x_origin, pixel_w, 0, y_origin, 0, pixel_h)
            results: KLAM21-K 시뮬레이션 결과 리스트
                     각 요소: {'H': 냉기층깊이, 'u': u성분, 'v': v성분, 'E': 열적자, 'time': 시간(분)}
        """
        self.dem = dem
        self.gt = geotransform
        self.results = results
        self.n_times = len(results)
        
        # 좌표 그리드 생성
        self.rows, self.cols = dem.shape
        self.x_coords = self.gt[0] + np.arange(self.cols) * self.gt[1]
        self.y_coords = self.gt[3] + np.arange(self.rows) * self.gt[5]
        self.X, self.Y = np.meshgrid(self.x_coords, self.y_coords)
        
        # 데이터 범위 계산
        self._compute_ranges()
    
    def _compute_ranges(self):
        """전체 시계열의 데이터 범위 계산."""
        all_H = [r.get('H', np.zeros_like(self.dem)) for r in self.results]
        all_E = [r.get('E', np.zeros_like(self.dem)) for r in self.results]
        
        # 풍속 계산
        all_speed = []
        for r in self.results:
            u = r.get('u', np.zeros_like(self.dem))
            v = r.get('v', np.zeros_like(self.dem))
            all_speed.append(np.sqrt(u**2 + v**2))
        
        self.H_range = (0, max(np.nanmax(h) for h in all_H) if all_H else 100)
        self.E_range = (0, max(np.nanmax(e) for e in all_E) if all_E else 1000)
        self.speed_range = (0, max(np.nanmax(s) for s in all_speed) if all_speed else 3)
        self.z_range = (np.nanmin(self.dem), np.nanmax(self.dem))
    
    def get_time_data(self, time_idx: int) -> Dict[str, Any]:
        """특정 시간의 3D 시각화 데이터 반환."""
        if time_idx < 0 or time_idx >= self.n_times:
            time_idx = 0
        
        r = self.results[time_idx]
        H = r.get('H', np.zeros_like(self.dem))
        E = r.get('E', np.zeros_like(self.dem))
        u = r.get('u', np.zeros_like(self.dem))
        v = r.get('v', np.zeros_like(self.dem))
        time_min = r.get('time', time_idx * 10)
        
        # 냉기층 상단 고도 = DEM + H_eff
        cold_air_top = self.dem + H * (5/12)  # β = 5/12
        
        # 풍속
        speed = np.sqrt(u**2 + v**2)
        
        return {
            'X': self.X,
            'Y': self.Y,
            'dem': self.dem,
            'H': H,
            'H_eff': H * (5/12),
            'E': E,
            'u': u,
            'v': v,
            'speed': speed,
            'cold_air_top': cold_air_top,
            'time_min': time_min,
            'time_str': f"{int(time_min // 60):02d}:{int(time_min % 60):02d}",
        }
    
    def create_terrain_mesh(self, z_scale: float = 1.0) -> 'pv.StructuredGrid':
        """PyVista 지형 메쉬 생성."""
        if not HAS_PYVISTA:
            raise RuntimeError("PyVista 필요")
        
        # Z 스케일 적용
        Z = self.dem * z_scale
        
        # StructuredGrid 생성
        grid = pv.StructuredGrid(self.X, self.Y, Z)
        return grid
    
    def create_cold_air_mesh(self, time_idx: int, z_scale: float = 1.0) -> 'pv.StructuredGrid':
        """냉기층 상단면 메쉬 생성."""
        if not HAS_PYVISTA:
            raise RuntimeError("PyVista 필요")
        
        data = self.get_time_data(time_idx)
        Z = data['cold_air_top'] * z_scale
        
        grid = pv.StructuredGrid(self.X, self.Y, Z)
        grid['H_eff'] = data['H_eff'].flatten(order='F')
        grid['speed'] = data['speed'].flatten(order='F')
        grid['E'] = data['E'].flatten(order='F')
        
        return grid
    
    def create_wind_vectors(self, time_idx: int, 
                           z_scale: float = 1.0,
                           subsample: int = 10,
                           arrow_scale: float = 50.0) -> 'pv.PolyData':
        """풍향/풍속 화살표 생성."""
        if not HAS_PYVISTA:
            raise RuntimeError("PyVista 필요")
        
        data = self.get_time_data(time_idx)
        
        # 서브샘플링
        X_sub = self.X[::subsample, ::subsample]
        Y_sub = self.Y[::subsample, ::subsample]
        Z_sub = data['cold_air_top'][::subsample, ::subsample] * z_scale
        u_sub = data['u'][::subsample, ::subsample]
        v_sub = data['v'][::subsample, ::subsample]
        speed_sub = data['speed'][::subsample, ::subsample]
        
        # 포인트 생성
        points = np.column_stack([
            X_sub.flatten(),
            Y_sub.flatten(),
            Z_sub.flatten()
        ])
        
        # 벡터 (수평 풍향, 수직성분 0)
        vectors = np.column_stack([
            u_sub.flatten() * arrow_scale,
            v_sub.flatten() * arrow_scale,
            np.zeros(u_sub.size)
        ])
        
        # PolyData 생성
        point_cloud = pv.PolyData(points)
        point_cloud['vectors'] = vectors
        point_cloud['speed'] = speed_sub.flatten()
        
        return point_cloud


# ═══════════════════════════════════════════════════════════════════════
# PyVista 기반 3D 뷰어 위젯
# ═══════════════════════════════════════════════════════════════════════

class PyVista3DViewer(QWidget):
    """
    PyVista 기반 인터랙티브 3D 뷰어 위젯.
    """
    
    timeChanged = pyqtSignal(int)  # 시간 인덱스 변경 시그널
    
    # 시점 프리셋
    VIEW_PRESETS = {
        '조감도 (북동)': {'azimuth': 45, 'elevation': 30},
        '조감도 (북서)': {'azimuth': -45, 'elevation': 30},
        '조감도 (남동)': {'azimuth': 135, 'elevation': 30},
        '조감도 (남서)': {'azimuth': -135, 'elevation': 30},
        '측면 (동)': {'azimuth': 90, 'elevation': 10},
        '측면 (서)': {'azimuth': -90, 'elevation': 10},
        '측면 (남)': {'azimuth': 180, 'elevation': 10},
        '측면 (북)': {'azimuth': 0, 'elevation': 10},
        '정상 (위)': {'azimuth': 0, 'elevation': 90},
    }
    
    # 컬러맵 옵션
    COLORMAPS = {
        '냉기층 깊이': 'Blues',
        '열적자': 'coolwarm',
        '풍속': 'viridis',
        '지형': 'terrain',
    }
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        if not HAS_PYVISTA or not HAS_PYVISTAQT:
            raise RuntimeError(
                "PyVista와 PyVistaQt가 필요합니다.\n"
                "설치: pip install pyvista pyvistaqt"
            )
        
        self.data_preparer = None
        self.current_time_idx = 0
        self.is_playing = False
        self.play_timer = QTimer()
        self.play_timer.timeout.connect(self._on_play_tick)
        
        # 시각화 설정
        self.z_scale = 3.0  # 수직 과장
        self.arrow_subsample = 10
        self.arrow_scale = 50.0
        self.show_terrain = True
        self.show_cold_air = True
        self.show_vectors = True
        self.terrain_opacity = 0.8
        self.cold_air_opacity = 0.6
        
        self._setup_ui()
    
    def _setup_ui(self):
        """UI 구성."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # 상단: 3D 뷰어
        self.plotter = QtInteractor(self)
        self.plotter.set_background('white')
        layout.addWidget(self.plotter.interactor, stretch=1)
        
        # 하단: 컨트롤 패널
        control_panel = self._create_control_panel()
        layout.addWidget(control_panel)
    
    def _create_control_panel(self) -> QWidget:
        """컨트롤 패널 생성."""
        panel = QFrame()
        panel.setFrameStyle(QFrame.StyledPanel)
        layout = QVBoxLayout(panel)
        
        # ─── 시간 컨트롤 ───
        time_group = QGroupBox("시간 조절")
        time_layout = QHBoxLayout(time_group)
        
        # 재생 버튼
        self.play_btn = QPushButton("▶ 재생")
        self.play_btn.setCheckable(True)
        self.play_btn.clicked.connect(self._toggle_play)
        time_layout.addWidget(self.play_btn)
        
        # 시간 슬라이더
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setMinimum(0)
        self.time_slider.setMaximum(0)
        self.time_slider.valueChanged.connect(self._on_time_changed)
        time_layout.addWidget(self.time_slider, stretch=1)
        
        # 시간 레이블
        self.time_label = QLabel("00:00")
        self.time_label.setMinimumWidth(60)
        time_layout.addWidget(self.time_label)
        
        # 재생 속도
        time_layout.addWidget(QLabel("속도:"))
        self.speed_spin = QSpinBox()
        self.speed_spin.setRange(100, 2000)
        self.speed_spin.setValue(500)
        self.speed_spin.setSuffix(" ms")
        self.speed_spin.valueChanged.connect(self._update_play_speed)
        time_layout.addWidget(self.speed_spin)
        
        layout.addWidget(time_group)
        
        # ─── 시점/표시 옵션 ───
        options_layout = QHBoxLayout()
        
        # 시점 프리셋
        view_group = QGroupBox("시점")
        view_layout = QHBoxLayout(view_group)
        
        self.view_combo = QComboBox()
        self.view_combo.addItems(self.VIEW_PRESETS.keys())
        self.view_combo.currentTextChanged.connect(self._on_view_preset_changed)
        view_layout.addWidget(self.view_combo)
        
        self.reset_view_btn = QPushButton("초기화")
        self.reset_view_btn.clicked.connect(self._reset_view)
        view_layout.addWidget(self.reset_view_btn)
        
        options_layout.addWidget(view_group)
        
        # 표시 옵션
        display_group = QGroupBox("표시")
        display_layout = QHBoxLayout(display_group)
        
        self.terrain_check = QCheckBox("지형")
        self.terrain_check.setChecked(True)
        self.terrain_check.stateChanged.connect(self._update_display)
        display_layout.addWidget(self.terrain_check)
        
        self.cold_air_check = QCheckBox("냉기층")
        self.cold_air_check.setChecked(True)
        self.cold_air_check.stateChanged.connect(self._update_display)
        display_layout.addWidget(self.cold_air_check)
        
        self.vectors_check = QCheckBox("바람")
        self.vectors_check.setChecked(True)
        self.vectors_check.stateChanged.connect(self._update_display)
        display_layout.addWidget(self.vectors_check)
        
        options_layout.addWidget(display_group)
        
        # 수직 과장
        scale_group = QGroupBox("수직 과장")
        scale_layout = QHBoxLayout(scale_group)
        
        self.z_scale_spin = QDoubleSpinBox()
        self.z_scale_spin.setRange(0.5, 20.0)
        self.z_scale_spin.setValue(3.0)
        self.z_scale_spin.setSingleStep(0.5)
        self.z_scale_spin.setSuffix("x")
        self.z_scale_spin.valueChanged.connect(self._on_z_scale_changed)
        scale_layout.addWidget(self.z_scale_spin)
        
        options_layout.addWidget(scale_group)
        
        # 컬러맵
        cmap_group = QGroupBox("색상")
        cmap_layout = QHBoxLayout(cmap_group)
        
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(self.COLORMAPS.keys())
        self.cmap_combo.currentTextChanged.connect(self._on_colormap_changed)
        cmap_layout.addWidget(self.cmap_combo)
        
        options_layout.addWidget(cmap_group)
        
        layout.addLayout(options_layout)
        
        # ─── 내보내기 ───
        export_layout = QHBoxLayout()
        
        self.export_image_btn = QPushButton("📷 이미지 저장")
        self.export_image_btn.clicked.connect(self._export_image)
        export_layout.addWidget(self.export_image_btn)
        
        self.export_gif_btn = QPushButton("🎬 GIF 애니메이션")
        self.export_gif_btn.clicked.connect(self._export_gif)
        export_layout.addWidget(self.export_gif_btn)
        
        export_layout.addStretch()
        
        # 정보 레이블
        self.info_label = QLabel()
        export_layout.addWidget(self.info_label)
        
        layout.addLayout(export_layout)
        
        return panel
    
    def set_data(self, dem: np.ndarray, 
                 geotransform: Tuple[float, ...],
                 results: List[Dict[str, np.ndarray]]):
        """시뮬레이션 데이터 설정."""
        self.data_preparer = KLAM3DDataPreparer(dem, geotransform, results)
        
        # 슬라이더 범위 설정
        self.time_slider.setMaximum(self.data_preparer.n_times - 1)
        self.time_slider.setValue(0)
        
        # 정보 업데이트
        self.info_label.setText(
            f"격자: {self.data_preparer.cols}x{self.data_preparer.rows}, "
            f"시간 스텝: {self.data_preparer.n_times}"
        )
        
        # 초기 렌더링
        self._render_scene()
    
    def _render_scene(self):
        """현재 상태로 3D 장면 렌더링."""
        if self.data_preparer is None:
            return
        
        self.plotter.clear()
        
        z_scale = self.z_scale_spin.value()
        cmap_name = self.COLORMAPS.get(
            self.cmap_combo.currentText(), 'Blues'
        )
        
        # 지형 메쉬
        if self.terrain_check.isChecked():
            terrain = self.data_preparer.create_terrain_mesh(z_scale)
            self.plotter.add_mesh(
                terrain,
                scalars=self.data_preparer.dem.flatten(order='F'),
                cmap='terrain',
                opacity=self.terrain_opacity,
                show_scalar_bar=False,
                name='terrain'
            )
        
        # 냉기층 메쉬
        if self.cold_air_check.isChecked():
            cold_air = self.data_preparer.create_cold_air_mesh(
                self.current_time_idx, z_scale
            )
            self.plotter.add_mesh(
                cold_air,
                scalars='H_eff',
                cmap=cmap_name,
                opacity=self.cold_air_opacity,
                clim=[0, self.data_preparer.H_range[1] * (5/12)],
                show_scalar_bar=True,
                scalar_bar_args={
                    'title': '유효 냉기층 깊이 (m)',
                    'vertical': True,
                    'position_x': 0.85,
                },
                name='cold_air'
            )
        
        # 풍향 벡터
        if self.vectors_check.isChecked():
            vectors = self.data_preparer.create_wind_vectors(
                self.current_time_idx, z_scale,
                self.arrow_subsample, self.arrow_scale
            )
            arrows = vectors.glyph(
                orient='vectors',
                scale='speed',
                factor=1.0,
            )
            self.plotter.add_mesh(
                arrows,
                scalars='speed',
                cmap='viridis',
                show_scalar_bar=False,
                name='vectors'
            )
        
        # 시간 텍스트
        data = self.data_preparer.get_time_data(self.current_time_idx)
        self.plotter.add_text(
            f"시간: {data['time_str']}",
            position='upper_left',
            font_size=12,
            name='time_text'
        )
        
        self.plotter.reset_camera()
    
    def _update_cold_air_only(self):
        """냉기층만 업데이트 (빠른 애니메이션용)."""
        if self.data_preparer is None:
            return
        
        z_scale = self.z_scale_spin.value()
        cmap_name = self.COLORMAPS.get(
            self.cmap_combo.currentText(), 'Blues'
        )
        
        # 기존 메쉬 제거 후 다시 추가
        self.plotter.remove_actor('cold_air')
        self.plotter.remove_actor('vectors')
        self.plotter.remove_actor('time_text')
        
        if self.cold_air_check.isChecked():
            cold_air = self.data_preparer.create_cold_air_mesh(
                self.current_time_idx, z_scale
            )
            self.plotter.add_mesh(
                cold_air,
                scalars='H_eff',
                cmap=cmap_name,
                opacity=self.cold_air_opacity,
                clim=[0, self.data_preparer.H_range[1] * (5/12)],
                show_scalar_bar=True,
                scalar_bar_args={
                    'title': '유효 냉기층 깊이 (m)',
                    'vertical': True,
                    'position_x': 0.85,
                },
                name='cold_air'
            )
        
        if self.vectors_check.isChecked():
            vectors = self.data_preparer.create_wind_vectors(
                self.current_time_idx, z_scale,
                self.arrow_subsample, self.arrow_scale
            )
            arrows = vectors.glyph(
                orient='vectors',
                scale='speed',
                factor=1.0,
            )
            self.plotter.add_mesh(
                arrows,
                scalars='speed',
                cmap='viridis',
                show_scalar_bar=False,
                name='vectors'
            )
        
        data = self.data_preparer.get_time_data(self.current_time_idx)
        self.plotter.add_text(
            f"시간: {data['time_str']}",
            position='upper_left',
            font_size=12,
            name='time_text'
        )
    
    # ─── 이벤트 핸들러 ───
    
    def _on_time_changed(self, value):
        """시간 슬라이더 변경."""
        self.current_time_idx = value
        
        if self.data_preparer:
            data = self.data_preparer.get_time_data(value)
            self.time_label.setText(data['time_str'])
            self._update_cold_air_only()
        
        self.timeChanged.emit(value)
    
    def _toggle_play(self, checked):
        """재생/일시정지 토글."""
        self.is_playing = checked
        if checked:
            self.play_btn.setText("⏸ 일시정지")
            self.play_timer.start(self.speed_spin.value())
        else:
            self.play_btn.setText("▶ 재생")
            self.play_timer.stop()
    
    def _on_play_tick(self):
        """재생 타이머 틱."""
        if self.data_preparer is None:
            return
        
        next_idx = self.current_time_idx + 1
        if next_idx >= self.data_preparer.n_times:
            next_idx = 0  # 루프
        
        self.time_slider.setValue(next_idx)
    
    def _update_play_speed(self, value):
        """재생 속도 변경."""
        if self.is_playing:
            self.play_timer.setInterval(value)
    
    def _on_view_preset_changed(self, name):
        """시점 프리셋 변경."""
        if name in self.VIEW_PRESETS:
            preset = self.VIEW_PRESETS[name]
            self.plotter.camera_position = 'xy'
            self.plotter.camera.azimuth = preset['azimuth']
            self.plotter.camera.elevation = preset['elevation']
            self.plotter.reset_camera()
    
    def _reset_view(self):
        """시점 초기화."""
        self.plotter.reset_camera()
        self.plotter.view_isometric()
    
    def _update_display(self):
        """표시 옵션 변경."""
        self.show_terrain = self.terrain_check.isChecked()
        self.show_cold_air = self.cold_air_check.isChecked()
        self.show_vectors = self.vectors_check.isChecked()
        self._render_scene()
    
    def _on_z_scale_changed(self, value):
        """수직 과장 변경."""
        self.z_scale = value
        self._render_scene()
    
    def _on_colormap_changed(self, name):
        """컬러맵 변경."""
        self._render_scene()
    
    def _export_image(self):
        """현재 화면 이미지 저장."""
        path, _ = QFileDialog.getSaveFileName(
            self, "이미지 저장", "",
            "PNG 이미지 (*.png);;JPEG 이미지 (*.jpg)"
        )
        if path:
            self.plotter.screenshot(path)
            logger.info(f"이미지 저장: {path}")
    
    def _export_gif(self):
        """GIF 애니메이션 내보내기."""
        if self.data_preparer is None:
            return
        
        path, _ = QFileDialog.getSaveFileName(
            self, "GIF 저장", "",
            "GIF 애니메이션 (*.gif)"
        )
        if not path:
            return
        
        # 진행 대화상자
        progress = QProgressDialog(
            "GIF 생성 중...", "취소", 0, self.data_preparer.n_times, self
        )
        progress.setWindowTitle("애니메이션 내보내기")
        progress.setWindowModality(Qt.WindowModal)
        
        try:
            self.plotter.open_gif(path)
            
            for i in range(self.data_preparer.n_times):
                if progress.wasCanceled():
                    break
                
                self.time_slider.setValue(i)
                self.plotter.write_frame()
                progress.setValue(i + 1)
            
            self.plotter.close()
            logger.info(f"GIF 저장: {path}")
            
        except Exception as e:
            logger.error(f"GIF 생성 실패: {e}")
        finally:
            progress.close()
    
    def closeEvent(self, event):
        """위젯 닫힐 때."""
        self.play_timer.stop()
        self.plotter.close()
        super().closeEvent(event)


# ═══════════════════════════════════════════════════════════════════════
# Matplotlib Fallback 3D 뷰어 (PyVista 없을 때)
# ═══════════════════════════════════════════════════════════════════════

class Matplotlib3DViewer(QWidget):
    """
    Matplotlib 기반 간이 3D 뷰어 (PyVista 대안).
    """
    
    timeChanged = pyqtSignal(int)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        if not HAS_MPL3D:
            raise RuntimeError("Matplotlib가 필요합니다.")
        
        self.data_preparer = None
        self.current_time_idx = 0
        
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Figure 생성
        self.fig = plt.figure(figsize=(10, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.canvas = FigureCanvasQTAgg(self.fig)
        layout.addWidget(self.canvas, stretch=1)
        
        # 시간 슬라이더
        slider_layout = QHBoxLayout()
        slider_layout.addWidget(QLabel("시간:"))
        
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.valueChanged.connect(self._on_time_changed)
        slider_layout.addWidget(self.time_slider, stretch=1)
        
        self.time_label = QLabel("00:00")
        slider_layout.addWidget(self.time_label)
        
        layout.addLayout(slider_layout)
    
    def set_data(self, dem: np.ndarray,
                 geotransform: Tuple[float, ...],
                 results: List[Dict[str, np.ndarray]]):
        """데이터 설정."""
        self.data_preparer = KLAM3DDataPreparer(dem, geotransform, results)
        self.time_slider.setMaximum(self.data_preparer.n_times - 1)
        self._render()
    
    def _render(self):
        """현재 시간 렌더링."""
        if self.data_preparer is None:
            return
        
        self.ax.clear()
        
        data = self.data_preparer.get_time_data(self.current_time_idx)
        
        # 서브샘플링
        step = max(1, self.data_preparer.rows // 50)
        X = data['X'][::step, ::step]
        Y = data['Y'][::step, ::step]
        Z = data['dem'][::step, ::step]
        H = data['H_eff'][::step, ::step]
        
        # 지형
        self.ax.plot_surface(
            X, Y, Z, alpha=0.5, cmap='terrain',
            linewidth=0, antialiased=True
        )
        
        # 냉기층 상단
        self.ax.plot_surface(
            X, Y, Z + H, alpha=0.6, cmap='Blues',
            linewidth=0, antialiased=True
        )
        
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_zlabel('고도 (m)')
        self.ax.set_title(f"시간: {data['time_str']}")
        
        self.canvas.draw()
    
    def _on_time_changed(self, value):
        self.current_time_idx = value
        if self.data_preparer:
            data = self.data_preparer.get_time_data(value)
            self.time_label.setText(data['time_str'])
            self._render()
        self.timeChanged.emit(value)


# ═══════════════════════════════════════════════════════════════════════
# 팩토리 함수
# ═══════════════════════════════════════════════════════════════════════

def create_3d_viewer(parent=None) -> QWidget:
    """
    사용 가능한 최적의 3D 뷰어 생성.
    
    PyVista 우선, 없으면 Matplotlib fallback.
    """
    if HAS_PYVISTA and HAS_PYVISTAQT:
        logger.info("PyVista 3D 뷰어 사용")
        return PyVista3DViewer(parent)
    elif HAS_MPL3D:
        logger.info("Matplotlib 3D 뷰어 사용 (제한적 기능)")
        return Matplotlib3DViewer(parent)
    else:
        raise RuntimeError(
            "3D 시각화를 위해 PyVista 또는 Matplotlib가 필요합니다.\n"
            "설치: pip install pyvista pyvistaqt matplotlib"
        )


def check_3d_support() -> Dict[str, bool]:
    """3D 시각화 지원 여부 확인."""
    return {
        'pyvista': HAS_PYVISTA,
        'pyvistaqt': HAS_PYVISTAQT,
        'matplotlib_3d': HAS_MPL3D,
        'full_support': HAS_PYVISTA and HAS_PYVISTAQT,
    }
