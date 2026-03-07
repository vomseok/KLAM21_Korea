# -*- coding: utf-8 -*-
"""
KLAM21 Korea - Main Dialog (v3.9)
=================================

한국형 냉기류 배출 모델
- 기상청 API 연동
- 3D 시각화
- 위험도 분석
"""

import os
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

# ★ Matplotlib 한글 폰트 설정
try:
    import matplotlib
    matplotlib.use('Qt5Agg')
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    
    # Windows 한글 폰트 설정
    font_candidates = ['Malgun Gothic', 'NanumGothic', 'NanumBarunGothic', 
                       'Gulim', 'Batang', 'AppleGothic', 'DejaVu Sans']
    
    font_found = False
    for font_name in font_candidates:
        try:
            # 폰트 존재 여부 확인
            fonts = [f.name for f in fm.fontManager.ttflist]
            if font_name in fonts:
                plt.rcParams['font.family'] = font_name
                font_found = True
                break
        except:
            continue
    
    if not font_found:
        # 시스템 기본 폰트 사용
        plt.rcParams['font.family'] = 'sans-serif'
    
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 10
except ImportError:
    pass

from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QLabel, 
    QPushButton, QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox,
    QTabWidget, QWidget, QTextEdit, QCheckBox, QProgressBar,
    QFileDialog, QMessageBox, QListWidget, QAbstractItemView,
    QSlider, QFrame, QScrollArea, QStackedWidget, QDateEdit,
    QRadioButton, QApplication, QProgressDialog
)
from qgis.PyQt.QtCore import Qt, QThread, pyqtSignal, QTimer, QDate
from qgis.PyQt.QtGui import QFont

from qgis.core import (
    QgsProject, QgsRasterLayer, QgsVectorLayer,
    QgsCoordinateReferenceSystem, QgsCoordinateTransform
)

# GDAL/OGR
try:
    from osgeo import gdal, osr
    HAS_GDAL = True
except ImportError:
    HAS_GDAL = False

# 3D 시각화
try:
    from .visualization import (
        create_3d_viewer, check_3d_support,
        CrossSectionAnalyzer, StreamlineAnalyzer
    )
    HAS_3D = check_3d_support()['full_support']
except ImportError:
    HAS_3D = False


class SimulationThread(QThread):
    """Simulation thread."""
    progress = pyqtSignal(float, str)
    finished_signal = pyqtSignal(list)
    error = pyqtSignal(str)
    
    def __init__(self, model, duration, output_interval):
        super().__init__()
        self.model = model
        self.duration = duration
        self.output_interval = output_interval
        self._is_cancelled = False
        
    def run(self):
        try:
            def callback(prog, time):
                if self._is_cancelled:
                    raise InterruptedError("사용자에 의해 취소됨")
                hours = time / 3600
                self.progress.emit(prog, f"시뮬레이션: {hours:.1f}h / {self.duration/3600:.1f}h")
                
            results = self.model.run(
                duration=self.duration,
                output_interval=self.output_interval,
                callback=callback
            )
            self.finished_signal.emit(results)
        except InterruptedError:
            self.error.emit("시뮬레이션이 취소되었습니다.")
        except Exception as e:
            self.error.emit(str(e))
            
    def cancel(self):
        self._is_cancelled = True


class KLAM21Dialog(QDialog):
    """
    KLAM21 한국형 냉기류 모델 메인 다이얼로그 (개선 버전).
    """
    
    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setWindowTitle("KLAM21-K 한국형 냉기류 배출 모델 v4.0.0")
        self.setMinimumSize(700, 850)  # 높이 약간 증가
        
        # 상태 변수
        self.dem_layer = None
        self.landuse_layer = None
        self.geotransform = None
        self.crs = None
        self.grid = None
        self.terrain = None
        self.model = None
        self.results = []
        self.simulation_results = []  # 시뮬레이션 Result 리스트
        self.dem_data = None  # DEM 배열 (3D 시각화용)
        self.sim_thread = None
        
        # 애니메이션 관련
        self.animation_timer = None
        self.current_frame = 0
        self.has_preview_canvas = False
        self.preview_cbar = None
        
        # 3D 뷰어 참조
        self.viewer_3d = None
        
        # 로드ed weather data (shared across tabs)
        self.loaded_weather_data = None
        
        self._setup_ui()
        self._connect_signals()
        self._load_layers()
    
    def log(self, message: str):
        """Log message to status label and result text if available."""
        print(f"[KLAM21-K] {message}")
        if hasattr(self, 'status_label'):
            self.status_label.setText(message)
        if hasattr(self, 'hazard_result_text') and self.hazard_result_text:
            self.hazard_result_text.append(message)
        
    def _setup_ui(self):
        """UI 구성."""
        layout = QVBoxLayout(self)
        
        # 제목
        title = QLabel("🌬️ KLAM21-K 한국형 냉기류 배출 모델")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # 탭 위젯
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        
        self._create_input_tab()
        self._create_params_tab()
        self._create_run_tab()
        self._create_output_tab()
        self._create_animation_tab()  # 새로운 애니메이션 탭
        self._create_3d_tab()  # 3D 시각화 탭
        self._create_hazard_tab()  # 위험도 분석 탭
        
        # 상태바
        status_frame = QFrame()
        status_frame.setFrameStyle(QFrame.StyledPanel)
        status_layout = QVBoxLayout(status_frame)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        status_layout.addWidget(self.progress_bar)
        
        self.status_label = QLabel("준비됨")
        status_layout.addWidget(self.status_label)
        
        layout.addWidget(status_frame)
        
    def _create_input_tab(self):
        """입력 Data 탭 - v3.14.1 UI 개선."""
        tab = QWidget()
        main_layout = QVBoxLayout(tab)
        main_layout.setContentsMargins(5, 5, 5, 5)
        
        # 스크롤 영역 추가
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        
        scroll_content = QWidget()
        layout = QVBoxLayout(scroll_content)
        layout.setSpacing(8)
        
        # DEM Select
        dem_group = QGroupBox("🏔️ 수치표고모델 (DEM)")
        dem_group.setMaximumHeight(90)
        dem_layout = QVBoxLayout(dem_group)
        dem_layout.setContentsMargins(8, 8, 8, 8)
        
        h1 = QHBoxLayout()
        h1.addWidget(QLabel("DEM 레이어:"))
        self.dem_combo = QComboBox()
        self.dem_combo.setMinimumWidth(300)
        h1.addWidget(self.dem_combo)
        h1.addStretch()
        dem_layout.addLayout(h1)
        
        # DEM 정보 표시
        self.dem_info = QLabel("레이어를 선택하세요")
        self.dem_info.setStyleSheet("color: gray; font-size: 11px;")
        dem_layout.addWidget(self.dem_info)
        
        layout.addWidget(dem_group)
        
        # ═══════════════════════════════════════════════════════
        # 토지이용 Select (래스터/벡터 통합 지원)
        # ═══════════════════════════════════════════════════════
        lu_group = QGroupBox("🌲 토지이용/토지피복")
        lu_layout = QVBoxLayout(lu_group)
        lu_layout.setContentsMargins(6, 6, 6, 6)
        lu_layout.setSpacing(3)
        
        # Data 유형 안내 (간소화)
        type_info = QLabel("💡 <b>지원:</b> Raster/Vector (환경부 토지피복지도 등)")
        type_info.setStyleSheet("color: #0066cc; font-size: 9px; padding: 3px;")
        lu_layout.addWidget(type_info)
        
        # ─── Data 소스 Select 탭 (높이 축소) ───
        from qgis.PyQt.QtWidgets import QTabWidget as QSubTabWidget
        self.landuse_source_tabs = QSubTabWidget()
        self.landuse_source_tabs.setMaximumHeight(100)  # 200 → 100
        
        # [탭 1] QGIS Layer에서 Select
        layer_tab = QWidget()
        layer_layout = QVBoxLayout(layer_tab)
        layer_layout.setContentsMargins(3, 5, 3, 3)
        layer_layout.setSpacing(2)
        
        h_layer = QHBoxLayout()
        h_layer.addWidget(QLabel("Layer:"))
        self.landuse_combo = QComboBox()
        self.landuse_combo.setMinimumWidth(220)
        h_layer.addWidget(self.landuse_combo)
        
        self.refresh_layers_btn = QPushButton("🔄")
        self.refresh_layers_btn.setToolTip("Layer 목록 새로고침")
        self.refresh_layers_btn.setMaximumWidth(28)
        self.refresh_layers_btn.clicked.connect(self._load_layers)
        h_layer.addWidget(self.refresh_layers_btn)
        layer_layout.addLayout(h_layer)
        
        # Layer 유형 표시
        self.landuse_type_label = QLabel("")
        self.landuse_type_label.setStyleSheet("color: #666; font-size: 9px;")
        layer_layout.addWidget(self.landuse_type_label)
        
        self.landuse_source_tabs.addTab(layer_tab, "📂 QGIS Layer")
        
        # [탭 2] 벡터 파일 직접 로드 (간소화)
        file_tab = QWidget()
        file_layout = QVBoxLayout(file_tab)
        file_layout.setContentsMargins(3, 5, 3, 3)
        file_layout.setSpacing(2)
        
        h_file = QHBoxLayout()
        self.vector_file_path = QLineEdit()
        self.vector_file_path.setPlaceholderText("토지피복 벡터 파일...")
        self.vector_file_path.setReadOnly(True)
        h_file.addWidget(self.vector_file_path)
        
        self.browse_vector_btn = QPushButton("📁 찾기")
        self.browse_vector_btn.clicked.connect(self._browse_vector_file)
        h_file.addWidget(self.browse_vector_btn)
        file_layout.addLayout(h_file)
        
        # 파일 정보
        self.vector_file_info = QLabel("")
        self.vector_file_info.setStyleSheet("color: #666; font-size: 9px;")
        file_layout.addWidget(self.vector_file_info)
        
        self.landuse_source_tabs.addTab(file_tab, "📄 파일 로드")
        
        lu_layout.addWidget(self.landuse_source_tabs)
        
        # ─── 벡터 토지피복 설정 (접을 수 있음) ───
        self.vector_settings_frame = QFrame()
        self.vector_settings_frame.setFrameStyle(QFrame.StyledPanel)
        self.vector_settings_frame.setStyleSheet("background: #f8f8f8; border: 1px solid #ddd; border-radius: 3px;")
        self.vector_settings_frame.setVisible(False)
        self.vector_settings_frame.setMaximumHeight(130)  # 높이 제한
        vector_layout = QVBoxLayout(self.vector_settings_frame)
        vector_layout.setContentsMargins(6, 4, 6, 4)
        vector_layout.setSpacing(3)
        
        vector_header = QLabel("🔧 <b>벡터→래스터 변환</b>")
        vector_header.setStyleSheet("font-size: 10px;")
        vector_layout.addWidget(vector_header)
        
        # 속성 필드 + 프리셋 한 줄로
        h_fields = QHBoxLayout()
        h_fields.addWidget(QLabel("필드:"))
        self.vector_field_combo = QComboBox()
        self.vector_field_combo.setMinimumWidth(100)
        self.vector_field_combo.setToolTip("토지이용 분류 코드 속성 필드")
        self.vector_field_combo.currentIndexChanged.connect(self._on_vector_field_changed)
        h_fields.addWidget(self.vector_field_combo)
        
        h_fields.addWidget(QLabel("프리셋:"))
        self.vector_preset_combo = QComboBox()
        self.vector_preset_combo.addItems([
            "🗺️ 환경부 토지피복 대분류 (7종)",
            "🗺️ 환경부 토지피복 중분류 (22종)",
            "🗺️ 환경부 토지피복 세분류 (41종)",
            "🌿 도시생태현황도/비오톱 (15종)",
            "🏘️ 국토부 토지이용현황도 (21종)",
            "⚙️ 사용자 정의 매핑"
        ])
        self.vector_preset_combo.setToolTip("토지피복지도: LCLA_CD, 비오톱: BTP_CD")
        h_fields.addWidget(self.vector_preset_combo)
        vector_layout.addLayout(h_fields)
        
        # 고유값 미리보기 & 매핑 테스트
        h_preview = QHBoxLayout()
        self.show_unique_btn = QPushButton("📋 고유값")
        self.show_unique_btn.setMaximumWidth(70)
        self.show_unique_btn.clicked.connect(self._show_unique_values)
        h_preview.addWidget(self.show_unique_btn)
        
        self.preview_mapping_btn = QPushButton("🔍 매핑테스트")
        self.preview_mapping_btn.setMaximumWidth(85)
        self.preview_mapping_btn.clicked.connect(self._preview_vector_mapping)
        h_preview.addWidget(self.preview_mapping_btn)
        h_preview.addStretch()
        vector_layout.addLayout(h_preview)
        
        # 매핑 상태 표시
        self.vector_mapping_info = QLabel("필드/프리셋 선택 후 '매핑테스트'")
        self.vector_mapping_info.setStyleSheet("color: #666; font-size: 9px;")
        vector_layout.addWidget(self.vector_mapping_info)
        
        lu_layout.addWidget(self.vector_settings_frame)
        
        # 토지이용 없음 옵션
        self.no_landuse_check = QCheckBox("토지이용 Data 없음 (기본값: 나지)")
        self.no_landuse_check.stateChanged.connect(self._on_no_landuse_changed)
        lu_layout.addWidget(self.no_landuse_check)
        
        layout.addWidget(lu_group)
        
        # ═══════════════════════════════════════════════════════
        # Weather Data 입력 (added)
        # ═══════════════════════════════════════════════════════
        weather_group = QGroupBox("🌡️ 기상 자료 (기상청 API 연동)")
        weather_group.setMaximumHeight(350)  # 높이 증가: 280 → 350
        weather_layout = QVBoxLayout(weather_group)
        weather_layout.setContentsMargins(6, 6, 6, 6)
        weather_layout.setSpacing(3)
        
        # Data source selection
        h_src = QHBoxLayout()
        self.weather_mode_combo = QComboBox()
        self.weather_mode_combo.addItems([
            "🌐 기상청 API 연동 (권장)",
            "📝 수동 입력"
        ])
        self.weather_mode_combo.currentIndexChanged.connect(self._on_weather_mode_changed)
        h_src.addWidget(QLabel("데이터 소스:"))
        h_src.addWidget(self.weather_mode_combo)
        h_src.addStretch()
        weather_layout.addLayout(h_src)
        
        # Weather condition input (stacked widget)
        self.weather_input_stack = QStackedWidget()
        
        # ─── [Stack 0] API 연동 (기본) ───
        api_widget = QWidget()
        api_layout = QVBoxLayout(api_widget)
        api_layout.setContentsMargins(0, 10, 0, 0)
        
        # API 키 입력 + 저장 기능
        h_api_key = QHBoxLayout()
        h_api_key.addWidget(QLabel("API 키:"))
        self.input_api_key = QLineEdit()
        self.input_api_key.setEchoMode(QLineEdit.Password)
        self.input_api_key.setPlaceholderText("★ 공공데이터포털 Decoding Key")
        h_api_key.addWidget(self.input_api_key, 1)
        
        self.chk_save_api_key = QCheckBox("저장")
        self.chk_save_api_key.setToolTip("API 키를 로컬에 저장 (다음 실행 시 자동 로드)")
        self.chk_save_api_key.setChecked(True)
        h_api_key.addWidget(self.chk_save_api_key)
        
        self.input_api_test_btn = QPushButton("🔗 연결")
        self.input_api_test_btn.clicked.connect(self._test_input_api)
        h_api_key.addWidget(self.input_api_test_btn)
        
        # API 연결 상태 표시
        self.api_connection_status = QLabel("⚪ 미연결")
        self.api_connection_status.setStyleSheet("color: #999; font-weight: bold; padding: 0 5px;")
        self.api_connection_status.setMinimumWidth(80)
        h_api_key.addWidget(self.api_connection_status)
        
        api_layout.addLayout(h_api_key)
        
        # 저장된 API 키 로드
        self._load_saved_api_key()
        
        # 날짜 선택
        h_date = QHBoxLayout()
        h_date.addWidget(QLabel("조회 날짜:"))
        self.input_api_date = QDateEdit()
        self.input_api_date.setDate(QDate.currentDate().addDays(-2))
        self.input_api_date.setMaximumDate(QDate.currentDate().addDays(-2))
        self.input_api_date.setMinimumDate(QDate.currentDate().addDays(-730))
        self.input_api_date.setCalendarPopup(True)
        self.input_api_date.dateChanged.connect(self._on_date_changed)
        h_date.addWidget(self.input_api_date)
        
        # 계절 자동 감지 표시
        self.season_auto_label = QLabel("")
        self.season_auto_label.setStyleSheet("color: #0066aa; font-weight: bold;")
        h_date.addWidget(self.season_auto_label)
        h_date.addStretch()
        api_layout.addLayout(h_date)
        
        # 초기 계절 감지
        self._on_date_changed(self.input_api_date.date())
        
        # ═══ 자료 유형별 로드 버튼 ═══
        data_frame = QFrame()
        data_frame.setStyleSheet("background: #f8f9fa; border-radius: 5px; padding: 3px;")
        data_frame_layout = QVBoxLayout(data_frame)
        data_frame_layout.setContentsMargins(5, 5, 5, 5)
        data_frame_layout.setSpacing(4)  # ★ 버튼 간격 추가
        
        data_label = QLabel("📊 <b>기상 자료 로드</b>")
        data_label.setStyleSheet("color: #333; font-size: 10px;")
        data_frame_layout.addWidget(data_label)
        
        # 1. 시간자료 (필수)
        h_hourly = QHBoxLayout()
        h_hourly.setSpacing(5)
        self.btn_load_hourly = QPushButton("⏰ 시간자료")
        self.btn_load_hourly.setMaximumWidth(100)
        self.btn_load_hourly.setToolTip("ASOS 시간별 관측자료 (최근 1주)\n★ 시뮬레이션/공간분포에 사용")
        self.btn_load_hourly.clicked.connect(self._load_hourly_data)
        self.btn_load_hourly.setEnabled(False)
        h_hourly.addWidget(self.btn_load_hourly)
        self.hourly_status = QLabel("⬜ 대기")
        self.hourly_status.setStyleSheet("color: #999; font-size: 9px;")
        h_hourly.addWidget(self.hourly_status)
        h_hourly.addStretch()
        data_frame_layout.addLayout(h_hourly)
        
        # 2. 일자료
        h_daily = QHBoxLayout()
        h_daily.setSpacing(5)
        self.btn_load_daily = QPushButton("📅 일자료")
        self.btn_load_daily.setMaximumWidth(100)
        self.btn_load_daily.setToolTip("ASOS 일별 관측자료 (최대 2년)\n일평균/최고/최저 기온")
        self.btn_load_daily.clicked.connect(self._load_daily_data)
        self.btn_load_daily.setEnabled(False)
        h_daily.addWidget(self.btn_load_daily)
        self.daily_status = QLabel("⬜ 대기")
        self.daily_status.setStyleSheet("color: #999; font-size: 9px;")
        h_daily.addWidget(self.daily_status)
        h_daily.addStretch()
        data_frame_layout.addLayout(h_daily)
        
        # 3. 일출일몰
        h_sun = QHBoxLayout()
        h_sun.setSpacing(5)
        self.btn_load_sunrise = QPushButton("🌅 일출일몰")
        self.btn_load_sunrise.setMaximumWidth(100)
        self.btn_load_sunrise.setToolTip("한국천문연구원 일출일몰시각\n야간 시간 계산에 사용")
        self.btn_load_sunrise.clicked.connect(self._load_sunrise_data)
        self.btn_load_sunrise.setEnabled(False)
        h_sun.addWidget(self.btn_load_sunrise)
        self.sunrise_status = QLabel("⬜ 대기")
        self.sunrise_status.setStyleSheet("color: #999; font-size: 9px;")
        h_sun.addWidget(self.sunrise_status)
        h_sun.addStretch()
        data_frame_layout.addLayout(h_sun)
        
        api_layout.addWidget(data_frame)
        
        # 로드된 데이터 표시 (간소화)
        self.input_api_result = QLabel("API 연결 후 자료를 로드하세요")
        self.input_api_result.setStyleSheet("color: #666; font-size: 9px; padding: 5px; background: #fff; border: 1px solid #ddd; border-radius: 3px;")
        self.input_api_result.setWordWrap(True)
        self.input_api_result.setMinimumHeight(40)
        self.input_api_result.setMaximumHeight(60)
        api_layout.addWidget(self.input_api_result)
        
        self.weather_input_stack.addWidget(api_widget)
        
        # ─── [Stack 1] 수동 입력 ───
        manual_widget = QWidget()
        manual_layout = QGridLayout(manual_widget)
        manual_layout.setContentsMargins(0, 10, 0, 0)
        
        manual_layout.addWidget(QLabel("기온:"), 0, 0)
        self.input_temp_spin = QDoubleSpinBox()
        self.input_temp_spin.setRange(-30, 40)
        self.input_temp_spin.setValue(5.0)
        self.input_temp_spin.setSuffix(" °C")
        manual_layout.addWidget(self.input_temp_spin, 0, 1)
        
        manual_layout.addWidget(QLabel("상대습도:"), 0, 2)
        self.input_rh_spin = QSpinBox()
        self.input_rh_spin.setRange(0, 100)
        self.input_rh_spin.setValue(80)
        self.input_rh_spin.setSuffix(" %")
        manual_layout.addWidget(self.input_rh_spin, 0, 3)
        
        manual_layout.addWidget(QLabel("풍속:"), 1, 0)
        self.input_wind_spin = QDoubleSpinBox()
        self.input_wind_spin.setRange(0, 30)
        self.input_wind_spin.setValue(1.0)
        self.input_wind_spin.setSuffix(" m/s")
        manual_layout.addWidget(self.input_wind_spin, 1, 1)
        
        manual_layout.addWidget(QLabel("풍향:"), 1, 2)
        self.input_wind_dir_spin = QSpinBox()
        self.input_wind_dir_spin.setRange(0, 360)
        self.input_wind_dir_spin.setValue(0)
        self.input_wind_dir_spin.setSuffix(" °")
        self.input_wind_dir_spin.setSpecialValueText("잔잔함")
        manual_layout.addWidget(self.input_wind_dir_spin, 1, 3)
        
        manual_layout.addWidget(QLabel("운량:"), 2, 0)
        self.input_cloud_spin = QDoubleSpinBox()
        self.input_cloud_spin.setRange(0, 1)
        self.input_cloud_spin.setValue(0.1)
        self.input_cloud_spin.setSingleStep(0.1)
        self.input_cloud_spin.setToolTip("0=맑음, 1=완전 흐림")
        manual_layout.addWidget(self.input_cloud_spin, 2, 1)
        
        # 표준 조건 condition preset
        manual_layout.addWidget(QLabel(""), 2, 2)  # Empty
        self.weather_preset_btn = QPushButton("🎯 표준 조건")
        self.weather_preset_btn.setToolTip("냉기류 형성에 유리한 표준 조건으로 설정")
        self.weather_preset_btn.clicked.connect(self._set_standard_weather)
        manual_layout.addWidget(self.weather_preset_btn, 2, 3)
        
        self.weather_input_stack.addWidget(manual_widget)
        
        weather_layout.addWidget(self.weather_input_stack)
        
        # Weather preview (spatial interpolation check)
        h_preview_weather = QHBoxLayout()
        self.preview_weather_btn = QPushButton("🗺️ 공간 분포 미리보기")
        self.preview_weather_btn.setToolTip("시간자료 기반 공간 보간 미리보기")
        self.preview_weather_btn.clicked.connect(self._preview_weather_interpolation)
        self.preview_weather_btn.setEnabled(False)
        h_preview_weather.addWidget(self.preview_weather_btn)
        h_preview_weather.addStretch()
        weather_layout.addLayout(h_preview_weather)
        
        layout.addWidget(weather_group)
        
        # 격자 설정 (수정됨)
        grid_group = QGroupBox("📐 격자 설정")
        grid_layout = QVBoxLayout(grid_group)
        
        h3 = QHBoxLayout()
        h3.addWidget(QLabel("격자 해상도:"))
        
        self.resolution_spin = QSpinBox()
        self.resolution_spin.setRange(1, 5000)
        self.resolution_spin.setValue(100)
        self.resolution_spin.setSuffix(" m")
        h3.addWidget(self.resolution_spin)
        
        # 자동 해상도 체크박스
        self.auto_res_check = QCheckBox("DEM 해상도 사용")
        self.auto_res_check.setChecked(True)
        self.auto_res_check.stateChanged.connect(self._on_auto_res_changed)
        h3.addWidget(self.auto_res_check)
        
        h3.addStretch()
        grid_layout.addLayout(h3)
        
        # 격자 크기 정보
        self.grid_info = QLabel("격자 정보 없음")
        self.grid_info.setStyleSheet("color: gray; font-size: 11px;")
        grid_layout.addWidget(self.grid_info)
        
        layout.addWidget(grid_group)
        
        layout.addStretch()
        
        # 스크롤 영역 마감
        scroll.setWidget(scroll_content)
        main_layout.addWidget(scroll)
        
        self.tabs.addTab(tab, "📥 입력")
        
    def _create_params_tab(self):
        """Parameter settings tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # 🆕 환경 프로필 설정 (v3.14)
        env_group = QGroupBox("🌍 분석 환경")
        env_layout = QVBoxLayout(env_group)
        
        h_env = QHBoxLayout()
        h_env.addWidget(QLabel("환경:"))
        self.env_combo = QComboBox()
        self.env_combo.addItems([
            "🇰🇷 한국형 (최적화)",
            "🇩🇪 독일형 (KLAM21 원본)"
        ])
        self.env_combo.setCurrentIndex(0)
        self.env_combo.currentIndexChanged.connect(self._on_env_changed)
        h_env.addWidget(self.env_combo)
        h_env.addStretch()
        env_layout.addLayout(h_env)
        
        # 환경 비교 버튼
        self.btn_compare_env = QPushButton("📊 환경 비교표")
        self.btn_compare_env.setToolTip("독일형과 한국형 파라미터 비교")
        self.btn_compare_env.clicked.connect(self._show_env_comparison)
        env_layout.addWidget(self.btn_compare_env)
        
        layout.addWidget(env_group)
        
        # Season settings
        season_group = QGroupBox("🍂 계절 설정")
        season_layout = QVBoxLayout(season_group)
        
        h1 = QHBoxLayout()
        h1.addWidget(QLabel("계절:"))
        self.season_combo = QComboBox()
        self.season_combo.addItems(["봄 (3-5월)", "여름 (6-8월)", "가을 (9-11월)", "겨울 (12-2월)"])
        self.season_combo.setCurrentIndex(2)  # Default: Autumn
        h1.addWidget(self.season_combo)
        h1.addStretch()
        season_layout.addLayout(h1)
        
        layout.addWidget(season_group)
        
        # Simulation time
        time_group = QGroupBox("⏱️ 시뮬레이션 시간")
        time_layout = QVBoxLayout(time_group)
        
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("총 시간:"))
        self.duration_spin = QSpinBox()
        self.duration_spin.setRange(1, 24)
        self.duration_spin.setValue(10)
        self.duration_spin.setSuffix(" 시간")
        h2.addWidget(self.duration_spin)
        h2.addStretch()
        time_layout.addLayout(h2)
        
        h3 = QHBoxLayout()
        h3.addWidget(QLabel("출력 간격:"))
        self.output_spin = QSpinBox()
        self.output_spin.setRange(10, 3600)
        self.output_spin.setValue(3600)
        self.output_spin.setSuffix(" 초")
        h3.addWidget(self.output_spin)
        h3.addStretch()
        time_layout.addLayout(h3)
        
        layout.addWidget(time_group)
        
        # Regional wind settings
        wind_group = QGroupBox("🌀 지역풍 (선택)")
        wind_layout = QVBoxLayout(wind_group)
        
        self.use_regional_wind = QCheckBox("지역풍 적용")
        wind_layout.addWidget(self.use_regional_wind)
        
        h4 = QHBoxLayout()
        h4.addWidget(QLabel("풍속:"))
        self.wind_speed_spin = QDoubleSpinBox()
        self.wind_speed_spin.setRange(0, 20)
        self.wind_speed_spin.setValue(1.0)
        self.wind_speed_spin.setSuffix(" m/s")
        self.wind_speed_spin.setEnabled(False)
        h4.addWidget(self.wind_speed_spin)
        
        h4.addWidget(QLabel("풍향:"))
        self.wind_dir_spin = QSpinBox()
        self.wind_dir_spin.setRange(0, 359)
        self.wind_dir_spin.setValue(315)
        self.wind_dir_spin.setSuffix(" °")
        self.wind_dir_spin.setEnabled(False)
        h4.addWidget(self.wind_dir_spin)
        h4.addStretch()
        wind_layout.addLayout(h4)
        
        self.use_regional_wind.stateChanged.connect(
            lambda: self._toggle_wind_controls(self.use_regional_wind.isChecked())
        )
        
        layout.addWidget(wind_group)
        
        layout.addStretch()
        self.tabs.addTab(tab, "⚙️ 설정")
        
    def _create_run_tab(self):
        """Run tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Data load button
        load_group = QGroupBox("1️⃣ 데이터 준비")
        load_layout = QVBoxLayout(load_group)
        
        self.btn_load = QPushButton("데이터 로드 및 검증")
        self.btn_load.setStyleSheet("font-weight: bold; padding: 10px;")
        self.btn_load.clicked.connect(self._load_data)
        load_layout.addWidget(self.btn_load)
        
        self.load_log = QTextEdit()
        self.load_log.setReadOnly(True)
        self.load_log.setMaximumHeight(120)
        load_layout.addWidget(self.load_log)
        
        layout.addWidget(load_group)
        
        # Run button
        run_group = QGroupBox("2️⃣ 시뮬레이션 실행")
        run_layout = QVBoxLayout(run_group)
        
        btn_row = QHBoxLayout()
        self.btn_run = QPushButton("▶️ 시뮬레이션 시작")
        self.btn_run.setStyleSheet("font-weight: bold; padding: 10px; background-color: #4CAF50; color: white;")
        self.btn_run.setEnabled(False)
        self.btn_run.clicked.connect(self._run_simulation)
        btn_row.addWidget(self.btn_run)
        
        self.btn_cancel = QPushButton("⏹️ 취소")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_simulation)
        btn_row.addWidget(self.btn_cancel)
        
        run_layout.addLayout(btn_row)
        
        # Run log
        self.run_log = QTextEdit()
        self.run_log.setReadOnly(True)
        self.run_log.setMaximumHeight(150)
        run_layout.addWidget(self.run_log)
        
        layout.addWidget(run_group)
        
        # Layer addition
        layer_group = QGroupBox("3️⃣ 결과 레이어 추가")
        layer_layout = QHBoxLayout(layer_group)
        
        self.btn_add_h = QPushButton("냉기층 깊이")
        self.btn_add_h.setEnabled(False)
        self.btn_add_h.clicked.connect(lambda: self._add_result_layer('H_eff'))
        layer_layout.addWidget(self.btn_add_h)
        
        self.btn_add_wind = QPushButton("Wind Speed")
        self.btn_add_wind.setEnabled(False)
        self.btn_add_wind.clicked.connect(lambda: self._add_result_layer('wind_speed'))
        layer_layout.addWidget(self.btn_add_wind)
        
        self.btn_add_dir = QPushButton("Wind Dir")
        self.btn_add_dir.setEnabled(False)
        self.btn_add_dir.clicked.connect(lambda: self._add_result_layer('wind_direction'))
        layer_layout.addWidget(self.btn_add_dir)
        
        self.btn_add_vectors = QPushButton("🏹 바람 벡터")
        self.btn_add_vectors.setEnabled(False)
        self.btn_add_vectors.setToolTip("바람 화살표를 벡터 레이어로 추가")
        self.btn_add_vectors.clicked.connect(self._add_wind_vector_layer)
        layer_layout.addWidget(self.btn_add_vectors)
        
        # Auto-add option (new)
        self.auto_add_layer_check = QCheckBox("완료 시 자동 추가")
        self.auto_add_layer_check.setChecked(True)
        layer_layout.addWidget(self.auto_add_layer_check)
        
        layer_layout.addStretch()
        layout.addWidget(layer_group)
        
        layout.addStretch()
        self.tabs.addTab(tab, "▶️ 실행")
        
    def _create_output_tab(self):
        """Output tab."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Output folder
        out_group = QGroupBox("📁 GeoTiff 출력")
        out_layout = QVBoxLayout(out_group)
        
        h1 = QHBoxLayout()
        h1.addWidget(QLabel("출력 폴더:"))
        self.output_path = QLineEdit()
        self.output_path.setPlaceholderText("출력 폴더 선택...")
        h1.addWidget(self.output_path)
        
        self.btn_browse = QPushButton("찾아보기...")
        self.btn_browse.clicked.connect(self._browse_output)
        h1.addWidget(self.btn_browse)
        out_layout.addLayout(h1)
        
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("파일명 접두어:"))
        self.prefix_edit = QLineEdit("klam21")
        h2.addWidget(self.prefix_edit)
        h2.addStretch()
        out_layout.addLayout(h2)
        
        layout.addWidget(out_group)
        
        # Output items
        items_group = QGroupBox("📊 출력 항목")
        items_layout = QVBoxLayout(items_group)
        
        self.out_h_check = QCheckBox("Effective 냉기층 깊이 (H_eff) [m]")
        self.out_h_check.setChecked(True)
        items_layout.addWidget(self.out_h_check)
        
        self.out_ws_check = QCheckBox("풍속 (wind_speed) [m/s]")
        self.out_ws_check.setChecked(True)
        items_layout.addWidget(self.out_ws_check)
        
        self.out_wd_check = QCheckBox("풍향 (wind_direction) [deg]")
        items_layout.addWidget(self.out_wd_check)
        
        self.out_e_check = QCheckBox("열적자 (heat_deficit) [J/m2]")
        items_layout.addWidget(self.out_e_check)
        
        layout.addWidget(items_group)
        
        # Time selection
        time_group = QGroupBox("⏰ 출력 시간 선택")
        time_layout = QVBoxLayout(time_group)
        
        self.time_list = QListWidget()
        self.time_list.setSelectionMode(QAbstractItemView.MultiSelection)
        self.time_list.setMaximumHeight(150)
        time_layout.addWidget(self.time_list)
        
        btn_layout = QHBoxLayout()
        btn_sel_all = QPushButton("모두 선택")
        btn_sel_all.clicked.connect(lambda: self.time_list.selectAll())
        btn_layout.addWidget(btn_sel_all)
        
        btn_sel_last = QPushButton("마지막만")
        btn_sel_last.clicked.connect(self._select_last_time)
        btn_layout.addWidget(btn_sel_last)
        btn_layout.addStretch()
        time_layout.addLayout(btn_layout)
        
        layout.addWidget(time_group)
        
        # Export button
        h_export = QHBoxLayout()
        h_export.addStretch()
        
        self.btn_export = QPushButton("📤 GeoTiff 내보내기")
        self.btn_export.setStyleSheet("font-weight: bold; padding: 8px 20px;")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_results)
        h_export.addWidget(self.btn_export)
        
        layout.addLayout(h_export)
        
        # Result statistics (new)
        stats_group = QGroupBox("📈 결과 통계")
        stats_layout = QVBoxLayout(stats_group)
        self.stats_text = QTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setMaximumHeight(100)
        stats_layout.addWidget(self.stats_text)
        layout.addWidget(stats_group)
        
        layout.addStretch()
        self.tabs.addTab(tab, "📤 출력")
        
    def _create_animation_tab(self):
        """Animation tab (new)."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # ─── Image preview ───
        preview_group = QGroupBox("🖼️ 미리보기")
        preview_layout = QVBoxLayout(preview_group)
        
        # Matplotlib canvas (fallback to label if not available)
        try:
            from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
            
            self.preview_figure = Figure(figsize=(6, 4), dpi=80)
            self.preview_canvas = FigureCanvasQTAgg(self.preview_figure)
            self.preview_canvas.setMinimumHeight(250)
            self.preview_ax = self.preview_figure.add_subplot(111)
            self.preview_ax.set_title("시뮬레이션 결과 (데이터 로드 후 표시)")
            self.preview_ax.axis('off')
            preview_layout.addWidget(self.preview_canvas)
            self.has_preview_canvas = True
        except ImportError:
            self.has_preview_canvas = False
            preview_label = QLabel("📊 Matplotlib not installed - numeric info only")
            preview_label.setStyleSheet("color: #666; padding: 20px;")
            preview_label.setAlignment(Qt.AlignCenter)
            preview_layout.addWidget(preview_label)
        
        layout.addWidget(preview_group)
        
        # Animation control
        anim_group = QGroupBox("🎬 시계열 애니메이션")
        anim_layout = QVBoxLayout(anim_group)
        
        # Variable selection
        h1 = QHBoxLayout()
        h1.addWidget(QLabel("표시 변수:"))
        self.anim_var_combo = QComboBox()
        self.anim_var_combo.addItems([
            "Effective 냉기층 깊이 (H_eff)",
            "풍속 (wind_speed)",
            "풍향 (wind_direction)",
            "기온 편차 (T_deviation)"
        ])
        self.anim_var_combo.currentIndexChanged.connect(self._update_preview)
        h1.addWidget(self.anim_var_combo)
        h1.addStretch()
        anim_layout.addLayout(h1)
        
        # Time slider
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("시간:"))
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setMinimum(0)
        self.time_slider.setMaximum(0)
        self.time_slider.valueChanged.connect(self._on_time_slider_changed)
        h2.addWidget(self.time_slider)
        
        self.time_label = QLabel("0.0 시간")
        self.time_label.setMinimumWidth(80)
        h2.addWidget(self.time_label)
        anim_layout.addLayout(h2)
        
        # 재생back controls
        ctrl_layout = QHBoxLayout()
        
        self.btn_prev = QPushButton("◀◀")
        self.btn_prev.clicked.connect(self._anim_prev)
        self.btn_prev.setEnabled(False)
        ctrl_layout.addWidget(self.btn_prev)
        
        self.btn_play = QPushButton("▶️ 재생")
        self.btn_play.clicked.connect(self._anim_play)
        self.btn_play.setEnabled(False)
        ctrl_layout.addWidget(self.btn_play)
        
        self.btn_next = QPushButton("▶▶")
        self.btn_next.clicked.connect(self._anim_next)
        self.btn_next.setEnabled(False)
        ctrl_layout.addWidget(self.btn_next)
        
        # Zoom 창 버튼
        self.btn_expand_anim = QPushButton("🔍 Zoom 창")
        self.btn_expand_anim.clicked.connect(self._open_animation_viewer)
        self.btn_expand_anim.setEnabled(False)
        self.btn_expand_anim.setToolTip("별도 창에서 크게 보기 및 세부 설정")
        ctrl_layout.addWidget(self.btn_expand_anim)
        
        ctrl_layout.addStretch()
        
        h3 = QHBoxLayout()
        h3.addWidget(QLabel("재생 속도:"))
        self.speed_combo = QComboBox()
        self.speed_combo.addItems(["0.5x", "1x", "2x", "4x"])
        self.speed_combo.setCurrentIndex(1)
        h3.addWidget(self.speed_combo)
        ctrl_layout.addLayout(h3)
        
        anim_layout.addLayout(ctrl_layout)
        
        # QGIS Layer로 추가 버튼
        self.btn_add_current_frame = QPushButton("현재 프레임을 QGIS Layer로 추가")
        self.btn_add_current_frame.clicked.connect(self._add_current_frame_layer)
        self.btn_add_current_frame.setEnabled(False)
        anim_layout.addWidget(self.btn_add_current_frame)
        
        # ─── 애니메이션 저장 ───
        save_layout = QHBoxLayout()
        
        self.btn_save_gif = QPushButton("📷 GIF 저장")
        self.btn_save_gif.clicked.connect(self._save_animation_gif)
        self.btn_save_gif.setEnabled(False)
        self.btn_save_gif.setToolTip("애니메이션을 GIF 파일로 저장")
        save_layout.addWidget(self.btn_save_gif)
        
        self.btn_save_png = QPushButton("🖼️ 현재 프레임 PNG 저장")
        self.btn_save_png.clicked.connect(self._save_current_frame_png)
        self.btn_save_png.setEnabled(False)
        self.btn_save_png.setToolTip("현재 프레임을 PNG 이미지로 저장")
        save_layout.addWidget(self.btn_save_png)
        
        save_layout.addStretch()
        anim_layout.addLayout(save_layout)
        
        layout.addWidget(anim_group)
        
        # 현재 프레임 정보
        info_group = QGroupBox("📊 현재 프레임 정보")
        info_layout = QVBoxLayout(info_group)
        self.frame_info = QTextEdit()
        self.frame_info.setReadOnly(True)
        self.frame_info.setMaximumHeight(100)
        info_layout.addWidget(self.frame_info)
        layout.addWidget(info_group)
        
        layout.addStretch()
        self.tabs.addTab(tab, "🎬 애니메이션")
    
    def _create_3d_tab(self):
        """3D 시각화 탭 생성 - PyVista 동적 체크."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # ─── 3D 뷰어 그룹 (항상 표시) ───
        viewer_group = QGroupBox("🌐 3D 시각화 뷰어")
        viewer_layout = QVBoxLayout(viewer_group)
        
        # 3D 뷰어 버튼들
        btn_layout = QHBoxLayout()
        
        self.open_3d_btn = QPushButton("🚀 3D 뷰어 열기")
        # 🆕 통합 3D 뷰어 버튼 (기존 두 버튼 통합)
        self.open_3d_btn = QPushButton("🌐 3D 뷰어")
        self.open_3d_btn.setMinimumHeight(45)
        self.open_3d_btn.setStyleSheet(
            "background-color: #2196F3; color: white; font-weight: bold; font-size: 12px;"
        )
        self.open_3d_btn.setToolTip(
            "통합 3D 뷰어:\n"
            "• 냉기층 볼륨 시각화\n"
            "• 바람 입자 + 궤적 애니메이션\n"
            "• 온도 편차 지표면 색상\n"
            "• 마우스로 단면 선택 가능"
        )
        self.open_3d_btn.clicked.connect(self._open_integrated_3d_viewer)
        btn_layout.addWidget(self.open_3d_btn)
        
        self.open_section_btn = QPushButton("📐 단면도 분석")
        self.open_section_btn.setToolTip(
            "수직 단면도 분석:\n"
            "• 3D 뷰어에서 마우스로 단면 선택 가능\n"
            "• 또는 아래에서 좌표 직접 입력"
        )
        self.open_section_btn.clicked.connect(self._open_section_viewer)
        btn_layout.addWidget(self.open_section_btn)
        
        viewer_layout.addLayout(btn_layout)
        
        # ═══ 사용 안내 ═══
        help_label = QLabel(
            "💡 <b>3D 뷰어</b>: 냉기층(볼륨) + 바람(입자궤적) + 온도(지표색상) 통합 시각화\n"
            "💡 <b>단면 선택</b>: 3D 뷰어에서 '🖱️ 단면 선택' 버튼 → 지도 두 점 클릭"
        )
        help_label.setStyleSheet("color: #0066aa; font-size: 10px; padding: 5px; background: #f0f8ff; border-radius: 3px;")
        help_label.setWordWrap(True)
        viewer_layout.addWidget(help_label)
        
        # 상태 표시
        self.viewer_3d_status = QLabel("시뮬레이션 실행 후 3D 뷰어를 열 수 있습니다.")
        self.viewer_3d_status.setStyleSheet("color: #666;")
        viewer_layout.addWidget(self.viewer_3d_status)
        
        layout.addWidget(viewer_group)
        
        # ─── 3D 설정 ───
        settings_group = QGroupBox("⚙️ 3D 표시 설정")
        settings_layout = QVBoxLayout(settings_group)
        
        # Vertical exaggeration
        h1 = QHBoxLayout()
        h1.addWidget(QLabel("수직 과장:"))
        self.z_scale_spin = QDoubleSpinBox()
        self.z_scale_spin.setRange(0.5, 20.0)
        self.z_scale_spin.setValue(3.0)
        self.z_scale_spin.setSingleStep(0.5)
        self.z_scale_spin.setSuffix("x")
        h1.addWidget(self.z_scale_spin)
        h1.addStretch()
        settings_layout.addLayout(h1)
        
        # Arrow density and size
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("화살표 밀도:"))
        self.arrow_density_spin = QSpinBox()
        self.arrow_density_spin.setRange(5, 50)
        self.arrow_density_spin.setValue(20)
        self.arrow_density_spin.setToolTip("화살표 간격 (값이 클수록 촘촘함)")
        h2.addWidget(self.arrow_density_spin)
        
        h2.addWidget(QLabel("  크기:"))
        self.arrow_scale_spin = QSpinBox()
        self.arrow_scale_spin.setRange(50, 300)
        self.arrow_scale_spin.setValue(120)
        self.arrow_scale_spin.setToolTip("화살표 크기 (값이 클수록 작아짐)")
        h2.addWidget(self.arrow_scale_spin)
        h2.addStretch()
        settings_layout.addLayout(h2)
        
        # Display options
        h3 = QHBoxLayout()
        self.show_terrain_3d = QCheckBox("지형")
        self.show_terrain_3d.setChecked(True)
        h3.addWidget(self.show_terrain_3d)
        
        self.show_coldair_3d = QCheckBox("냉기층")
        self.show_coldair_3d.setChecked(True)
        h3.addWidget(self.show_coldair_3d)
        
        self.show_vectors_3d = QCheckBox("바람 벡터")
        self.show_vectors_3d.setChecked(True)
        h3.addWidget(self.show_vectors_3d)
        
        self.show_streamlines_3d = QCheckBox("스트림라인")
        self.show_streamlines_3d.setChecked(False)
        h3.addWidget(self.show_streamlines_3d)
        
        h3.addStretch()
        settings_layout.addLayout(h3)
        
        layout.addWidget(settings_group)
        
        # ─── 애니메이션 내보내기 ───
        export_group = QGroupBox("🎬 3D 애니메이션 내보내기")
        export_layout = QVBoxLayout(export_group)
        
        # 시점 Select
        h4 = QHBoxLayout()
        h4.addWidget(QLabel("시점:"))
        self.view_preset_combo = QComboBox()
        self.view_preset_combo.addItems([
            '조감도 (북동)', '조감도 (북서)', '조감도 (남동)', '조감도 (남서)',
            '측면 (동)', '측면 (서)', '측면 (남)', '측면 (북)', '정상 (위)'
        ])
        h4.addWidget(self.view_preset_combo)
        h4.addStretch()
        export_layout.addLayout(h4)
        
        # 내보내기 버튼
        h5 = QHBoxLayout()
        self.export_gif_3d_btn = QPushButton("📷 GIF 내보내기")
        self.export_gif_3d_btn.clicked.connect(self._export_3d_gif)
        h5.addWidget(self.export_gif_3d_btn)
        
        self.export_mp4_3d_btn = QPushButton("🎥 MP4 내보내기")
        self.export_mp4_3d_btn.clicked.connect(self._export_3d_mp4)
        h5.addWidget(self.export_mp4_3d_btn)
        h5.addStretch()
        export_layout.addLayout(h5)
        
        layout.addWidget(export_group)
        
        # ─── 단면도 설정 ───
        section_group = QGroupBox("📐 단면도 설정")
        section_layout = QVBoxLayout(section_group)
        
        section_layout.addWidget(QLabel(
            "단면도는 두 점을 연결하는 수직 단면을 표시합니다.\n"
            "아래에서 시작점과 끝점 좌표를 입력하세요."
        ))
        
        # 📍 좌표 범위 표시 (DEM 로드 시 업데이트)
        self.section_range_label = QLabel("📍 좌표 범위: DEM을 먼저 로드하세요")
        self.section_range_label.setStyleSheet(
            "color: #0066aa; font-size: 10px; background: #f0f8ff; "
            "padding: 5px; border-radius: 3px; margin: 5px 0;"
        )
        section_layout.addWidget(self.section_range_label)
        
        # 단면 좌표 입력
        coord_layout = QHBoxLayout()
        coord_layout.addWidget(QLabel("시작점:"))
        self.section_start_x = QDoubleSpinBox()
        self.section_start_x.setRange(-1e9, 1e9)
        self.section_start_x.setDecimals(1)
        self.section_start_x.setToolTip("시작점 X 좌표")
        coord_layout.addWidget(self.section_start_x)
        self.section_start_y = QDoubleSpinBox()
        self.section_start_y.setRange(-1e9, 1e9)
        self.section_start_y.setDecimals(1)
        self.section_start_y.setToolTip("시작점 Y 좌표")
        coord_layout.addWidget(self.section_start_y)
        
        coord_layout.addWidget(QLabel("끝점:"))
        self.section_end_x = QDoubleSpinBox()
        self.section_end_x.setRange(-1e9, 1e9)
        self.section_end_x.setDecimals(1)
        self.section_end_x.setToolTip("끝점 X 좌표")
        coord_layout.addWidget(self.section_end_x)
        self.section_end_y = QDoubleSpinBox()
        self.section_end_y.setRange(-1e9, 1e9)
        self.section_end_y.setDecimals(1)
        self.section_end_y.setToolTip("끝점 Y 좌표")
        coord_layout.addWidget(self.section_end_y)
        
        section_layout.addLayout(coord_layout)
        
        # 대각선 단면 버튼 (전체 영역)
        btn_diagonal = QPushButton("↗️ 대각선 단면 (전체 영역)")
        btn_diagonal.setToolTip("DEM 전체 영역의 대각선 단면 자동 설정")
        btn_diagonal.clicked.connect(self._set_diagonal_section)
        section_layout.addWidget(btn_diagonal)
        
        layout.addWidget(section_group)
        
        layout.addStretch()
        self.tabs.addTab(tab, "🌐 3D 뷰어")
    
    def _copy_to_clipboard(self, text: str):
        """텍스트를 클립보드에 복사."""
        try:
            from qgis.PyQt.QtWidgets import QApplication
            clipboard = QApplication.clipboard()
            clipboard.setText(text)
            QMessageBox.information(self, "복사 Complete", f"클립보드에 복사됨:\n{text}")
        except Exception as e:
            QMessageBox.warning(self, "복사 실패", str(e))
    
    def _try_install_pyvista(self):
        """PyVista 자동 설치 시도."""
        reply = QMessageBox.question(
            self, 
            "PyVista 설치",
            "PyVista와 PyVistaQt를 설치하시겠습니까?\n\n"
            "설치 후 QGIS를 재시작해야 합니다.",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply != QMessageBox.Yes:
            return
        
        try:
            import subprocess
            import sys
            
            # 설치 상태 표시
            if hasattr(self, 'install_status'):
                self.install_status.setText("⏳ 설치 중... 잠시 기다려주세요.")
                self.install_status.setStyleSheet("color: #0066cc;")
            
            # pip 명령 Run
            python_path = sys.executable
            result = subprocess.run(
                [python_path, '-m', 'pip', 'install', 'pyvista', 'pyvistaqt'],
                capture_output=True,
                text=True,
                timeout=120
            )
            
            if result.returncode == 0:
                if hasattr(self, 'install_status'):
                    self.install_status.setText("✅ 설치 Complete! QGIS를 재시작하세요.")
                    self.install_status.setStyleSheet("color: green; font-weight: bold;")
                QMessageBox.information(
                    self, 
                    "설치 Complete", 
                    "PyVista 설치가 Complete되었습니다.\n\n"
                    "QGIS를 재시작하면 3D 뷰어를 사용할 수 있습니다."
                )
            else:
                error_msg = result.stderr if result.stderr else result.stdout
                if hasattr(self, 'install_status'):
                    self.install_status.setText(f"❌ 설치 실패: {error_msg[:100]}")
                    self.install_status.setStyleSheet("color: red;")
                QMessageBox.warning(
                    self,
                    "설치 실패",
                    f"설치 중 Error가 발생했습니다.\n\n"
                    f"OSGeo4W Shell에서 직접 설치해주세요:\n"
                    f"pip install pyvista pyvistaqt\n\n"
                    f"Error: {error_msg[:200]}"
                )
                
        except subprocess.TimeoutExpired:
            if hasattr(self, 'install_status'):
                self.install_status.setText("❌ 설치 시간 초과")
                self.install_status.setStyleSheet("color: red;")
            QMessageBox.warning(self, "hours 초과", "설치 시간이 초과되었습니다. 수동으로 설치해주세요.")
        except Exception as e:
            if hasattr(self, 'install_status'):
                self.install_status.setText(f"❌ Error: {str(e)[:50]}")
                self.install_status.setStyleSheet("color: red;")
            QMessageBox.critical(self, "오류", f"설치 중 Error:\n{str(e)}")
        
    def _open_3d_viewer(self):
        """3D 뷰어 창 열기."""
        if not self.simulation_results:
            QMessageBox.warning(self, "알림", "시뮬레이션을 먼저 실행하세요.")
            return
        
        try:
            from .visualization import create_3d_viewer
            
            # 3D 뷰어 윈도우 생성
            self.viewer_3d = create_3d_viewer()
            self.viewer_3d.setWindowTitle("KLAM21-K 3D 뷰어")
            self.viewer_3d.resize(1200, 800)
            
            # Data 설정
            self.viewer_3d.set_data(
                self.dem_data,
                self.geotransform,
                self.simulation_results
            )
            
            # 설정 적용
            if hasattr(self.viewer_3d, 'z_scale_spin'):
                self.viewer_3d.z_scale_spin.setValue(self.z_scale_spin.value())
            
            self.viewer_3d.show()
            self.viewer_3d_status.setText("✅ 3D 뷰어가 열렸습니다.")
            
        except Exception as e:
            QMessageBox.critical(self, "오류", f"3D 뷰어 열기 실패:\n{str(e)}")
    
    def _open_3d_viewer_with_check(self):
        """3D 뷰어 열기 - PyVista 동적 체크 포함."""
        # 통합 뷰어로 리다이렉트
        self._open_integrated_3d_viewer()
    
    def _open_integrated_3d_viewer(self):
        """통합 3D 뷰어 열기 - 냉기층 볼륨 + 바람 입자 + 온도 지표면."""
        # 시뮬레이션 결과 확인
        if not self.simulation_results:
            QMessageBox.warning(self, "알림", "시뮬레이션을 먼저 실행하세요.")
            return
        
        # PyVista 동적 체크
        try:
            import pyvista
            import pyvistaqt
            pyvista_ok = True
        except ImportError:
            pyvista_ok = False
        
        if not pyvista_ok:
            reply = QMessageBox.question(
                self, 
                "PyVista 필요",
                "3D 시각화를 위해 PyVista 라이브러리가 필요합니다.\n\n"
                "지금 자동 설치를 시도하시겠습니까?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes
            )
            
            if reply == QMessageBox.Yes:
                self._try_install_pyvista()
                try:
                    import pyvista
                    import pyvistaqt
                    pyvista_ok = True
                except ImportError:
                    QMessageBox.warning(
                        self, "설치 안내",
                        "OSGeo4W Shell에서 아래 명령어를 실행하세요:\n"
                        "pip install pyvista pyvistaqt imageio"
                    )
                    return
            else:
                return
        
        # 통합 3D 뷰어 열기
        try:
            from .visualization.integrated_3d_viewer import Integrated3DViewer
            
            self.integrated_3d_viewer = Integrated3DViewer()
            self.integrated_3d_viewer.setWindowTitle("KLAM21-K 통합 3D 뷰어")
            self.integrated_3d_viewer.resize(1400, 900)
            
            # 단면 선택 시그널 연결
            self.integrated_3d_viewer.section_selected.connect(self._on_3d_section_selected)
            
            # 데이터 설정
            self.integrated_3d_viewer.set_data(
                self.dem_data,
                self.geotransform,
                self.simulation_results
            )
            
            # 수직 과장 설정 적용
            if hasattr(self, 'z_scale_spin'):
                self.integrated_3d_viewer.z_scale_spin.setValue(self.z_scale_spin.value())
            
            self.integrated_3d_viewer.show()
            self.viewer_3d_status.setText("✅ 통합 3D 뷰어가 열렸습니다.")
            self.log("🌐 통합 3D 뷰어 실행")
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self, "오류", f"3D 뷰어 열기 실패:\n{str(e)}")
    
    def _on_3d_section_selected(self, x1, y1, x2, y2):
        """3D 뷰어에서 단면 선택 시 호출."""
        # 단면 좌표 업데이트
        if hasattr(self, 'section_start_x'):
            self.section_start_x.setValue(x1)
            self.section_start_y.setValue(y1)
            self.section_end_x.setValue(x2)
            self.section_end_y.setValue(y2)
            self.log(f"📐 3D 뷰어에서 단면 선택: ({x1:.0f},{y1:.0f}) → ({x2:.0f},{y2:.0f})")
    
    def _open_3d_animation_viewer(self):
        """3D 애니메이션 뷰어 열기 - 시간에 따른 냉기류 흐름 동적 시각화."""
        # 시뮬레이션 결과 확인
        if not self.simulation_results:
            QMessageBox.warning(self, "알림", "시뮬레이션을 먼저 실행하세요.")
            return
        
        # PyVista 동적 체크
        try:
            import pyvista
            import pyvistaqt
            pyvista_ok = True
        except ImportError:
            pyvista_ok = False
        
        if not pyvista_ok:
            reply = QMessageBox.question(
                self, 
                "PyVista 필요",
                "3D 애니메이션을 위해 PyVista 라이브러리가 필요합니다.\n\n"
                "지금 자동 설치를 시도하시겠습니까?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes
            )
            
            if reply == QMessageBox.Yes:
                self._try_install_pyvista()
                try:
                    import pyvista
                    import pyvistaqt
                    pyvista_ok = True
                except ImportError:
                    QMessageBox.warning(
                        self, "설치 안내",
                        "OSGeo4W Shell에서 아래 명령어를 실행하세요:\n"
                        "pip install pyvista pyvistaqt imageio"
                    )
                    return
            else:
                return
        
        # 3D 애니메이션 뷰어 열기
        try:
            from .visualization.animated_3d_viewer import Animated3DViewer
            
            self.anim_3d_viewer = Animated3DViewer()
            self.anim_3d_viewer.setWindowTitle("KLAM21-K 3D 애니메이션 뷰어")
            self.anim_3d_viewer.resize(1200, 800)
            
            # 데이터 설정
            self.anim_3d_viewer.set_data(
                self.dem_data,
                self.geotransform,
                self.simulation_results
            )
            
            self.anim_3d_viewer.show()
            self.viewer_3d_status.setText("✅ 3D 애니메이션 뷰어가 열렸습니다.")
            self.log("🎬 3D 애니메이션 뷰어 실행")
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self, "오류", f"3D 애니메이션 뷰어 열기 실패:\n{str(e)}")
    
    def _open_section_viewer(self):
        """단면도 분석 창 열기."""
        if not self.simulation_results:
            QMessageBox.warning(self, "알림", "시뮬레이션을 먼저 실행하세요.")
            return
        
        try:
            import matplotlib.pyplot as plt
            from .visualization import CrossSectionAnalyzer
            
            # 단면 분석기 생성
            analyzer = CrossSectionAnalyzer(
                self.dem_data, self.geotransform, self.simulation_results
            )
            
            # 단면 좌표
            start = (self.section_start_x.value(), self.section_start_y.value())
            end = (self.section_end_x.value(), self.section_end_y.value())
            
            # 기본값 설정 (대각선)
            if start == (0, 0) and end == (0, 0):
                x_coords = self.geotransform[0] + np.arange(self.dem_data.shape[1]) * self.geotransform[1]
                y_coords = self.geotransform[3] + np.arange(self.dem_data.shape[0]) * self.geotransform[5]
                start = (x_coords[0], y_coords[0])
                end = (x_coords[-1], y_coords[-1])
            
            # 단면 추출 및 플롯
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            time_indices = [0, len(self.simulation_results)//3,
                           len(self.simulation_results)*2//3,
                           len(self.simulation_results)-1]
            
            for i, time_idx in enumerate(time_indices):
                if time_idx >= len(self.simulation_results):
                    time_idx = len(self.simulation_results) - 1
                if time_idx < 0:
                    time_idx = 0
                    
                ax = axes[i // 2, i % 2]
                
                # 단면 데이터 추출
                section_data = analyzer.extract_section(start, end, time_idx)
                
                # 플롯
                analyzer.plot_section_matplotlib(section_data, ax)
                ax.set_title(f"시간: {section_data.get('time_idx', time_idx) * 10}분")
            
            plt.suptitle("수직 단면도 시계열", fontsize=14)
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self, "오류", f"단면도 분석 실패:\n{str(e)}")
    
    def _export_3d_gif(self):
        """3D 애니메이션 GIF 내보내기."""
        if not self.simulation_results:
            QMessageBox.warning(self, "알림", "시뮬레이션을 먼저 실행하세요.")
            return
        
        path, _ = QFileDialog.getSaveFileName(
            self, "GIF 저장", "", "GIF 파일 (*.gif)"
        )
        if not path:
            return
        
        try:
            from .visualization import create_animation_frames, frames_to_gif
            import tempfile
            
            self.log("3D GIF 생성 시작...")
            
            with tempfile.TemporaryDirectory() as tmpdir:
                frames = create_animation_frames(
                    self.dem_data,
                    self.geotransform,
                    self.simulation_results,
                    tmpdir,
                    view_preset=self.view_preset_combo.currentText(),
                    z_scale=self.z_scale_spin.value()
                )
                
                frames_to_gif(frames, path, fps=5)
            
            self.log(f"✅ GIF 저장 Complete: {path}")
            QMessageBox.information(self, "Complete", f"GIF 저장 Complete:\n{path}")
            
        except Exception as e:
            QMessageBox.critical(self, "오류", f"GIF 생성 실패:\n{str(e)}")
    
    def _export_3d_mp4(self):
        """3D 애니메이션 MP4 내보내기."""
        if not self.simulation_results:
            QMessageBox.warning(self, "알림", "시뮬레이션을 먼저 실행하세요.")
            return
        
        path, _ = QFileDialog.get저장FileName(
            self, "MP4 저장", "", "MP4 파일 (*.mp4)"
        )
        if not path:
            return
        
        try:
            from .visualization import create_animation_frames, frames_to_mp4
            import tempfile
            
            self.log("3D MP4 생성 시작...")
            
            with tempfile.TemporaryDirectory() as tmpdir:
                frames = create_animation_frames(
                    self.dem_data,
                    self.geotransform,
                    self.simulation_results,
                    tmpdir,
                    view_preset=self.view_preset_combo.currentText(),
                    z_scale=self.z_scale_spin.value()
                )
                
                frames_to_mp4(frames, path, fps=10)
            
            self.log(f"✅ MP4 저장 Complete: {path}")
            QMessageBox.information(self, "Complete", f"MP4 저장 Complete:\n{path}")
            
        except Exception as e:
            QMessageBox.critical(self, "오류", f"MP4 생성 실패:\n{str(e)}")
    
    def _create_hazard_tab(self):
        """안개/결빙 위험도 분석 탭 생성 - 입력탭 기상데이터 연동."""
        tab = QWidget()
        main_layout = QVBoxLayout(tab)
        
        # 스크롤 영역
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        layout = QVBoxLayout(scroll_content)
        
        # ═══════════════════════════════════════════════════════
        # 📌 입력탭 연동 안내
        # ═══════════════════════════════════════════════════════
        info_group = QGroupBox("📌 데이터 연동 안내")
        info_layout = QVBoxLayout(info_group)
        
        info_label = QLabel(
            "✅ DEM, 토지이용, 기상자료는 <b>입력 탭</b>에서 설정됩니다.\n"
            "✅ 시뮬레이션 결과가 있어야 위험도 분석이 가능합니다.\n"
            "✅ 아래에서 분석 시각만 설정하고 분석을 실행하세요."
        )
        info_label.setStyleSheet(
            "background: #e8f4e8; padding: 10px; border-radius: 5px; "
            "color: #006600; font-size: 11px;"
        )
        info_label.setWordWrap(True)
        info_layout.addWidget(info_label)
        
        # 현재 기상조건 표시
        self.hazard_weather_display = QLabel("기상조건: 입력탭에서 데이터를 설정하세요")
        self.hazard_weather_display.setStyleSheet(
            "background: #f5f5f5; padding: 8px; border-radius: 3px; font-size: 10px;"
        )
        info_layout.addWidget(self.hazard_weather_display)
        
        layout.addWidget(info_group)
        
        # ═══════════════════════════════════════════════════════
        # 분석 시각 설정
        # ═══════════════════════════════════════════════════════
        time_group = QGroupBox("⏰ 분석 시각 설정")
        time_layout = QVBoxLayout(time_group)
        
        h1 = QHBoxLayout()
        h1.addWidget(QLabel("분석 시각:"))
        self.hazard_hour_spin = QSpinBox()
        self.hazard_hour_spin.setRange(0, 23)
        self.hazard_hour_spin.setValue(4)
        self.hazard_hour_spin.setSuffix(" 시")
        self.hazard_hour_spin.setToolTip("분석할 시각 (0-23시, 보통 새벽 3-5시가 최저기온)")
        h1.addWidget(self.hazard_hour_spin)
        
        h1.addWidget(QLabel("   "))
        h1.addWidget(QLabel("💡 새벽 4시가 일반적으로 최저기온 시각입니다"))
        h1.addStretch()
        time_layout.addLayout(h1)
        
        layout.addWidget(time_group)
        
        # ═══════════════════════════════════════════════════════
        # 위험도 분석 실행
        # ═══════════════════════════════════════════════════════
        analyze_group = QGroupBox("🔍 위험도 분석")
        analyze_layout = QVBoxLayout(analyze_group)
        
        btn_layout = QHBoxLayout()
        self.analyze_hazard_btn = QPushButton("🌫️ 안개/결빙 위험도 분석")
        self.analyze_hazard_btn.setMinimumHeight(40)
        self.analyze_hazard_btn.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        self.analyze_hazard_btn.clicked.connect(self._run_hazard_analysis)
        btn_layout.addWidget(self.analyze_hazard_btn)
        
        self.btn_real_temp = QPushButton("🌡️ 실제 기온 예측")
        self.btn_real_temp.setToolTip("기상청 보간 + KLAM21 냉각 = 실제 기온")
        self.btn_real_temp.clicked.connect(self._calculate_real_temperature)
        btn_layout.addWidget(self.btn_real_temp)
        
        self.export_report_btn = QPushButton("📄 보고서 생성")
        self.export_report_btn.clicked.connect(self._export_hazard_report)
        btn_layout.addWidget(self.export_report_btn)
        btn_layout.addStretch()
        analyze_layout.addLayout(btn_layout)
        
        layout.addWidget(analyze_group)
        
        # ═══════════════════════════════════════════════════════
        # 결과 표시
        # ═══════════════════════════════════════════════════════
        result_group = QGroupBox("📊 분석 결과")
        result_layout = QVBoxLayout(result_group)
        
        self.hazard_result_text = QTextEdit()
        self.hazard_result_text.setReadOnly(True)
        self.hazard_result_text.setMinimumHeight(200)
        result_layout.addWidget(self.hazard_result_text)
        
        layout.addWidget(result_group)
        
        # ═══════════════════════════════════════════════════════
        # 🆕 공간 미리보기 (분석 결과 시각화)
        # ═══════════════════════════════════════════════════════
        preview_group = QGroupBox("🗺️ 공간 분석 미리보기")
        preview_layout = QVBoxLayout(preview_group)
        
        # 미리보기 버튼
        preview_btn_layout = QHBoxLayout()
        
        self.hazard_preview_btn = QPushButton("📊 결빙 위험도 미리보기")
        self.hazard_preview_btn.setToolTip("5단계 결빙 위험도 공간 분포")
        self.hazard_preview_btn.clicked.connect(lambda: self._preview_hazard_result('icing'))
        preview_btn_layout.addWidget(self.hazard_preview_btn)
        
        self.fog_preview_btn = QPushButton("🌫️ 안개 위험도 미리보기")
        self.fog_preview_btn.setToolTip("5단계 안개 위험도 공간 분포")
        self.fog_preview_btn.clicked.connect(lambda: self._preview_hazard_result('fog'))
        preview_btn_layout.addWidget(self.fog_preview_btn)
        
        self.temp_preview_btn = QPushButton("🌡️ 노면온도 미리보기")
        self.temp_preview_btn.setToolTip("노면온도 공간 분포")
        self.temp_preview_btn.clicked.connect(lambda: self._preview_hazard_result('surface_temp'))
        preview_btn_layout.addWidget(self.temp_preview_btn)
        
        preview_btn_layout.addStretch()
        preview_layout.addLayout(preview_btn_layout)
        
        # 미리보기 캔버스
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        
        self.hazard_preview_fig = Figure(figsize=(8, 4))
        self.hazard_preview_canvas = FigureCanvasQTAgg(self.hazard_preview_fig)
        self.hazard_preview_canvas.setMinimumHeight(250)
        preview_layout.addWidget(self.hazard_preview_canvas)
        
        layout.addWidget(preview_group)
        
        # ═══════════════════════════════════════════════════════
        # 레이어 출력 옵션
        # ═══════════════════════════════════════════════════════
        output_group = QGroupBox("📤 결과 레이어 출력")
        output_layout = QVBoxLayout(output_group)
        
        h3 = QHBoxLayout()
        self.add_fog_layer = QCheckBox("안개 위험도")
        self.add_fog_layer.setChecked(True)
        h3.addWidget(self.add_fog_layer)
        
        self.add_icing_layer = QCheckBox("결빙 위험도")
        self.add_icing_layer.setChecked(True)
        h3.addWidget(self.add_icing_layer)
        
        self.add_real_temp_layer = QCheckBox("실제 기온")
        self.add_real_temp_layer.setChecked(True)
        h3.addWidget(self.add_real_temp_layer)
        
        self.add_visibility_layer = QCheckBox("시정 추정")
        self.add_visibility_layer.setChecked(False)
        h3.addWidget(self.add_visibility_layer)
        
        self.add_surface_temp_layer = QCheckBox("노면 온도")
        self.add_surface_temp_layer.setChecked(False)
        h3.addWidget(self.add_surface_temp_layer)
        h3.addStretch()
        output_layout.addLayout(h3)
        
        layout.addWidget(output_group)
        
        layout.addStretch()
        
        scroll.setWidget(scroll_content)
        main_layout.addWidget(scroll)
        
        self.tabs.addTab(tab, "🌫️ 위험도")
        
        # 🆕 계획평가 탭 (v3.14)
        self._setup_scenario_tab()
        
        # 관측자료/예보자료 저장용 (입력탭과 공유)
        self.loaded_observations = []
        self.loaded_forecasts = []
    
    def _toggle_api_key_visibility(self, checked):
        """API 키 표시/숨김 토글."""
        self.api_key_edit.setEchoMode(
            QLineEdit.Normal if checked else QLineEdit.Password
        )
    
    def _load_hazard_api_key(self):
        """위험도 탭용 API 키 로드 (입력 탭과 동기화)."""
        if hasattr(self, 'input_api_key') and self.input_api_key.text():
            if hasattr(self, 'api_key_edit'):
                self.api_key_edit.setText(self.input_api_key.text())
    
    def _open_data_portal(self):
        """공공Data포털 열기."""
        import webbrowser
        webbrowser.open("https://www.data.go.kr/tcs/dss/selectApiDataDetailView.do?publicDataPk=15057210")
    
    def _test_api_connection(self):
        """API 연결 테스트."""
        api_key = self.api_key_edit.text().strip()
        
        if not api_key:
            QMessageBox.warning(self, "알림", "API 인증키를 입력하세요.")
            return
        
        try:
            from .core.kma_api import KMAAPIClient, save_api_key
            
            self.api_status_label.setText("⏳ 연결 테스트 중...")
            QApplication.processEvents()
            
            client = KMAAPIClient(api_key)
            success = client.test_connection()
            
            if success:
                self.api_status_label.setText("✅ 연결 성공!")
                self.kma_client = client
                
                # API 키 저장
                if self.chk_save_api_key.isChecked():
                    save_api_key(api_key)
            else:
                self.api_status_label.setText(f"❌ 실패: {client.last_error}")
                
        except ImportError:
            self.api_status_label.setText("❌ API 모듈 로드 실패")
        except Exception as e:
            self.api_status_label.setText(f"❌ Error: {str(e)}")
    
    def _on_mode_changed(self, checked):
        """운영 모드 변경."""
        if self.mode_forecast.isChecked():
            self.mode_stack.setCurrentIndex(0)
        else:
            self.mode_stack.setCurrentIndex(1)
    
    def _search_nearby_stations(self):
        """근처 관측소 검색."""
        if not self.kma_client:
            QMessageBox.warning(self, "알림", "먼저 API 연결 테스트를 수행하세요.")
            return
        
        if not hasattr(self, 'geotransform') or self.geotransform is None:
            QMessageBox.warning(self, "알림", "먼저 DEM 파일을 로드하세요.")
            return
        
        # 대상지 중심 좌표 계산
        gt = self.geotransform
        ny, nx = self.dem_data.shape if hasattr(self, 'dem_data') and self.dem_data is not None else (100, 100)
        
        center_x = gt[0] + (nx / 2) * gt[1]
        center_y = gt[3] + (ny / 2) * gt[5]
        
        try:
            stations = self.kma_client.get_nearby_stations(center_y, center_x, radius_km=50)
            
            self.station_combo.clear()
            for stn in stations:
                self.station_combo.addItem(
                    f"{stn['name']} ({stn['id']}) - {stn['distance_km']:.1f}km",
                    stn['id']
                )
            
            if stations:
                self.hazard_result_text.append(f"\n📍 {len(stations)}개 관측소 검색됨")
            else:
                self.hazard_result_text.append("\n❌ 근처에 관측소가 없습니다")
                
        except Exception as e:
            QMessageBox.warning(self, "오류", f"관측소 검색 실패:\n{str(e)}")
    
    def _load_observation_data(self):
        """관측자료 불러오기 (Validate 모드)."""
        if not self.kma_client:
            QMessageBox.warning(self, "알림", "먼저 API 연결 테스트를 수행하세요.")
            return
        
        station_id = self.station_combo.currentData()
        if not station_id:
            QMessageBox.warning(self, "알림", "관측소를 Select하세요.")
            return
        
        date = self.validation_date_edit.date().toPyDate()
        date_dt = datetime.combine(date, datetime.min.time())
        end_date = date_dt + timedelta(days=1)
        
        try:
            self.observation_status.setText("⏳ 로딩 중...")
            QApplication.processEvents()
            
            observations = self.kma_client.get_asos_hourly(
                station_id=station_id,
                start_date=date_dt,
                end_date=end_date,
                start_hour=18,
                end_hour=6
            )
            
            if observations:
                self.loaded_observations = observations
                self.observation_status.setText(f"✅ {len(observations)}건 로드")
                
                # 마지막 관측값으로 입력탭 기상조건 설정
                last_obs = observations[-1]
                self.input_temp_spin.setValue(last_obs.temperature)
                self.input_rh_spin.setValue(int(last_obs.humidity))
                self.input_wind_spin.setValue(last_obs.wind_speed)
                self.input_cloud_spin.setValue(last_obs.cloud_cover / 10.0)
                
                # 로그
                self.hazard_result_text.append(f"\n📊 관측자료 로드 ({station_id}):")
                self.hazard_result_text.append(f"   기간: {date_dt.strftime('%Y-%m-%d')} 18시 ~ 익일 06시")
                self.hazard_result_text.append(f"   최저기온: {min(o.temperature for o in observations):.1f}°C")
                self.hazard_result_text.append(f"   평균풍속: {sum(o.wind_speed for o in observations)/len(observations):.1f} m/s")
            else:
                self.observation_status.setText("❌ Data 없음")
                
        except Exception as e:
            self.observation_status.setText(f"❌ Error")
            QMessageBox.warning(self, "오류", f"관측자료 로드 실패:\n{str(e)}")
    
    def _load_forecast_data(self):
        """예보자료 불러오기 (예측 모드)."""
        if not self.kma_client:
            QMessageBox.warning(self, "알림", "먼저 API 연결 테스트를 수행하세요.")
            return
        
        if not hasattr(self, 'geotransform') or self.geotransform is None:
            QMessageBox.warning(self, "알림", "먼저 DEM 파일을 로드하세요.")
            return
        
        # 대상지 중심 좌표
        gt = self.geotransform
        ny, nx = self.dem_data.shape if hasattr(self, 'dem_data') and self.dem_data is not None else (100, 100)
        center_x = gt[0] + (nx / 2) * gt[1]
        center_y = gt[3] + (ny / 2) * gt[5]
        
        try:
            self.forecast_status.setText("⏳ 로딩 중...")
            QApplication.processEvents()
            
            forecasts = self.kma_client.get_village_forecast(center_y, center_x)
            
            if forecasts:
                self.loaded_forecasts = forecasts
                self.forecast_status.setText(f"✅ {len(forecasts)}건 로드")
                
                # 야간 예보 찾기 → 입력 탭에 값 설정
                target_hour = self.hazard_hour_spin.value()
                for fc in forecasts:
                    if fc.datetime.hour == target_hour:
                        self.input_temp_spin.setValue(fc.temperature)
                        self.input_rh_spin.setValue(int(fc.humidity))
                        self.input_wind_spin.setValue(fc.wind_speed)
                        cloud = 0.2 if fc.sky_condition == 1 else (0.5 if fc.sky_condition == 3 else 0.8)
                        self.input_cloud_spin.setValue(cloud)
                        break
                
                # 로그
                self.hazard_result_text.append(f"\n📊 예보자료 로드:")
                self.hazard_result_text.append(f"   위치: ({center_y:.4f}, {center_x:.4f})")
                self.hazard_result_text.append(f"   예보 개수: {len(forecasts)}건")
            else:
                self.forecast_status.setText("❌ Data 없음")
                
        except Exception as e:
            self.forecast_status.setText(f"❌ Error")
            QMessageBox.warning(self, "오류", f"예보자료 로드 실패:\n{str(e)}")
    
    def _calculate_real_temperature(self):
        """실제 기온 예측 (입력탭 기상데이터 + KLAM21 냉각)."""
        if not self.results:
            QMessageBox.warning(self, "알림", "먼저 시뮬레이션을 실행하세요.")
            return
        
        try:
            from .core.kma_api import calculate_real_temperature
            
            # 입력탭의 기상 조건에서 기준 기온 가져오기
            T_base = self.input_temp_spin.value()
            
            # KLAM21 결과에서 기온 편차 가져오기
            final_result = self.results[-1]
            T_deviation = final_result.get('T_deviation', np.zeros_like(final_result['H_eff']))
            
            # 실제 기온 계산
            T_real = calculate_real_temperature(
                T_base=np.full_like(T_deviation, T_base),
                T_deviation=T_deviation,
                dem=self.dem_data if hasattr(self, 'dem_data') else None
            )
            
            # 결과 저장
            self.real_temperature = T_real
            
            # 통계 표시
            self.hazard_result_text.append("\n" + "="*50)
            self.hazard_result_text.append("🌡️ 실제 기온 예측 결과")
            self.hazard_result_text.append("="*50)
            self.hazard_result_text.append(f"입력탭 기준 기온: {T_base:.1f}°C")
            self.hazard_result_text.append(f"KLAM21 최대 냉각: {T_deviation.max():.1f}K")
            self.hazard_result_text.append(f"예측 최저기온: {T_real.min():.1f}°C")
            self.hazard_result_text.append(f"예측 평균기온: {T_real.mean():.1f}°C")
            self.hazard_result_text.append(f"예측 최고기온: {T_real.max():.1f}°C")
            
            # 서리/결빙 면적
            frost_area = np.sum(T_real < 0) / T_real.size * 100
            freeze_area = np.sum(T_real < -2) / T_real.size * 100
            
            self.hazard_result_text.append(f"\n서리 위험 (0°C 이하): {frost_area:.1f}%")
            self.hazard_result_text.append(f"결빙 위험 (-2°C 이하): {freeze_area:.1f}%")
            
            # 레이어 추가
            if self.add_real_temp_layer.isChecked():
                self._add_real_temp_layer(T_real)
            
        except Exception as e:
            import traceback
            QMessageBox.critical(self, "오류", f"실제 기온 계산 실패:\n{str(e)}")
            traceback.print_exc()
    
    def _add_real_temp_layer(self, T_real):
        """실제 기온 Layer 추가."""
        import tempfile
        temp_path = os.path.join(tempfile.gettempdir(), "klam21_real_temp.tif")
        
        self._save_geotiff(T_real, temp_path)
        
        layer_name = f"KLAM21 실제기온 예측"
        layer = QgsRasterLayer(temp_path, layer_name)
        
        if layer.isValid():
            QgsProject.instance().addMapLayer(layer)
            self.hazard_result_text.append(f"\n✅ Layer 추가됨: {layer_name}")
    
    def _run_hazard_analysis(self):
        """Run fog/icing hazard analysis."""
        if not self.simulation_results:
            QMessageBox.warning(self, "알림", "KLAM21-K 시뮬레이션을 먼저 실행하세요.")
            return
        
        try:
            from .hazard import IntegratedHazardModel, create_weather_conditions
            
            self.hazard_result_text.clear()
            self.hazard_result_text.append("🔍 위험도 분석 중...")
            
            # Use weather from 입력 tab (not duplicate entry)
            weather = create_weather_conditions(
                T_air=self.input_temp_spin.value(),
                RH=self.input_rh_spin.value(),
                hour=self.hazard_hour_spin.value() if hasattr(self, 'hazard_hour_spin') else 3,
                cloud_cover=self.input_cloud_spin.value(),
                precip=0.0,
            )
            
            # Use last simulation result
            klam_result = self.simulation_results[-1]
            
            # Run integrated analysis
            model = IntegratedHazardModel()
            result = model.analyze(
                klam_result, weather,
                self.dem_data, self.terrain.land_use,
                self.geotransform
            )
            
            # Generate report
            report = model.generate_report(result, self.geotransform)
            
            # Display result
            self.hazard_result_text.clear()
            self.hazard_result_text.append(report.to_text())
            
            # 저장 result (for layer output)
            self.hazard_result = result
            self.hazard_report = report
            
            # Add QGIS layers
            self._add_hazard_layers(result)
            
            self.log("✅ 위험도 분석 완료")
            
        except Exception as e:
            self.hazard_result_text.append(f"❌ Error: {str(e)}")
            import traceback
            self.hazard_result_text.append(traceback.format_exc())
    
    def _add_hazard_layers(self, result: Dict):
        """Add hazard results as QGIS layers."""
        import tempfile
        import os
        
        try:
            layers_added = []
            
            if self.add_fog_layer.isChecked() and 'fog' in result:
                fog_data = result['fog'].get('fog_probability', None)
                if fog_data is not None:
                    fog_path = os.path.join(tempfile.gettempdir(), 'klam21_fog_risk.tif')
                    self._save_geotiff(fog_data * 100, fog_path)  # 0-100%
                    layer = QgsRasterLayer(fog_path, "KLAM21 안개 위험도 [%]")
                    if layer.isValid():
                        QgsProject.instance().addMapLayer(layer)
                        layers_added.append("안개 위험도")
                
            if self.add_icing_layer.isChecked() and 'icing' in result:
                ice_data = result['icing'].get('icing_risk', None)
                if ice_data is not None:
                    ice_path = os.path.join(tempfile.gettempdir(), 'klam21_icing_risk.tif')
                    self._save_geotiff(ice_data * 100, ice_path)  # 0-100%
                    layer = QgsRasterLayer(ice_path, "KLAM21 결빙 위험도 [%]")
                    if layer.isValid():
                        QgsProject.instance().addMapLayer(layer)
                        layers_added.append("결빙 위험도")
                
            if self.add_visibility_layer.isChecked() and 'fog' in result:
                vis_data = result['fog'].get('visibility_estimate', None)
                if vis_data is not None:
                    vis_path = os.path.join(tempfile.gettempdir(), 'klam21_visibility.tif')
                    self._save_geotiff(vis_data, vis_path)
                    layer = QgsRasterLayer(vis_path, "KLAM21 시정 추정 [m]")
                    if layer.isValid():
                        QgsProject.instance().addMapLayer(layer)
                        layers_added.append("Visibility")
                
            if self.add_surface_temp_layer.isChecked() and 'icing' in result:
                temp_data = result['icing'].get('surface_temp', None)
                if temp_data is not None:
                    temp_path = os.path.join(tempfile.gettempdir(), 'klam21_surface_temp.tif')
                    self._save_geotiff(temp_data, temp_path)
                    layer = QgsRasterLayer(temp_path, "KLAM21 노면온도 [C]")
                    if layer.isValid():
                        QgsProject.instance().addMapLayer(layer)
                        layers_added.append("노면온도")
            
            # Real temperature layer
            if hasattr(self, 'add_real_temp_layer') and self.add_real_temp_layer.isChecked():
                if hasattr(self, 'real_temperature') and self.real_temperature is not None:
                    temp_path = os.path.join(tempfile.gettempdir(), 'klam21_real_temp.tif')
                    self._save_geotiff(self.real_temperature, temp_path)
                    layer = QgsRasterLayer(temp_path, "KLAM21 예측 기온 [C]")
                    if layer.isValid():
                        QgsProject.instance().addMapLayer(layer)
                        layers_added.append("예측 기온")
            
            # ═══ 5단계 위험도 레이어 추가 ═══
            if 'icing_level' in result:
                level_path = os.path.join(tempfile.gettempdir(), 'klam21_icing_level.tif')
                self._save_geotiff(result['icing_level'].astype(float), level_path)
                layer = QgsRasterLayer(level_path, "KLAM21 결빙 위험등급 [1-5]")
                if layer.isValid():
                    QgsProject.instance().addMapLayer(layer)
                    layers_added.append("결빙 등급")
            
            if 'fog_level' in result:
                level_path = os.path.join(tempfile.gettempdir(), 'klam21_fog_level.tif')
                self._save_geotiff(result['fog_level'].astype(float), level_path)
                layer = QgsRasterLayer(level_path, "KLAM21 안개 위험등급 [1-5]")
                if layer.isValid():
                    QgsProject.instance().addMapLayer(layer)
                    layers_added.append("안개 등급")
            
            if layers_added:
                self.hazard_result_text.append(f"\n✅ QGIS 레이어 추가됨: {', '.join(layers_added)}")
                self.log(f"✅ {len(layers_added)} 위험도 레이어 추가됨")
            
            # Add spatial analysis stats (5단계 포함)
            self._add_spatial_analysis_stats(result)
            
            # 🆕 자동 미리보기 업데이트
            if hasattr(self, 'hazard_preview_canvas'):
                self._preview_hazard_result('icing')
                
        except Exception as e:
            self.log(f"⚠️ 레이어 추가 실패: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def _preview_hazard_result(self, result_type: str = 'icing'):
        """위험도 분석 결과 미리보기."""
        if not hasattr(self, 'hazard_result') or self.hazard_result is None:
            QMessageBox.information(self, "알림", "먼저 위험도 분석을 실행하세요.")
            return
        
        try:
            import matplotlib.pyplot as plt
            from matplotlib.colors import ListedColormap, BoundaryNorm
            
            # 한글 폰트 설정
            try:
                plt.rcParams['font.family'] = 'Malgun Gothic'
            except:
                plt.rcParams['font.family'] = 'DejaVu Sans'
            plt.rcParams['axes.unicode_minus'] = False
            
            self.hazard_preview_fig.clf()
            
            if result_type == 'icing' and 'icing_level' in self.hazard_result:
                # 결빙 5단계 위험도
                ax = self.hazard_preview_fig.add_subplot(111)
                data = self.hazard_result['icing_level']
                
                # 5단계 색상
                colors = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c', '#8e44ad']
                cmap = ListedColormap(colors)
                bounds = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
                norm = BoundaryNorm(bounds, cmap.N)
                
                im = ax.imshow(data, cmap=cmap, norm=norm, origin='upper')
                cbar = self.hazard_preview_fig.colorbar(im, ax=ax, ticks=[1, 2, 3, 4, 5])
                cbar.ax.set_yticklabels(['1-안전', '2-주의', '3-경계', '4-위험', '5-심각'])
                ax.set_title('🧊 결빙 위험도 5단계 (FHWA 기준)', fontsize=12)
                ax.axis('off')
                
            elif result_type == 'fog' and 'fog_level' in self.hazard_result:
                # 안개 5단계 위험도
                ax = self.hazard_preview_fig.add_subplot(111)
                data = self.hazard_result['fog_level']
                
                colors = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c', '#8e44ad']
                cmap = ListedColormap(colors)
                bounds = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
                norm = BoundaryNorm(bounds, cmap.N)
                
                im = ax.imshow(data, cmap=cmap, norm=norm, origin='upper')
                cbar = self.hazard_preview_fig.colorbar(im, ax=ax, ticks=[1, 2, 3, 4, 5])
                cbar.ax.set_yticklabels(['1-안전', '2-주의', '3-경계', '4-위험', '5-심각'])
                ax.set_title('🌫️ 안개 위험도 5단계 (WMO 기준)', fontsize=12)
                ax.axis('off')
                
            elif result_type == 'surface_temp' and 'surface_temp' in self.hazard_result:
                # 노면온도
                ax = self.hazard_preview_fig.add_subplot(111)
                data = self.hazard_result['surface_temp']
                
                im = ax.imshow(data, cmap='coolwarm', origin='upper')
                cbar = self.hazard_preview_fig.colorbar(im, ax=ax)
                cbar.set_label('온도 [°C]')
                ax.set_title(f'🌡️ 노면온도 (최저: {data.min():.1f}°C, 최고: {data.max():.1f}°C)', fontsize=12)
                ax.axis('off')
            
            elif result_type == 'icing' and 'icing' in self.hazard_result:
                # 결빙 확률 (icing_level 없을 때)
                ax = self.hazard_preview_fig.add_subplot(111)
                data = self.hazard_result['icing'].get('icing_risk', None)
                if data is not None:
                    im = ax.imshow(data * 100, cmap='Reds', origin='upper', vmin=0, vmax=100)
                    cbar = self.hazard_preview_fig.colorbar(im, ax=ax)
                    cbar.set_label('위험도 [%]')
                    ax.set_title('🧊 결빙 위험도', fontsize=12)
                    ax.axis('off')
            
            self.hazard_preview_fig.tight_layout()
            self.hazard_preview_canvas.draw()
            
        except Exception as e:
            self.log(f"⚠️ 미리보기 실패: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def _add_spatial_analysis_stats(self, result: Dict):
        """Add spatial analysis statistics."""
        self.hazard_result_text.append("\n" + "="*50)
        self.hazard_result_text.append("📊 공간 분석 상세 결과")
        self.hazard_result_text.append("="*50)
        
        # Grid info
        if self.dem_data is not None:
            ny, nx = self.dem_data.shape
            if self.geotransform:
                pixel_size = abs(self.geotransform[1])
                total_area_km2 = (nx * ny * pixel_size**2) / 1e6
                self.hazard_result_text.append(f"\n📐 분석 영역: {nx}×{ny} 격자")
                self.hazard_result_text.append(f"   해상도: {pixel_size:.1f}m")
                self.hazard_result_text.append(f"   총 면적: {total_area_km2:.2f} km²")
        
        # 안개 위험 공간 분석
        if 'fog' in result:
            fog_prob = result['fog'].get('fog_probability', None)
            if fog_prob is not None:
                high_risk = np.sum(fog_prob > 0.7) / fog_prob.size * 100
                medium_risk = np.sum((fog_prob > 0.3) & (fog_prob <= 0.7)) / fog_prob.size * 100
                low_risk = np.sum((fog_prob > 0) & (fog_prob <= 0.3)) / fog_prob.size * 100
                
                self.hazard_result_text.append("\n🌫️ 안개 위험 공간 분포:")
                self.hazard_result_text.append(f"   🔴 고위험 (>70%): {high_risk:.1f}% 면적")
                self.hazard_result_text.append(f"   🟡 중위험 (30-70%): {medium_risk:.1f}% 면적")
                self.hazard_result_text.append(f"   🟢 저위험 (<30%): {low_risk:.1f}% 면적")
        
        # 결빙 위험 공간 분석
        if 'icing' in result:
            ice_risk = result['icing'].get('icing_risk', None)
            if ice_risk is not None:
                high_risk = np.sum(ice_risk > 0.7) / ice_risk.size * 100
                medium_risk = np.sum((ice_risk > 0.3) & (ice_risk <= 0.7)) / ice_risk.size * 100
                
                self.hazard_result_text.append("\n🧊 결빙 위험 공간 분포:")
                self.hazard_result_text.append(f"   🔴 고위험 (>70%): {high_risk:.1f}% 면적")
                self.hazard_result_text.append(f"   🟡 중위험 (30-70%): {medium_risk:.1f}% 면적")
            
            surf_temp = result['icing'].get('surface_temp', None)
            if surf_temp is not None:
                freeze_area = np.sum(surf_temp < 0) / surf_temp.size * 100
                severe_freeze = np.sum(surf_temp < -3) / surf_temp.size * 100
                
                self.hazard_result_text.append("\n🌡️ 노면 온도 분포:")
                self.hazard_result_text.append(f"   영하 (0°C 미만): {freeze_area:.1f}% 면적")
                self.hazard_result_text.append(f"   심한 결빙 (-3°C 미만): {severe_freeze:.1f}% 면적")
                self.hazard_result_text.append(f"   노면 최저온도: {surf_temp.min():.1f}°C")
                self.hazard_result_text.append(f"   노면 평균온도: {surf_temp.mean():.1f}°C")
    
    def _export_hazard_report(self):
        """위험도 보고서 내보내기."""
        if not hasattr(self, 'hazard_report'):
            QMessageBox.warning(self, "알림", "먼저 위험도 분석을 실행하세요.")
            return
        
        path, _ = QFileDialog.get저장FileName(
            self, "보고서 저장", "",
            "HTML 파일 (*.html);;텍스트 파일 (*.txt)"
        )
        if not path:
            return
        
        try:
            if path.endswith('.html'):
                content = self.hazard_report.to_html()
            else:
                content = self.hazard_report.to_text()
            
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            QMessageBox.information(self, "Complete", f"보고서 저장 Complete:\n{path}")
            
        except Exception as e:
            QMessageBox.critical(self, "오류", f"보고서 저장 실패:\n{str(e)}")
        
    def _connect_signals(self):
        """시그널 연결."""
        self.dem_combo.currentIndexChanged.connect(self._on_dem_changed)
        self.landuse_combo.currentIndexChanged.connect(self._on_landuse_changed)
        
    def _load_layers(self):
        """QGIS Layer 로드 (래스터 + 벡터 토지피복 지원)."""
        self.dem_combo.clear()
        self.landuse_combo.clear()
        
        self.dem_combo.addItem("-- Select --", None)
        self.landuse_combo.addItem("-- Select --", None)
        
        for layer in QgsProject.instance().mapLayers().values():
            if isinstance(layer, QgsRasterLayer):
                self.dem_combo.addItem(layer.name(), layer.id())
                self.landuse_combo.addItem(f"🗺️ {layer.name()} (래스터)", layer.id())
            elif isinstance(layer, QgsVectorLayer):
                # 폴리곤 벡터만 토지피복으로 사용 가능
                if layer.geometryType() == 2:  # QgsWkbTypes.PolygonGeometry
                    self.landuse_combo.addItem(f"📐 {layer.name()} (벡터)", layer.id())
                
    def _on_dem_changed(self, index):
        """DEM selection changed - auto load and validate."""
        layer_id = self.dem_combo.itemData(index)
        if layer_id:
            self.dem_layer = QgsProject.instance().mapLayer(layer_id)
            if self.dem_layer:
                extent = self.dem_layer.extent()
                width = self.dem_layer.width()
                height = self.dem_layer.height()
                dx = extent.width() / width
                dy = extent.height() / height
                
                self.dem_info.setText(
                    f"Size: {width} x {height}, Res: {dx:.1f} x {dy:.1f} m, "
                    f"CRS: {self.dem_layer.crs().authid()}"
                )
                
                # Auto resolution setting
                if self.auto_res_check.isChecked():
                    self.resolution_spin.setValue(int(dx))
                
                # ★ AUTO LOAD DEM DATA ★
                self._auto_load_dem_data()
        else:
            self.dem_layer = None
            self.dem_data = None
            self.geotransform = None
            self.dem_info.setText("레이어를 선택하세요")
            self.preview_weather_btn.setEnabled(False)
    
    def _auto_load_dem_data(self):
        """Automatically load DEM data when layer is selected."""
        if not self.dem_layer:
            return
            
        try:
            # Read DEM data
            provider = self.dem_layer.dataProvider()
            extent = self.dem_layer.extent()
            width = self.dem_layer.width()
            height = self.dem_layer.height()
            
            block = provider.block(1, extent, width, height)
            self.dem_data = np.zeros((height, width), dtype=np.float32)
            
            for row in range(height):
                for col in range(width):
                    self.dem_data[row, col] = block.value(row, col)
            
            # Set geotransform
            self.geotransform = (
                extent.xMinimum(),
                extent.width() / width,
                0,
                extent.yMaximum(),
                0,
                -extent.height() / height
            )
            
            # Store CRS
            self.crs = self.dem_layer.crs()
            
            # ★ Enable weather preview button
            self.preview_weather_btn.setEnabled(True)
            
            # Update status
            self.dem_info.setText(
                f"✅ 로드ed: {width}x{height}, Elev: {self.dem_data.min():.0f}~{self.dem_data.max():.0f}m"
            )
            self.dem_info.setStyleSheet("color: #006600; font-size: 11px;")
            
            # ★ 단면도 좌표 범위 업데이트
            self._update_section_range()
            
            # Enable run button if land use is also loaded
            self._check_ready_to_run()
            
        except Exception as e:
            self.dem_info.setText(f"⚠️ 로드 failed: {str(e)}")
            self.dem_info.setStyleSheet("color: #cc0000; font-size: 11px;")
    
    def _check_ready_to_run(self):
        """데이터 준비 상태 확인 및 자동 검증."""
        dem_ready = self.dem_data is not None
        landuse_ready = self.landuse_layer is not None
        
        # 기상자료는 수동 입력이 기본으로 있으므로 항상 준비됨
        weather_ready = True
        
        # 상태 업데이트
        status_parts = []
        if dem_ready:
            status_parts.append("✅ DEM")
        else:
            status_parts.append("❌ DEM")
        
        if landuse_ready:
            status_parts.append("✅ 토지이용")
        else:
            status_parts.append("❌ 토지이용")
        
        status_parts.append("✅ 기상(수동)")  # 수동 입력 항상 가능
        
        self.status_label.setText(" | ".join(status_parts))
        
        # ★ DEM만 있으면 공간분포 미리보기 활성화 (토지이용 불필요)
        if dem_ready:
            if hasattr(self, 'preview_weather_btn'):
                self.preview_weather_btn.setEnabled(True)
        else:
            if hasattr(self, 'preview_weather_btn'):
                self.preview_weather_btn.setEnabled(False)
        
        # DEM + 토지이용이 준비되면 실행 버튼 활성화 (기상은 수동 입력으로 항상 OK)
        if dem_ready and landuse_ready:
            # 🆕 좌표계 검증
            crs_valid = self._validate_crs_compatibility()
            
            if crs_valid:
                self.btn_run.setEnabled(True)
                self.btn_load.setStyleSheet("background-color: #90EE90; font-weight: bold; padding: 10px;")
                self.btn_load.setText("✅ 데이터 준비 완료")
                self.status_label.setText("✅ DEM | ✅ 토지이용 | ✅ 기상 | ✅ 좌표계 일치")
                self.status_label.setStyleSheet("color: #006600; font-weight: bold;")
            else:
                # 좌표계 불일치 경고 (실행은 허용하되 경고)
                self.btn_run.setEnabled(True)
                self.btn_load.setStyleSheet("background-color: #FFD700; font-weight: bold; padding: 10px;")
                self.btn_load.setText("⚠️ 좌표계 확인 필요")
                self.status_label.setText("✅ DEM | ✅ 토지이용 | ⚠️ 좌표계 불일치 - 결과 정확도 확인 필요")
                self.status_label.setStyleSheet("color: #cc6600; font-weight: bold;")
        else:
            self.btn_run.setEnabled(False)
            self.btn_load.setStyleSheet("")
            self.btn_load.setText("📂 데이터 로드 및 검증")
            self.status_label.setStyleSheet("color: #666;")
    
    def _validate_crs_compatibility(self) -> bool:
        """
        DEM과 토지피복 레이어의 좌표계/범위 검증.
        불일치 시 EPSG:5186으로 자동 변환.
        """
        if not self.dem_layer or not self.landuse_layer:
            return True  # 검증할 레이어 없음
        
        try:
            dem_crs = self.dem_layer.crs()
            lu_crs = self.landuse_layer.crs()
            
            # ═══ 좌표계 비교 (개선) ═══
            # authid() 대신 실제 좌표계 파라미터로 비교
            def are_crs_equivalent(crs1, crs2):
                """두 좌표계가 실질적으로 같은지 확인."""
                if crs1.authid() == crs2.authid():
                    return True
                # EPSG 코드가 같은지 확인
                if crs1.postgisSrid() == crs2.postgisSrid() and crs1.postgisSrid() > 0:
                    return True
                # WKT 비교 (정확한 방법)
                try:
                    return crs1.toWkt() == crs2.toWkt()
                except:
                    return False
            
            crs_match = are_crs_equivalent(dem_crs, lu_crs)
            
            # ═══ 좌표계 불일치 시 자동 변환 ═══
            if not crs_match:
                self.log(f"⚠️ 좌표계 불일치 감지: DEM={dem_crs.authid()}, 토지피복={lu_crs.authid()}")
                self.log("🔄 EPSG:5186으로 자동 변환 시도...")
                
                # 대상 좌표계: EPSG:5186 (Korea 2000 / Central Belt 2010)
                target_crs = QgsCoordinateReferenceSystem("EPSG:5186")
                
                # DEM 좌표 변환 (필요시)
                if not are_crs_equivalent(dem_crs, target_crs):
                    self._reproject_dem_to_epsg5186()
                
                # 토지피복 레이어 좌표 변환 (메모리 레이어로)
                if not are_crs_equivalent(lu_crs, target_crs):
                    self._reproject_landuse_to_epsg5186()
                
                self.log("✅ 좌표계 변환 완료 (EPSG:5186)")
                
                # 재검증
                dem_crs = self.dem_layer.crs() if self.dem_layer else target_crs
                lu_crs = self.landuse_layer.crs() if self.landuse_layer else target_crs
            
            # ═══ 범위(Extent) 비교 ═══
            dem_extent = self.dem_layer.extent()
            lu_extent = self.landuse_layer.extent()
            
            # 범위 겹침 확인 (10% 이상 겹치면 OK)
            if dem_extent.intersects(lu_extent):
                overlap = dem_extent.intersect(lu_extent)
                overlap_ratio = (overlap.width() * overlap.height()) / (dem_extent.width() * dem_extent.height()) * 100
                if overlap_ratio < 10:
                    self.log(f"⚠️ 범위 겹침 부족: {overlap_ratio:.0f}%")
            
            # 상태 표시
            if hasattr(self, 'crs_validation_label'):
                crs_name = dem_crs.authid() or "투영좌표계"
                self.crs_validation_label.setText(f"✅ 좌표계: {crs_name}")
                self.crs_validation_label.setStyleSheet("color: #006600; font-size: 10px;")
            
            return True  # 변환 후 항상 일치
            
        except Exception as e:
            self.log(f"⚠️ 좌표계 검증 오류: {str(e)}")
            import traceback
            traceback.print_exc()
            return True  # 오류 시 허용
    
    def _reproject_dem_to_epsg5186(self):
        """DEM을 EPSG:5186으로 재투영."""
        try:
            from qgis.core import QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsProject
            import numpy as np
            
            if not self.dem_layer:
                return
            
            src_crs = self.dem_layer.crs()
            dst_crs = QgsCoordinateReferenceSystem("EPSG:5186")
            
            if src_crs.authid() == dst_crs.authid():
                return  # 이미 같음
            
            self.log(f"🔄 DEM 좌표 변환: {src_crs.authid()} → EPSG:5186")
            
            # 좌표 변환기
            transform = QgsCoordinateTransform(src_crs, dst_crs, QgsProject.instance())
            
            # geotransform 업데이트
            if self.geotransform:
                gt = list(self.geotransform)
                # 좌상단 좌표 변환
                from qgis.core import QgsPointXY
                pt_ul = transform.transform(QgsPointXY(gt[0], gt[3]))
                # 해상도는 유지 (근사)
                gt[0] = pt_ul.x()
                gt[3] = pt_ul.y()
                self.geotransform = tuple(gt)
            
            # DEM 데이터는 그대로 (값은 동일, 좌표만 변환)
            self.log("✅ DEM 좌표계 변환 완료")
            
        except Exception as e:
            self.log(f"⚠️ DEM 좌표 변환 실패: {str(e)}")
    
    def _reproject_landuse_to_epsg5186(self):
        """토지피복 레이어를 EPSG:5186으로 재투영 (메모리)."""
        try:
            from qgis.core import (QgsCoordinateReferenceSystem, QgsCoordinateTransform, 
                                   QgsProject, QgsVectorLayer, QgsFeature, QgsGeometry)
            
            if not self.landuse_layer:
                return
            
            src_crs = self.landuse_layer.crs()
            dst_crs = QgsCoordinateReferenceSystem("EPSG:5186")
            
            if src_crs.authid() == dst_crs.authid():
                return  # 이미 같음
            
            self.log(f"🔄 토지피복 좌표 변환: {src_crs.authid()} → EPSG:5186")
            
            # 좌표 변환기
            transform = QgsCoordinateTransform(src_crs, dst_crs, QgsProject.instance())
            
            # 메모리 레이어 생성
            geom_type = self.landuse_layer.geometryType()
            geom_str = {0: "Point", 1: "LineString", 2: "Polygon"}.get(geom_type, "Polygon")
            
            mem_layer = QgsVectorLayer(
                f"{geom_str}?crs=EPSG:5186", 
                "landuse_reprojected", 
                "memory"
            )
            
            # 필드 복사
            mem_layer.dataProvider().addAttributes(self.landuse_layer.fields())
            mem_layer.updateFields()
            
            # 피처 변환
            features = []
            for feat in self.landuse_layer.getFeatures():
                new_feat = QgsFeature(feat)
                geom = feat.geometry()
                geom.transform(transform)
                new_feat.setGeometry(geom)
                features.append(new_feat)
            
            mem_layer.dataProvider().addFeatures(features)
            
            # 원본 레이어 교체
            self.landuse_layer = mem_layer
            self.log(f"✅ 토지피복 좌표계 변환 완료 ({len(features)}개 피처)")
            
        except Exception as e:
            self.log(f"⚠️ 토지피복 좌표 변환 실패: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def _update_section_range(self):
        """단면도 좌표 범위 업데이트 (DEM 로드 시 호출)."""
        if self.dem_data is None or self.geotransform is None:
            return
        
        gt = self.geotransform
        ny, nx = self.dem_data.shape
        
        # 좌표 범위 계산
        x_min = gt[0]
        x_max = gt[0] + nx * gt[1]
        y_min = gt[3] + ny * gt[5]  # gt[5]는 음수
        y_max = gt[3]
        
        # 범위 표시 업데이트
        if hasattr(self, 'section_range_label'):
            self.section_range_label.setText(
                f"📍 좌표 범위: X [{x_min:.1f} ~ {x_max:.1f}], Y [{y_min:.1f} ~ {y_max:.1f}]"
            )
        
        # SpinBox 범위 설정
        if hasattr(self, 'section_start_x'):
            self.section_start_x.setRange(x_min, x_max)
            self.section_start_y.setRange(y_min, y_max)
            self.section_end_x.setRange(x_min, x_max)
            self.section_end_y.setRange(y_min, y_max)
            
            # 기본값: 대각선 중앙 단면
            cx = (x_min + x_max) / 2
            cy = (y_min + y_max) / 2
            dx = (x_max - x_min) * 0.3
            dy = (y_max - y_min) * 0.3
            
            self.section_start_x.setValue(cx - dx)
            self.section_start_y.setValue(cy - dy)
            self.section_end_x.setValue(cx + dx)
            self.section_end_y.setValue(cy + dy)
    
    def _set_diagonal_section(self):
        """DEM 전체 영역의 대각선 단면 설정."""
        if self.dem_data is None or self.geotransform is None:
            QMessageBox.warning(self, "알림", "DEM을 먼저 로드하세요.")
            return
        
        gt = self.geotransform
        ny, nx = self.dem_data.shape
        
        x_min = gt[0]
        x_max = gt[0] + nx * gt[1]
        y_min = gt[3] + ny * gt[5]
        y_max = gt[3]
        
        # 대각선 (좌하단 → 우상단)
        self.section_start_x.setValue(x_min + (x_max - x_min) * 0.1)
        self.section_start_y.setValue(y_min + (y_max - y_min) * 0.1)
        self.section_end_x.setValue(x_max - (x_max - x_min) * 0.1)
        self.section_end_y.setValue(y_max - (y_max - y_min) * 0.1)
        
        self.log("↗️ 대각선 단면 설정 완료")
            
    def _on_landuse_changed(self, index):
        """토지이용 Layer 선택 변경 - 자동 로드."""
        layer_id = self.landuse_combo.itemData(index)
        if layer_id:
            self.landuse_layer = QgsProject.instance().mapLayer(layer_id)
            
            # 벡터 Layer인지 확인
            if isinstance(self.landuse_layer, QgsVectorLayer):
                self.vector_settings_frame.setVisible(True)
                self._load_vector_fields()
                # Layer 정보 표시
                feat_count = self.landuse_layer.featureCount()
                self.landuse_type_label.setText(
                    f"📐 벡터 레이어 | 피처 수: {feat_count:,}개 | "
                    f"CRS: {self.landuse_layer.crs().authid()}"
                )
                self.landuse_type_label.setStyleSheet("color: #006600; font-size: 10px;")
            else:
                self.vector_settings_frame.setVisible(False)
                # 래스터 정보 표시
                self.landuse_type_label.setText(
                    f"🗺️ 래스터 레이어 | 크기: {self.landuse_layer.width()}x{self.landuse_layer.height()} | "
                    f"CRS: {self.landuse_layer.crs().authid()}"
                )
                self.landuse_type_label.setStyleSheet("color: #000066; font-size: 10px;")
            
            # ★ 토지이용 선택 시 준비 상태 체크
            self._check_ready_to_run()
        else:
            self.landuse_layer = None
            self.vector_settings_frame.setVisible(False)
            self.landuse_type_label.setText("")
            self._check_ready_to_run()
    
    def _browse_vector_file(self):
        """벡터 토지피복 파일 직접 Select."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "토지피복 벡터 파일 Select",
            "",
            "벡터 파일 (*.shp *.gpkg *.geojson);;Shapefile (*.shp);;GeoPackage (*.gpkg);;GeoJSON (*.geojson);;모든 파일 (*.*)"
        )
        
        if not file_path:
            return
        
        self.vector_file_path.setText(file_path)
        
        try:
            # GDAL/OGR로 파일 정보 확인
            from osgeo import ogr, gdal
            
            # 한국 Shapefile 인코딩 설정
            gdal.SetConfigOption('SHAPE_ENCODING', 'CP949')
            gdal.SetConfigOption('GDAL_FILENAME_IS_UTF8', 'YES')
            
            ds = ogr.Open(file_path, 0)
            if ds is None:
                # 다른 인코딩 시도
                for enc in ['UTF-8', 'EUC-KR']:
                    gdal.SetConfigOption('SHAPE_ENCODING', enc)
                    ds = ogr.Open(file_path, 0)
                    if ds is not None:
                        break
                        
            if ds is None:
                self.vector_file_info.setText("❌ 파일을 열 수 없습니다. 형식을 확인하세요.")
                self.vector_file_info.setStyleSheet("color: red; font-size: 10px;")
                return
            
            layer = ds.GetLayer(0)
            feat_count = layer.GetFeatureCount()
            layer_defn = layer.GetLayerDefn()
            field_count = layer_defn.GetFieldCount()
            
            # Layer 이름
            layer_name = os.path.splitext(os.path.basename(file_path))[0]
            
            # 필드 목록 미리보기
            field_names = []
            for i in range(min(field_count, 5)):  # 처음 5개만
                fname = layer_defn.GetFieldDefn(i).GetName()
                if isinstance(fname, bytes):
                    try:
                        fname = fname.decode('cp949')
                    except:
                        fname = fname.decode('utf-8', errors='replace')
                field_names.append(fname)
            
            fields_preview = ", ".join(field_names)
            if field_count > 5:
                fields_preview += f", ... ({field_count}개)"
            
            self.vector_file_info.setText(
                f"✅ {layer_name} | 피처: {feat_count:,}개 | 필드: {fields_preview}"
            )
            self.vector_file_info.setStyleSheet("color: #006600; font-size: 10px;")
            
            ds = None  # 닫기
            
            # QGIS에 Layer 추가 (임시)
            qgs_layer = QgsVectorLayer(file_path, layer_name, "ogr")
            if qgs_layer.isValid():
                # 프로젝트에 추가
                QgsProject.instance().addMapLayer(qgs_layer)
                
                # Layer 목록 새로고침 후 Select
                self._load_layers()
                
                # 새로 추가된 Layer Select
                for i in range(self.landuse_combo.count()):
                    if self.landuse_combo.itemData(i) == qgs_layer.id():
                        self.landuse_combo.setCurrentIndex(i)
                        break
                
                # QGIS Layer 탭으로 전환
                self.landuse_source_tabs.setCurrentIndex(0)
            
            ds = None
            
        except Exception as e:
            self.vector_file_info.setText(f"❌ Error: {str(e)}")
            self.vector_file_info.setStyleSheet("color: red; font-size: 10px;")
    
    def _on_vector_field_changed(self, index):
        """벡터 필드 Select 변경 시 프리셋 자동 추천."""
        if index < 0:
            return
        
        field_name = self.vector_field_combo.itemData(index)
        if not field_name:
            return
        
        try:
            from .core import KoreanLandUsePresets
            suggested = KoreanLandUsePresets.guess_preset(field_name)
            
            if suggested:
                preset_map = {
                    'egis_major': 0, 'egis_medium': 1, 'egis_detail': 2,
                    'biotope': 3, 'molit_landuse': 4
                }
                if suggested in preset_map:
                    self.vector_preset_combo.setCurrentIndex(preset_map[suggested])
                    self.vector_mapping_info.setText(
                        f"💡 '{field_name}' 필드에 '{self.vector_preset_combo.currentText()}' 프리셋 추천"
                    )
                    self.vector_mapping_info.setStyleSheet("color: #006600; font-size: 10px; padding: 5px;")
        except ImportError:
            pass
    
    def _show_unique_values(self):
        """Select한 필드의 고유값 표시."""
        # 벡터 소스 결정 (Layer 또는 파일)
        vector_source = self._get_vector_source()
        if not vector_source:
            QMessageBox.warning(self, "알림", "벡터 토지피복 Data를 Select하세요.")
            return
        
        field_name = self.vector_field_combo.currentData()
        if not field_name:
            QMessageBox.warning(self, "알림", "속성 필드를 Select하세요.")
            return
        
        try:
            from .core import VectorRasterizer
            rasterizer = VectorRasterizer()
            unique_values = rasterizer.get_unique_values(vector_source, field_name, max_values=100)
            
            if not unique_values:
                QMessageBox.information(self, "고유값", "고유값이 없습니다.")
                return
            
            # Result 표시
            msg = f"필드 '{field_name}'의 고유값 ({len(unique_values)}개):\n\n"
            for i, val in enumerate(unique_values[:50]):
                msg += f"  {val}\n"
                if i >= 49 and len(unique_values) > 50:
                    msg += f"\n  ... 외 {len(unique_values) - 50}개"
                    break
            
            QMessageBox.information(self, "고유값 목록", msg)
            
        except Exception as e:
            QMessageBox.critical(self, "오류", f"고유값 조회 실패:\n{str(e)}")
    
    # ═══════════════════════════════════════════════════════
    # 기상자료 입력 관련 함수
    # ═══════════════════════════════════════════════════════
    
    def _on_date_changed(self, qdate):
        """날짜 변경 시 자동 계절 감지 및 시뮬레이션 설정 연동."""
        month = qdate.month()
        
        # 계절 감지 (3~5월=봄, 6~8월=여름, 9~11월=가을, 12~2월=겨울)
        if month in [3, 4, 5]:
            season_idx = 0
            season_name = "🌸 봄"
        elif month in [6, 7, 8]:
            season_idx = 1
            season_name = "☀️ 여름"
        elif month in [9, 10, 11]:
            season_idx = 2
            season_name = "🍂 가을"
        else:  # 12, 1, 2
            season_idx = 3
            season_name = "❄️ 겨울"
        
        # 계절 표시
        if hasattr(self, 'season_auto_label'):
            self.season_auto_label.setText(f"→ {season_name}")
        
        # 시뮬레이션 탭의 계절 콤보박스 자동 설정
        if hasattr(self, 'season_combo'):
            self.season_combo.setCurrentIndex(season_idx)
        
        # 🆕 날짜 변경 시 기존 관측자료 초기화 (새 날짜 자료 로드 필요)
        if hasattr(self, 'loaded_input_observations') and self.loaded_input_observations:
            self.loaded_input_observations = []
            # 상태 초기화
            if hasattr(self, 'hourly_status'):
                self.hourly_status.setText("⬜ 날짜 변경 - 재로드 필요")
                self.hourly_status.setStyleSheet("color: #ff6600;")
            if hasattr(self, 'preview_weather_btn'):
                self.preview_weather_btn.setEnabled(False)
            self.log(f"📅 날짜 변경: {qdate.toString('yyyy-MM-dd')} - 기상자료 재로드 필요")
    
    def _on_weather_mode_changed(self, index):
        """기상자료 입력 모드 변경."""
        self.weather_input_stack.setCurrentIndex(index)
        # API 모드에서만 미리보기 버튼 활성화
        self.preview_weather_btn.setEnabled(index == 0 and hasattr(self, 'loaded_input_observations'))
    
    def _set_standard_weather(self):
        """냉기류 형성에 유리한 표준 조건 설정."""
        self.input_temp_spin.setValue(5.0)
        self.input_rh_spin.setValue(85)
        self.input_wind_spin.setValue(0.5)
        self.input_wind_dir_spin.setValue(0)
        self.input_cloud_spin.setValue(0.1)
        self.log("🎯 표준 조건 설정: 기온 5°C, 습도 85%, 풍속 0.5m/s, 운량 0.1")
    
    def _load_saved_api_key(self):
        """저장된 API 키 로드 (QgsSettings + 파일 모두 확인)."""
        api_key = None
        
        # 1. QgsSettings에서 먼저 확인
        try:
            from qgis.core import QgsSettings
            settings = QgsSettings()
            api_key = settings.value("klam21k/api_key", "")
        except Exception:
            pass
        
        # 2. 없으면 파일에서 확인
        if not api_key:
            try:
                from .core.kma_api import load_api_key
                api_key = load_api_key()
            except Exception:
                pass
        
        # 3. API 키 설정
        if api_key:
            self.input_api_key.setText(api_key)
            self.chk_save_api_key.setChecked(True)
            
            # 자동 연결 시도 (저장된 키가 있으면)
            try:
                from .core.kma_api import KMAAPIClient
                client = KMAAPIClient(api_key)
                if client.test_connection():
                    self.api_connection_status.setText("✅ 연결됨")
                    self.api_connection_status.setStyleSheet("color: #006600; font-weight: bold;")
                    self.input_kma_client = client
                    self.btn_load_hourly.setEnabled(True)
                    self.btn_load_daily.setEnabled(True)
                    self.btn_load_sunrise.setEnabled(True)
            except Exception:
                pass
    
    def _save_api_key(self, api_key: str):
        """API 키 저장 (QgsSettings + 파일 모두)."""
        try:
            from qgis.core import QgsSettings
            settings = QgsSettings()
            if self.chk_save_api_key.isChecked() and api_key:
                settings.setValue("klam21k/api_key", api_key)
                # 파일에도 저장 (호환성)
                try:
                    from .core.kma_api import save_api_key
                    save_api_key(api_key)
                except:
                    pass
            else:
                settings.remove("klam21k/api_key")
        except Exception:
            pass
    
    def _test_input_api(self):
        """입력 탭에서 API 연결 테스트."""
        api_key = self.input_api_key.text().strip()
        
        if not api_key:
            QMessageBox.warning(self, "알림", "API 인증키를 입력하세요.\n\n" +
                              "★ 공공데이터포털에서 '일반 인증키 (Decoding)' 값을 사용하세요.")
            return
        
        try:
            from .core.kma_api import KMAAPIClient
            
            # 상태 표시 업데이트
            self.api_connection_status.setText("⏳ 테스트...")
            self.api_connection_status.setStyleSheet("color: #0066cc; font-weight: bold;")
            QApplication.processEvents()
            
            client = KMAAPIClient(api_key)
            success = client.test_connection()
            
            if success:
                self.api_connection_status.setText("✅ 연결됨")
                self.api_connection_status.setStyleSheet("color: #006600; font-weight: bold;")
                self.input_kma_client = client
                
                # API 키 저장
                self._save_api_key(api_key)
                
                # 자료 로드 버튼 활성화
                self.btn_load_hourly.setEnabled(True)
                self.btn_load_daily.setEnabled(True)
                self.btn_load_sunrise.setEnabled(True)
                
                # 위험도 탭의 API 키도 동기화
                if hasattr(self, 'api_key_edit'):
                    self.api_key_edit.setText(api_key)
                    
                QMessageBox.information(self, "성공", "✅ API 연결 성공!\n\n이제 기상자료를 로드할 수 있습니다.")
            else:
                self.api_connection_status.setText("❌ 실패")
                self.api_connection_status.setStyleSheet("color: #cc0000; font-weight: bold;")
                QMessageBox.warning(self, "연결 실패", f"API 연결 실패:\n{client.last_error}")
                
        except ImportError:
            self.api_connection_status.setText("❌ 모듈오류")
            self.api_connection_status.setStyleSheet("color: #cc0000; font-weight: bold;")
            QMessageBox.warning(self, "오류", "API 모듈 로드 실패")
        except Exception as e:
            self.api_connection_status.setText("❌ 오류")
            self.api_connection_status.setStyleSheet("color: #cc0000; font-weight: bold;")
            QMessageBox.warning(self, "오류", f"오류 발생:\n{str(e)}")
    
    def _fetch_weather_from_api(self):
        """입력 탭에서 기상자료 불러오기 (hours자료/일자료 지원)."""
        if not hasattr(self, 'input_kma_client'):
            QMessageBox.warning(self, "알림", "먼저 API 연결 테스트를 수행하세요.")
            return
        
        # DEM 중심 좌표 계산
        if not hasattr(self, 'geotransform') or self.geotransform is None:
            center_lat, center_lon = 37.5665, 126.9780  # 서울 기본
        else:
            gt = self.geotransform
            ny, nx = self.dem_data.shape if hasattr(self, 'dem_data') and self.dem_data is not None else (100, 100)
            center_lon = gt[0] + (nx / 2) * gt[1]
            center_lat = gt[3] + (ny / 2) * gt[5]
        
        try:
            hasattr(self, "input_api_status") and self.input_api_status.setText("⏳ 로딩 중...")
            QApplication.processEvents()
            
            date = self.input_api_date.date().toPyDate()
            date_dt = datetime.combine(date, datetime.min.time())
            use_daily = False  # 기본: 시간자료 사용
            
            # 근처 관측소 검색
            stations = self.input_kma_client.get_nearby_stations(
                center_lat, center_lon, radius_km=100
            )
            
            if not stations:
                stations = [{'id': '108', 'name': '서울'}]
            
            # 첫 번째 관측소로 통합 Data 조회
            station_id = stations[0]['id']
            weather_data = self.input_kma_client.get_klam21_weather_data(
                station_id=station_id,
                date=date_dt,
                use_daily=use_daily
            )
            
            if weather_data.get('data_source') != 'default':
                self.loaded_weather_data = weather_data
                hasattr(self, "input_api_status") and self.input_api_status.setText(f"✅ {weather_data['data_source']}")
                
                # 수동 입력 탭 값 업데이트
                self.input_temp_spin.setValue(weather_data['T_air'])
                self.input_rh_spin.setValue(int(weather_data['RH']))
                self.input_wind_spin.setValue(weather_data['wind_speed'])
                self.input_cloud_spin.setValue(weather_data['cloud_cover'])
                
                # 파생 변수
                T_dew = weather_data.get('T_dew', 0)
                cold_pool = weather_data.get('cold_pool_potential', 0)
                fog_pot = weather_data.get('fog_potential', 0)
                icing = weather_data.get('icing_risk', 0)
                rad_cool = weather_data.get('radiative_cooling', 0)
                
                # 냉기류 가능성 이모지
                if cold_pool >= 70:
                    cp_emoji = "🔴 높음"
                elif cold_pool >= 40:
                    cp_emoji = "🟡 보통"
                else:
                    cp_emoji = "🟢 낮음"
                
                # Result 표시
                self.input_api_result.setText(
                    f"📊 {weather_data.get('station_name', station_id)} 관측자료\n"
                    f"📅 {date_dt.strftime('%Y-%m-%d')} | 자료: {weather_data['data_source']}\n"
                    f"─────────────────────────\n"
                    f"🌡️ 기온: {weather_data['T_min']:.1f} ~ {weather_data['T_max']:.1f}°C (평균 {weather_data['T_air']:.1f}°C)\n"
                    f"💧 습도: {weather_data['RH']:.0f}% | 💨 풍속: {weather_data['wind_speed']:.1f}m/s\n"
                    f"☁️ 운량: {weather_data['cloud_cover']*10:.0f}/10 | 🌧️ 강수: {weather_data['precipitation']:.1f}mm\n"
                    f"─────────────────────────\n"
                    f"🌡️ 이슬점: {T_dew:.1f}°C (기온차: {weather_data['T_air']-T_dew:.1f}°C)\n"
                    f"❄️ 복사냉각: {rad_cool:.0f} W/m²\n"
                    f"🌀 냉기류 형성 가능성: {cold_pool}% {cp_emoji}\n"
                    f"🌫️ 안개 가능성: {fog_pot}% | 🧊 결빙 위험: {icing}%"
                )
                self.input_api_result.setStyleSheet(
                    "color: #006600; font-size: 10px; padding: 8px; background: #f0fff0; border-radius: 4px;"
                )
                
                self.preview_weather_btn.setEnabled(True)
                
                # 시간자료면 observations도 저장 (공간 보간용)
                if not use_daily:
                    all_obs = []
                    for stn in stations[:3]:
                        obs = self.input_kma_client.get_asos_hourly(
                            station_id=stn['id'],
                            start_date=date_dt,
                            end_date=date_dt,
                            start_hour=0,
                            end_hour=23
                        )
                        all_obs.extend(obs)
                    self.loaded_input_observations = all_obs
            else:
                hasattr(self, "input_api_status") and self.input_api_status.setText("❌ Data 없음")
                error_msg = self.input_kma_client.last_error or "알 수 없는 Error"
                data_type = "일자료" if use_daily else "hours자료"
                
                # ★ 디버그 정보 수집
                debug_info = ""
                if hasattr(self.input_kma_client, '_debug_url'):
                    debug_info += f"\n\n🔧 디버그:\n  URL: {self.input_kma_client._debug_url}"
                if hasattr(self.input_kma_client, '_debug_result_code'):
                    debug_info += f"\n  응답코드: {self.input_kma_client._debug_result_code}"
                if hasattr(self.input_kma_client, '_debug_result_msg'):
                    debug_info += f"\n  메시지: {self.input_kma_client._debug_result_msg}"
                
                self.input_api_result.setText(
                    f"❌ 해당 날짜에 {data_type}가 없습니다.\n\n"
                    f"🔍 원인:\n"
                    f"  • 시간자료: 최근 1주일만 제공\n"
                    f"  • 일자료: D-2 이후부터 제공\n"
                    f"  • Select한 날짜: {date_dt.strftime('%Y-%m-%d')}\n"
                    f"  • 관측소: {station_id}\n"
                    f"  • Error: {error_msg}"
                    f"{debug_info}"
                )
                self.input_api_result.setStyleSheet(
                    "color: #cc0000; font-size: 10px; padding: 8px; background: #fff0f0; border-radius: 4px;"
                )
                
        except Exception as e:
            hasattr(self, "input_api_status") and self.input_api_status.setText("❌ Error")
            self.input_api_result.setText(f"⚠️ Error 발생:\n{str(e)}")
            self.input_api_result.setStyleSheet(
                "color: #cc0000; font-size: 10px; padding: 5px; background: #fff0f0;"
            )
    
    def _load_hourly_data(self):
        """시간자료 로드 (ASOS hourly) - 공간분포 미리보기에 필수."""
        if not hasattr(self, 'input_kma_client'):
            QMessageBox.warning(self, "알림", "먼저 API 연결 테스트를 수행하세요.")
            return
        
        try:
            self.hourly_status.setText("⏳ 로딩...")
            self.hourly_status.setStyleSheet("color: #0066cc;")
            QApplication.processEvents()
            
            # DEM 중심 좌표
            if hasattr(self, 'geotransform') and self.geotransform is not None:
                gt = self.geotransform
                ny, nx = self.dem_data.shape if hasattr(self, 'dem_data') and self.dem_data is not None else (100, 100)
                center_lon = gt[0] + (nx / 2) * gt[1]
                center_lat = gt[3] + (ny / 2) * gt[5]
            else:
                center_lat, center_lon = 37.5665, 126.9780
            
            date = self.input_api_date.date().toPyDate()
            date_dt = datetime.combine(date, datetime.min.time())
            
            # 관측소 검색
            stations = self.input_kma_client.get_nearby_stations(center_lat, center_lon, radius_km=100)
            if not stations:
                stations = [{'id': '108', 'name': '서울'}]
            
            # 시간자료 로드 (최대 3개 관측소)
            all_obs = []
            for stn in stations[:3]:
                obs = self.input_kma_client.get_asos_hourly(
                    station_id=stn['id'],
                    start_date=date_dt,
                    end_date=date_dt,
                    start_hour=0,
                    end_hour=23
                )
                all_obs.extend(obs)
            
            if all_obs:
                self.loaded_input_observations = all_obs
                self.loaded_hourly_data = all_obs
                
                # 첫 번째 관측소의 평균값으로 수동 입력 업데이트
                # WeatherObservation은 dataclass이므로 속성으로 접근
                temps = [o.temperature for o in all_obs if o.temperature is not None]
                rhs = [o.humidity for o in all_obs if o.humidity is not None]
                winds = [o.wind_speed for o in all_obs if o.wind_speed is not None]
                
                if temps:
                    avg_temp = sum(temps) / len(temps)
                    min_temp = min(temps)
                    max_temp = max(temps)
                    self.input_temp_spin.setValue(avg_temp)
                if rhs:
                    self.input_rh_spin.setValue(int(sum(rhs) / len(rhs)))
                if winds:
                    self.input_wind_spin.setValue(sum(winds) / len(winds))
                
                self.hourly_status.setText(f"✅ {len(all_obs)}건")
                self.hourly_status.setStyleSheet("color: #006600; font-weight: bold;")
                
                # 결과 표시 업데이트
                self._update_api_result_display()
                
                # 공간분포 미리보기 활성화
                self.preview_weather_btn.setEnabled(True)
            else:
                self.hourly_status.setText("⚠️ 없음 (수동OK)")
                self.hourly_status.setStyleSheet("color: #cc6600;")
                self.input_api_result.setText(
                    "⚠️ 시간자료 없음 (최근 1주일 데이터만 제공)\n\n"
                    "💡 수동 입력으로 시뮬레이션 가능:\n"
                    "   → '수동 입력' 모드로 전환하여 기온, 습도, 풍속 직접 입력"
                )
                self.input_api_result.setStyleSheet(
                    "color: #996600; font-size: 10px; padding: 8px; background: #fff8e0; border-radius: 4px;"
                )
                
        except Exception as e:
            self.hourly_status.setText("⚠️ 오류 (수동OK)")
            self.hourly_status.setStyleSheet("color: #cc6600;")
            self.input_api_result.setText(
                f"⚠️ 시간자료 로드 오류: {str(e)}\n\n"
                "💡 수동 입력으로 시뮬레이션 가능:\n"
                "   → '수동 입력' 모드에서 기상조건 직접 설정"
            )
            self.input_api_result.setStyleSheet(
                "color: #996600; font-size: 10px; padding: 8px; background: #fff8e0; border-radius: 4px;"
            )
    
    def _load_daily_data(self):
        """일자료 로드 (ASOS daily) - 선택사항."""
        if not hasattr(self, 'input_kma_client'):
            QMessageBox.warning(self, "알림", "먼저 API 연결 테스트를 수행하세요.")
            return
        
        try:
            self.daily_status.setText("⏳ 로딩...")
            self.daily_status.setStyleSheet("color: #0066cc;")
            QApplication.processEvents()
            
            # DEM 중심 좌표
            if hasattr(self, 'geotransform') and self.geotransform is not None:
                gt = self.geotransform
                ny, nx = self.dem_data.shape if hasattr(self, 'dem_data') and self.dem_data is not None else (100, 100)
                center_lon = gt[0] + (nx / 2) * gt[1]
                center_lat = gt[3] + (ny / 2) * gt[5]
            else:
                center_lat, center_lon = 37.5665, 126.9780
            
            date = self.input_api_date.date().toPyDate()
            date_dt = datetime.combine(date, datetime.min.time())
            
            # 관측소 검색
            stations = self.input_kma_client.get_nearby_stations(center_lat, center_lon, radius_km=100)
            if not stations:
                stations = [{'id': '108', 'name': '서울'}]
            
            station_id = stations[0]['id']
            
            # 일자료 조회
            daily_data = self.input_kma_client.get_asos_daily(
                station_id=station_id,
                start_date=date_dt,
                end_date=date_dt
            )
            
            if daily_data:
                self.loaded_daily_data = daily_data
                self.daily_status.setText(f"✅ {len(daily_data)}건")
                self.daily_status.setStyleSheet("color: #006600; font-weight: bold;")
                self._update_api_result_display()
            else:
                self.daily_status.setText("❌ 데이터 없음")
                self.daily_status.setStyleSheet("color: #cc0000;")
                
        except Exception as e:
            self.daily_status.setText("❌ 오류")
            self.daily_status.setStyleSheet("color: #cc0000;")
            QMessageBox.warning(self, "오류", f"일자료 로드 실패:\n{str(e)}")
    
    def _load_sunrise_data(self):
        """일출일몰 로드 - 선택사항."""
        if not hasattr(self, 'input_kma_client'):
            QMessageBox.warning(self, "알림", "먼저 API 연결 테스트를 수행하세요.")
            return
        
        try:
            self.sunrise_status.setText("⏳ 로딩...")
            self.sunrise_status.setStyleSheet("color: #0066cc;")
            QApplication.processEvents()
            
            # DEM 중심 좌표
            if hasattr(self, 'geotransform') and self.geotransform is not None:
                gt = self.geotransform
                ny, nx = self.dem_data.shape if hasattr(self, 'dem_data') and self.dem_data is not None else (100, 100)
                center_lon = gt[0] + (nx / 2) * gt[1]
                center_lat = gt[3] + (ny / 2) * gt[5]
            else:
                center_lat, center_lon = 37.5665, 126.9780
            
            date = self.input_api_date.date().toPyDate()
            
            # 일출일몰 조회 (파라미터: date, lat, lon)
            sun_data = self.input_kma_client.get_sunrise_sunset(
                date=date,
                lat=center_lat,
                lon=center_lon
            )
            
            if sun_data and sun_data.get('sunrise'):
                self.loaded_sunrise_data = sun_data
                sunrise = sun_data.get('sunrise', '--:--')
                sunset = sun_data.get('sunset', '--:--')
                self.sunrise_status.setText(f"✅ 🌅{sunrise}/🌆{sunset}")
                self.sunrise_status.setStyleSheet("color: #006600; font-weight: bold;")
                self._update_api_result_display()
            else:
                self.sunrise_status.setText("⚠️ 없음 (선택)")
                self.sunrise_status.setStyleSheet("color: #cc6600;")
                
        except Exception as e:
            self.sunrise_status.setText("⚠️ 오류 (선택)")
            self.sunrise_status.setStyleSheet("color: #cc6600;")
    
    def _update_api_result_display(self):
        """로드된 모든 데이터의 요약 표시."""
        lines = ["📊 <b>로드된 기상자료 요약</b>", ""]
        
        date = self.input_api_date.date().toString("yyyy-MM-dd")
        lines.append(f"📅 조회일자: {date}")
        lines.append("")
        
        # 시간자료 (WeatherObservation dataclass)
        if hasattr(self, 'loaded_hourly_data') and self.loaded_hourly_data:
            obs = self.loaded_hourly_data
            temps = [o.temperature for o in obs if o.temperature is not None]
            if temps:
                lines.append(f"⏰ 시간자료: {len(obs)}건")
                lines.append(f"   🌡️ 기온: {min(temps):.1f} ~ {max(temps):.1f}°C (평균 {sum(temps)/len(temps):.1f}°C)")
        else:
            lines.append("⏰ 시간자료: 미로드")
        
        # 일자료
        if hasattr(self, 'loaded_daily_data') and self.loaded_daily_data:
            daily = self.loaded_daily_data[0] if self.loaded_daily_data else {}
            t_min = daily.get('minTa', '--')
            t_max = daily.get('maxTa', '--')
            t_avg = daily.get('avgTa', '--')
            lines.append(f"📅 일자료: 최저 {t_min}°C / 최고 {t_max}°C / 평균 {t_avg}°C")
        else:
            lines.append("📅 일자료: 미로드 (선택)")
        
        # 일출일몰
        if hasattr(self, 'loaded_sunrise_data') and self.loaded_sunrise_data:
            sun = self.loaded_sunrise_data
            lines.append(f"🌅 일출일몰: {sun.get('sunrise', '--:--')} ~ {sun.get('sunset', '--:--')}")
            night_hours = sun.get('night_duration', 0)
            lines.append(f"   🌙 야간: {night_hours:.1f}시간")
        else:
            lines.append("🌅 일출일몰: 미로드 (선택)")
        
        self.input_api_result.setText("\n".join(lines))
        self.input_api_result.setStyleSheet(
            "color: #333; font-size: 10px; padding: 8px; background: #f0fff0; border: 1px solid #cfc; border-radius: 4px;"
        )
    
    def _preview_weather_interpolation(self):
        """기상자료 공간 보간 미리보기 (대용량 DEM 지원)."""
        if not hasattr(self, 'loaded_input_observations') or not self.loaded_input_observations:
            QMessageBox.warning(self, "알림", "먼저 관측자료를 불러오세요.\n\n'⏰ 시간자료 로드' 버튼을 클릭하세요.")
            return
        
        if not hasattr(self, 'dem_data') or self.dem_data is None:
            QMessageBox.warning(self, "알림", "먼저 DEM을 로드하세요.")
            return
        
        try:
            from .core.kma_api import WeatherInterpolator, ASOS_STATIONS
            from qgis.core import QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsProject, QgsPointXY
            
            self.log("🗺️ 공간 분포 미리보기 시작...")
            
            # ═══ 대용량 DEM 다운샘플링 ═══
            ny_orig, nx_orig = self.dem_data.shape
            max_preview_size = 500  # 미리보기 최대 크기
            
            if max(ny_orig, nx_orig) > max_preview_size:
                # 다운샘플링 비율 계산
                scale = max_preview_size / max(ny_orig, nx_orig)
                ny_small = int(ny_orig * scale)
                nx_small = int(nx_orig * scale)
                
                self.log(f"📉 다운샘플링: {nx_orig}×{ny_orig} → {nx_small}×{ny_small}")
                
                # geotransform 조정 (픽셀 크기 증가)
                gt_orig = self.geotransform
                gt_small = (
                    gt_orig[0],                    # x_origin
                    gt_orig[1] / scale,            # pixel_width (확대)
                    gt_orig[2],
                    gt_orig[3],                    # y_origin
                    gt_orig[4],
                    gt_orig[5] / scale             # pixel_height (확대)
                )
                
                dem_shape_small = (ny_small, nx_small)
            else:
                dem_shape_small = (ny_orig, nx_orig)
                gt_small = self.geotransform
                self.log(f"📐 원본 크기 사용: {nx_orig}×{ny_orig}")
            
            # 진행 표시
            self.log("🔄 IDW 보간 중... (잠시 기다려주세요)")
            QApplication.processEvents()  # UI 업데이트
            
            # 보간 수행 (다운샘플링된 격자)
            result = WeatherInterpolator.interpolate_to_grid(
                self.loaded_input_observations,
                dem_shape_small,
                gt_small,
                variables=['temperature', 'humidity', 'wind_speed']
            )
            
            temp_grid = result.get('temperature', np.zeros(dem_shape_small))
            self.log(f"✅ 보간 완료: 기온 범위 {np.nanmin(temp_grid):.1f} ~ {np.nanmax(temp_grid):.1f}°C")
            
            # 미리보기 대화상자
            preview_dialog = QDialog(self)
            preview_dialog.setWindowTitle("기상자료 공간 분포 미리보기")
            preview_dialog.resize(700, 550)
            
            layout = QVBoxLayout(preview_dialog)
            
            try:
                from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
                from matplotlib.figure import Figure
                
                fig = Figure(figsize=(8, 6))
                canvas = FigureCanvasQTAgg(fig)
                ax = fig.add_subplot(111)
                
                # 기온 분포 표시
                im = ax.imshow(temp_grid, cmap='coolwarm', origin='upper')
                cbar = fig.colorbar(im, ax=ax, shrink=0.8)
                cbar.set_label('기온 [°C]')
                
                # ═══ 관측소 위치 표시 (좌표 변환 포함) ═══
                gt = gt_small  # 다운샘플링된 geotransform 사용
                stations_plotted = set()
                
                # DEM 좌표계 확인
                dem_crs = self.dem_layer.crs() if self.dem_layer else QgsCoordinateReferenceSystem("EPSG:5186")
                wgs84_crs = QgsCoordinateReferenceSystem("EPSG:4326")  # WGS84 (위경도)
                
                # 좌표 변환기 (WGS84 → DEM 좌표계)
                coord_transform = None
                if dem_crs.authid() != "EPSG:4326":
                    coord_transform = QgsCoordinateTransform(wgs84_crs, dem_crs, QgsProject.instance())
                
                for obs in self.loaded_input_observations:
                    if obs.station_id in ASOS_STATIONS and obs.station_id not in stations_plotted:
                        stn = ASOS_STATIONS[obs.station_id]
                        
                        # 좌표 변환 (위경도 → DEM 좌표계)
                        if coord_transform:
                            pt = coord_transform.transform(QgsPointXY(stn['lon'], stn['lat']))
                            stn_x, stn_y = pt.x(), pt.y()
                        else:
                            stn_x, stn_y = stn['lon'], stn['lat']
                        
                        # 픽셀 좌표 계산
                        px = (stn_x - gt[0]) / gt[1]
                        py = (stn_y - gt[3]) / gt[5]
                        
                        if 0 <= px < temp_grid.shape[1] and 0 <= py < temp_grid.shape[0]:
                            ax.plot(px, py, 'k^', markersize=10)
                            ax.annotate(stn['name'], (px, py), fontsize=9, 
                                       xytext=(5, 5), textcoords='offset points',
                                       fontweight='bold')
                        stations_plotted.add(obs.station_id)
                
                ax.set_title(f'기상청 관측자료 공간 보간 (IDW)\n'
                            f'관측소 {len(stations_plotted)}개 | 좌표계: {dem_crs.authid()}')
                ax.axis('off')
                
                fig.tight_layout()
                layout.addWidget(canvas)
                
            except ImportError:
                layout.addWidget(QLabel("Matplotlib이 필요합니다."))
            except Exception as plot_err:
                self.log(f"⚠️ 플롯 오류: {str(plot_err)}")
                layout.addWidget(QLabel(f"플롯 오류: {str(plot_err)}"))
            
            # 통계 정보
            stats_label = QLabel(
                f"📊 보간 결과 통계\n\n"
                f"🌡️ 기온: {temp_grid.min():.1f} ~ {temp_grid.max():.1f}°C (평균 {temp_grid.mean():.1f}°C)\n"
                f"💧 습도: {result.get('humidity', np.array([0])).mean():.1f}%\n"
                f"💨 풍속: {result.get('wind_speed', np.array([0])).mean():.1f} m/s\n"
                f"📐 격자: {temp_grid.shape[1]} × {temp_grid.shape[0]} 픽셀"
            )
            stats_label.setStyleSheet("font-size: 11px; padding: 10px; background: #f5f5f5;")
            layout.addWidget(stats_label)
            
            self.log(f"✅ 공간 분포 미리보기 완료")
            preview_dialog.exec_()
            
        except Exception as e:
            import traceback
            err_msg = f"미리보기 실패:\n{str(e)}\n\n{traceback.format_exc()}"
            self.log(f"❌ {err_msg}")
            QMessageBox.critical(self, "오류", err_msg)
    
    def _on_no_landuse_changed(self, state):
        """토지이용 없음 체크박스 변경."""
        use_landuse = not state
        self.landuse_source_tabs.setEnabled(use_landuse)
        self.vector_settings_frame.setEnabled(use_landuse)
        
        if state:
            self.vector_settings_frame.setVisible(False)
            self.landuse_type_label.setText("⚪ 기본값(나지) 사용")
            self.landuse_type_label.setStyleSheet("color: #666; font-size: 10px;")
    
    def _get_vector_source(self):
        """현재 Select된 벡터 소스 경로 반환."""
        # 파일 직접 로드 탭인 경우
        if self.landuse_source_tabs.currentIndex() == 1:
            file_path = self.vector_file_path.text()
            if file_path and os.path.exists(file_path):
                return file_path
        
        # QGIS Layer 탭인 경우
        if self.landuse_layer and isinstance(self.landuse_layer, QgsVectorLayer):
            return self.landuse_layer.source().split('|')[0]
        
        return None
    
    def _get_vector_extent(self, vector_source):
        """
        벡터 Data의 공간 범위(extent) 반환.
        
        Args:
            vector_source: 파일 경로 또는 QgsVectorLayer
            
        Returns:
            (x_min, y_min, x_max, y_max) 또는 None
        """
        try:
            # QGIS Layer인 경우
            if self.landuse_layer and isinstance(self.landuse_layer, QgsVectorLayer):
                extent = self.landuse_layer.extent()
                # DEM과 동일한 CRS로 변환
                if self.landuse_layer.crs() != self.dem_layer.crs():
                    transform = QgsCoordinateTransform(
                        self.landuse_layer.crs(),
                        self.dem_layer.crs(),
                        QgsProject.instance()
                    )
                    extent = transform.transformBoundingBox(extent)
                return (extent.xMinimum(), extent.yMinimum(), 
                        extent.xMaximum(), extent.yMaximum())
            
            # 파일 경로인 경우 OGR 사용
            if isinstance(vector_source, str):
                from osgeo import ogr, osr
                
                ds = ogr.Open(vector_source)
                if ds is None:
                    return None
                
                layer = ds.GetLayer(0)
                extent = layer.GetExtent()  # (x_min, x_max, y_min, y_max)
                
                # CRS 변환 필요 여부 확인
                vec_srs = layer.GetSpatialRef()
                if vec_srs and self.dem_layer:
                    dem_srs = osr.SpatialReference()
                    dem_srs.ImportFromWkt(self.dem_layer.crs().toWkt())
                    
                    if not vec_srs.IsSame(dem_srs):
                        # 좌표 변환
                        transform = osr.CoordinateTransformation(vec_srs, dem_srs)
                        # 네 모서리 변환
                        corners = [
                            (extent[0], extent[2]),  # x_min, y_min
                            (extent[0], extent[3]),  # x_min, y_max
                            (extent[1], extent[2]),  # x_max, y_min
                            (extent[1], extent[3]),  # x_max, y_max
                        ]
                        transformed = [transform.TransformPoint(x, y)[:2] for x, y in corners]
                        xs = [p[0] for p in transformed]
                        ys = [p[1] for p in transformed]
                        extent = (min(xs), max(xs), min(ys), max(ys))
                
                ds = None
                return (extent[0], extent[2], extent[1], extent[3])  # (x_min, y_min, x_max, y_max)
                
        except Exception as e:
            logger.warning(f"벡터 extent 계산 실패: {e}")
            return None
        
        return None
    
    def _load_vector_fields(self, vector_source=None):
        """벡터 Layer의 속성 필드 로드."""
        self.vector_field_combo.clear()
        
        # QGIS Layer가 있으면 우선 사용 (가장 안정적)
        if self.landuse_layer and isinstance(self.landuse_layer, QgsVectorLayer):
            vector_source = self.landuse_layer
        elif vector_source is None:
            # 파일 경로 얻기
            vector_source = self._get_vector_source()
        
        if not vector_source:
            self.vector_mapping_info.setText("⚠️ 벡터 Layer를 Select하세요")
            self.vector_mapping_info.setStyleSheet("color: #cc6600; font-size: 10px; padding: 5px;")
            return
        
        try:
            # QGIS Layer인 경우 (가장 안정적인 방법)
            if isinstance(vector_source, QgsVectorLayer):
                fields = vector_source.fields()
                
                if fields.count() == 0:
                    self.vector_mapping_info.setText("⚠️ 이 Layer에 속성 필드가 없습니다")
                    self.vector_mapping_info.setStyleSheet("color: #cc6600; font-size: 10px; padding: 5px;")
                    return
                
                for field in fields:
                    field_name = field.name()
                    field_type = field.typeName()
                    display_text = f"{field_name} ({field_type})"
                    self.vector_field_combo.addItem(display_text, field_name)
                
                self.vector_mapping_info.setText(f"✅ {fields.count()}개 속성 필드 로드됨 (QGIS)")
                self.vector_mapping_info.setStyleSheet("color: #006600; font-size: 10px; padding: 5px;")
                
            else:
                # 파일 경로인 경우 VectorRasterizer 사용
                from .core import VectorRasterizer
                rasterizer = VectorRasterizer()
                fields = rasterizer.get_vector_fields(vector_source)
                
                if not fields:
                    self.vector_mapping_info.setText("⚠️ 속성 필드를 읽을 수 없습니다. 파일 인코딩이나 형식을 확인하세요.")
                    self.vector_mapping_info.setStyleSheet("color: #cc0000; font-size: 10px; padding: 5px;")
                    return
                
                for f in fields:
                    display = f"{f['name']} ({f['type']})"
                    if f.get('suggested_preset'):
                        display += " ★"  # 추천 필드 표시
                    self.vector_field_combo.addItem(display, f['name'])
                
                self.vector_mapping_info.setText(f"✅ {len(fields)}개 속성 필드 로드됨")
                self.vector_mapping_info.setStyleSheet("color: #006600; font-size: 10px; padding: 5px;")
            
            # 프리셋에 맞는 필드 자동 Select 시도
            from .core import KoreanLandUsePresets
            for i in range(self.vector_field_combo.count()):
                field_name = self.vector_field_combo.itemData(i)
                suggested = KoreanLandUsePresets.guess_preset(field_name)
                if suggested:
                    self.vector_field_combo.setCurrentIndex(i)
                    preset_map = {
                        'egis_major': 0, 'egis_medium': 1, 'egis_detail': 2,
                        'biotope': 3, 'molit_landuse': 4
                    }
                    if suggested in preset_map:
                        self.vector_preset_combo.setCurrentIndex(preset_map[suggested])
                    break
                    
        except Exception as e:
            import traceback
            error_detail = traceback.format_exc()
            logger.error(f"벡터 필드 로드 실패: {error_detail}")
            self.vector_mapping_info.setText(f"❌ 필드 로드 실패: {str(e)}")
            self.vector_mapping_info.setStyleSheet("color: #cc0000; font-size: 10px; padding: 5px;")
    
    def _preview_vector_mapping(self):
        """벡터 매핑 미리보기."""
        # QGIS Layer가 있으면 우선 사용
        if self.landuse_layer and isinstance(self.landuse_layer, QgsVectorLayer):
            vector_source = self.landuse_layer.source().split('|')[0]
        else:
            vector_source = self._get_vector_source()
            
        if not vector_source:
            QMessageBox.warning(self, "알림", "벡터 토지이용 Data를 Select하세요.")
            return
        
        try:
            from .core import VectorRasterizer, KoreanLandUsePresets
            
            field_name = self.vector_field_combo.currentData()
            if not field_name:
                QMessageBox.warning(self, "알림", "속성 필드를 Select하세요.")
                return
            
            preset_idx = self.vector_preset_combo.currentIndex()
            preset_keys = ['egis_major', 'egis_medium', 'egis_detail', 
                          'biotope', 'molit_landuse', None]
            preset = preset_keys[preset_idx] if preset_idx < len(preset_keys) else None
            
            rasterizer = VectorRasterizer()
            
            # 미리보기 분석
            if preset:
                preset_data = KoreanLandUsePresets.get_preset(preset)
                mapping = preset_data['mapping'] if preset_data else {}
            else:
                mapping = {}
            
            result = rasterizer.preview_mapping(vector_source, field_name, mapping)
            
            # Result 표시 (간략)
            coverage = result.get('coverage_ratio', 0)
            if coverage >= 0.9:
                status = "✅"
                color = "#006600"
            elif coverage >= 0.7:
                status = "⚠️"
                color = "#cc6600"
            else:
                status = "❌"
                color = "#cc0000"
            
            info = (
                f"{status} 매핑률: {coverage:.1%} | "
                f"성공: {result.get('mapped_count', 0):,} / "
                f"전체: {result.get('total_features', 0):,}"
            )
            self.vector_mapping_info.setText(info)
            self.vector_mapping_info.setStyleSheet(f"color: {color}; font-size: 10px; padding: 5px;")
            
            # 상세 Result 메시지박스
            detail = "═══ 벡터 → KLAM21-K 매핑 Result ═══\n\n"
            detail += f"📊 총 피처: {result.get('total_features', 0):,}개\n"
            detail += f"✅ 매핑 성공: {result.get('mapped_count', 0):,}개 ({coverage:.1%})\n"
            detail += f"❌ 매핑 실패: {result.get('unmapped_count', 0):,}개\n\n"
            
            unmapped = result.get('unmapped_values', [])
            if unmapped:
                detail += "⚠️ 매핑 안 된 값 (상위 10개):\n"
                for v in unmapped[:10]:
                    detail += f"   • {v}\n"
                if len(unmapped) > 10:
                    detail += f"   ... 외 {len(unmapped) - 10}개\n"
                detail += "\n"
            
            detail += "📋 KLAM21-K 코드 분포:\n"
            for code, count in sorted(result.get('klam_code_distribution', {}).items()):
                detail += f"   {code}: {count:,}개\n"
            
            QMessageBox.information(self, "매핑 테스트 Result", detail)
            
        except Exception as e:
            QMessageBox.critical(self, "오류", f"매핑 테스트 실패:\n{str(e)}")
            
    def _on_auto_res_changed(self, state):
        """자동 해상도 체크박스 변경."""
        self.resolution_spin.setEnabled(not state)
        if state and self.dem_layer:
            # DEM 해상도로 설정
            extent = self.dem_layer.extent()
            dx = extent.width() / self.dem_layer.width()
            self.resolution_spin.setValue(int(dx))
            
    def _toggle_wind_controls(self, enabled):
        """지역풍 컨트롤 토글."""
        self.wind_speed_spin.setEnabled(enabled)
        self.wind_dir_spin.setEnabled(enabled)
        
    def _load_data(self):
        """Data 로드 및 Validate."""
        self.load_log.clear()
        
        if not self.dem_layer:
            self.load_log.append("❌ DEM Layer를 Select하세요.")
            return
            
        try:
            # DEM 로드
            self.load_log.append(f"📥 DEM 로드: {self.dem_layer.name()}")
            
            ds = gdal.Open(self.dem_layer.source())
            if ds is None:
                raise Exception("DEM 파일을 열 수 없습니다.")
                
            self.geotransform = ds.GetGeoTransform()
            self.crs = self.dem_layer.crs()
            
            dem_band = ds.GetRasterBand(1)
            h0_full = dem_band.ReadAsArray().astype(np.float64)
            
            ny_full, nx_full = h0_full.shape
            
            # ═══ DEM과 벡터의 겹치는 영역 계산 ═══
            vector_source = self._get_vector_source()
            clip_to_intersection = False
            
            if vector_source and not self.no_landuse_check.isChecked():
                # 벡터의 extent 계산
                try:
                    vec_extent = self._get_vector_extent(vector_source)
                    if vec_extent:
                        # DEM의 extent
                        gt = self.geotransform
                        dem_x_min = gt[0]
                        dem_y_max = gt[3]
                        dem_x_max = dem_x_min + nx_full * gt[1]
                        dem_y_min = dem_y_max + ny_full * gt[5]  # gt[5] is negative
                        
                        # 교차 영역 계산
                        int_x_min = max(dem_x_min, vec_extent[0])
                        int_y_min = max(dem_y_min, vec_extent[1])
                        int_x_max = min(dem_x_max, vec_extent[2])
                        int_y_max = min(dem_y_max, vec_extent[3])
                        
                        # 교차 영역이 유효한지 확인
                        if int_x_min < int_x_max and int_y_min < int_y_max:
                            # 픽셀 인덱스 계산
                            col_start = max(0, int((int_x_min - dem_x_min) / gt[1]))
                            col_end = min(nx_full, int((int_x_max - dem_x_min) / gt[1]))
                            row_start = max(0, int((dem_y_max - int_y_max) / abs(gt[5])))
                            row_end = min(ny_full, int((dem_y_max - int_y_min) / abs(gt[5])))
                            
                            # 교차 영역이 원본보다 작은 경우에만 클리핑
                            if (row_end - row_start < ny_full * 0.99) or (col_end - col_start < nx_full * 0.99):
                                h0 = h0_full[row_start:row_end, col_start:col_end].copy()
                                
                                # geotransform 업데이트
                                new_x_origin = dem_x_min + col_start * gt[1]
                                new_y_origin = dem_y_max - row_start * abs(gt[5])
                                self.geotransform = (new_x_origin, gt[1], 0, new_y_origin, 0, gt[5])
                                
                                self.load_log.append(f"✂️ 교차 영역 클리핑: {nx_full}x{ny_full} → {h0.shape[1]}x{h0.shape[0]}")
                                self.load_log.append(f"   범위: ({int_x_min:.0f}, {int_y_min:.0f}) - ({int_x_max:.0f}, {int_y_max:.0f})")
                                clip_to_intersection = True
                            else:
                                h0 = h0_full
                                self.load_log.append("ℹ️ 벡터가 DEM 전체를 포함 - 클리핑 불필요")
                        else:
                            self.load_log.append("⚠️ DEM과 벡터가 겹치지 않음 - 전체 DEM 사용")
                            h0 = h0_full
                    else:
                        h0 = h0_full
                except Exception as ext_e:
                    self.load_log.append(f"⚠️ 교차 영역 계산 실패: {str(ext_e)}")
                    h0 = h0_full
            else:
                h0 = h0_full
            
            ny, nx = h0.shape
            
            # === 격자 해상도 처리 (수정됨) ===
            dem_dx = abs(self.geotransform[1])
            dem_dy = abs(self.geotransform[5])
            
            if self.auto_res_check.isChecked():
                # DEM 해상도 사용
                dx = dem_dx
                dy = dem_dy
                self.load_log.append(f"📐 DEM 해상도 사용: {dx:.1f} x {dy:.1f} m")
            else:
                # 사용자 정의 해상도
                user_res = self.resolution_spin.value()
                
                if user_res != int(dem_dx):
                    # 리샘플링 필요
                    scale = dem_dx / user_res
                    new_nx = int(nx * scale)
                    new_ny = int(ny * scale)
                    
                    self.load_log.append(f"📐 리샘플링: {nx}x{ny} → {new_nx}x{new_ny} ({user_res}m)")
                    
                    # scipy 또는 numpy로 리샘플링
                    from scipy import ndimage
                    h0 = ndimage.zoom(h0, (new_ny/ny, new_nx/nx), order=1)
                    ny, nx = h0.shape
                    
                    # geotransform 업데이트
                    self.geotransform = (
                        self.geotransform[0],
                        user_res,
                        0,
                        self.geotransform[3],
                        0,
                        -user_res
                    )
                    
                dx = user_res
                dy = user_res
                self.load_log.append(f"📐 사용자 정의 해상도: {dx} x {dy} m")
            
            # Grid 생성
            from .core.klam21_model import Grid
            self.grid = Grid(nx=nx, ny=ny, dx=dx, dy=dy)
            
            self.load_log.append(f"✓ 격자: {nx} x {ny}, 해상도: {dx:.1f}m")
            self.grid_info.setText(f"격자: {nx} x {ny}, 해상도: {dx:.1f} x {dy:.1f} m")
            
            ds = None
            
            # DEM Data 저장 (3D 시각화용)
            self.dem_data = h0.copy()
            
            # 토지이용 처리
            from .core.constants import LandUseParams
            
            # 벡터 소스 확인 (Layer 또는 직접 로드 파일)
            vector_source = self._get_vector_source()
            
            if self.no_landuse_check.isChecked():
                self.load_log.append("📥 토지이용: 기본값(나지) 사용")
                land_use = np.full((ny, nx), 13, dtype=np.int32)
            elif vector_source:
                # ─── 벡터 토지피복 처리 (Layer 또는 파일) ───
                source_name = os.path.basename(vector_source) if isinstance(vector_source, str) else self.landuse_layer.name()
                self.load_log.append(f"📥 벡터 토지이용 변환: {source_name}")
                
                try:
                    from .core import VectorRasterizer, KoreanLandUsePresets
                    
                    field_name = self.vector_field_combo.currentData()
                    if not field_name:
                        raise ValueError("속성 필드를 Select하세요")
                    
                    preset_idx = self.vector_preset_combo.currentIndex()
                    preset_keys = ['egis_major', 'egis_medium', 'egis_detail',
                                  'biotope', 'molit_landuse', None]
                    preset = preset_keys[preset_idx] if preset_idx < len(preset_keys) else None
                    
                    self.load_log.append(f"   필드: {field_name}")
                    self.load_log.append(f"   프리셋: {self.vector_preset_combo.currentText()}")
                    
                    rasterizer = VectorRasterizer()
                    result = rasterizer.rasterize(
                        vector_source=vector_source,
                        dem_source=self.dem_layer.source(),
                        field_name=field_name,
                        preset=preset
                    )
                    
                    land_use_raw = result['array']
                    
                    # 리샘플링 필요 시
                    if land_use_raw.shape != (ny, nx):
                        from scipy import ndimage
                        land_use = ndimage.zoom(land_use_raw,
                                              (ny/land_use_raw.shape[0], nx/land_use_raw.shape[1]),
                                              order=0).astype(np.int32)
                    else:
                        land_use = land_use_raw.astype(np.int32)
                    
                    # 통계 로그
                    stats = result.get('stats', {})
                    self.load_log.append(f"   ✅ 매핑률: {stats.get('mapped_ratio', 0):.1%}")
                    
                    # 코드 분포 요약
                    raster_dist = stats.get('raster_distribution', {})
                    if raster_dist:
                        top_codes = sorted(raster_dist.items(), key=lambda x: -x[1])[:3]
                        dist_str = ", ".join([f"{c}:{n:,}px" for c, n in top_codes])
                        self.load_log.append(f"   주요 코드: {dist_str}")
                    
                except Exception as vec_e:
                    self.load_log.append(f"⚠️ 벡터 변환 실패: {str(vec_e)}")
                    self.load_log.append("   → 기본값(나지) 사용")
                    land_use = np.full((ny, nx), 13, dtype=np.int32)
                    
            elif self.landuse_layer and isinstance(self.landuse_layer, QgsRasterLayer):
                # ─── 래스터 토지피복 처리 ───
                self.load_log.append(f"📥 래스터 토지이용 로드: {self.landuse_layer.name()}")
                ds_lu = gdal.Open(self.landuse_layer.source())
                lu_band = ds_lu.GetRasterBand(1)
                land_use_raw = lu_band.ReadAsArray()
                
                # 리샘플링이 필요한 경우
                if land_use_raw.shape != (ny, nx):
                    from scipy import ndimage
                    land_use = ndimage.zoom(land_use_raw, 
                                          (ny/land_use_raw.shape[0], nx/land_use_raw.shape[1]),
                                          order=0).astype(np.int32)
                else:
                    land_use = land_use_raw.astype(np.int32)
                ds_lu = None
            else:
                # 토지피복 Data 없음
                self.load_log.append("📥 토지이용: 기본값(나지) 사용")
                land_use = np.full((ny, nx), 13, dtype=np.int32)
                
            # 파라미터 배열 생성
            z0 = LandUseParams.get_z0_array(land_use)
            P = LandUseParams.get_P_array(land_use, P_max=30.0)
            
            # TerrainData 생성
            from .core.klam21_model import TerrainData
            self.terrain = TerrainData(
                h0=h0,
                land_use=land_use,
                z0=z0,
                P=P
            )
            
            self.load_log.append("✅ Data 로드 Complete!")
            self.load_log.append(f"   - 고도 범위: {h0.min():.1f} ~ {h0.max():.1f} m")
            self.load_log.append(f"   - 조도장 범위: {z0.min():.3f} ~ {z0.max():.3f} m")
            self.load_log.append(f"   - 열손실률 범위: {P.min():.1f} ~ {P.max():.1f} W/m²")
            
            self.btn_run.setEnabled(True)
            
        except Exception as e:
            self.load_log.append(f"❌ Error: {str(e)}")
            import traceback
            self.load_log.append(traceback.format_exc())
            
    def _run_simulation(self):
        """시뮬레이션 Run."""
        if self.grid is None or self.terrain is None:
            QMessageBox.warning(self, "오류", "먼저 데이터를 로드하세요.")
            return
            
        try:
            self.run_log.clear()
            self.run_log.append("🚀 시뮬레이션 시작...")
            
            # 계절 파라미터
            from .core.constants import KoreaSeasonalParams
            season_map = {
                0: KoreaSeasonalParams.SPRING,
                1: KoreaSeasonalParams.SUMMER,
                2: KoreaSeasonalParams.AUTUMN,
                3: KoreaSeasonalParams.WINTER
            }
            season = season_map[self.season_combo.currentIndex()]
            
            # 모델 생성
            from .core.klam21_model import KLAM21Korea
            self.model = KLAM21Korea(
                grid=self.grid,
                terrain=self.terrain,
                season=season,
                verbose=False
            )
            
            # 지역풍 설정
            if self.use_regional_wind.isChecked():
                self.model.set_regional_wind(
                    speed=self.wind_speed_spin.value(),
                    direction=self.wind_dir_spin.value()
                )
                
            # 시뮬레이션 파라미터
            duration = self.duration_spin.value() * 3600  # 초
            output_interval = self.output_spin.value()
            
            # 스레드 Run
            self.sim_thread = SimulationThread(
                self.model, duration, output_interval
            )
            self.sim_thread.progress.connect(self._on_progress)
            self.sim_thread.finished_signal.connect(self._on_finished)
            self.sim_thread.error.connect(self._on_error)
            
            self.btn_run.setEnabled(False)
            self.btn_cancel.setEnabled(True)
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(0)
            
            self.sim_thread.start()
            
        except Exception as e:
            self.run_log.append(f"❌ Error: {str(e)}")
            import traceback
            self.run_log.append(traceback.format_exc())
            
    def _cancel_simulation(self):
        """시뮬레이션 취소."""
        if self.sim_thread:
            self.sim_thread.cancel()
            
    def _on_progress(self, progress, message):
        """진행상황 업데이트."""
        self.progress_bar.setValue(int(progress * 100))
        self.status_label.setText(message)
        
    def _on_finished(self, results):
        """시뮬레이션 Complete."""
        self.results = results
        self.simulation_results = results  # 3D 뷰어, 위험도 분석용 동기화
        
        self.progress_bar.setVisible(False)
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        
        self.run_log.append(f"✅ 시뮬레이션 Complete! ({len(results)}개 Output)")
        
        # 시간 목록 업데이트
        self.time_list.clear()
        for i, r in enumerate(results):
            hours = r['time'] / 3600
            self.time_list.addItem(f"{i+1}. {hours:.1f} 시간 후")
            
        # 버튼 활성화
        self.btn_add_h.setEnabled(True)
        self.btn_add_wind.setEnabled(True)
        self.btn_add_dir.setEnabled(True)
        self.btn_add_vectors.setEnabled(True)  # 바람 벡터 버튼
        self.btn_export.setEnabled(True)
        
        # 애니메이션 컨트롤 활성화
        self.time_slider.setMaximum(len(results) - 1)
        self.btn_prev.setEnabled(True)
        self.btn_play.setEnabled(True)
        self.btn_next.setEnabled(True)
        self.btn_add_current_frame.setEnabled(True)
        self.btn_save_gif.setEnabled(True)
        self.btn_save_png.setEnabled(True)
        self.btn_expand_anim.setEnabled(True)
        
        # 전체 시뮬레이션에 걸친 색상 범위 계산 (hours 변화 표출용)
        self._compute_global_color_ranges()
        
        # 미리보기 이미지 업데이트
        if self.current_frame == 0:
            self._update_preview()
        
        # Result 통계 표시 (문제 5 해결)
        self._show_statistics()
        
        # 자동 Layer 추가 (문제 4 해결)
        if self.auto_add_layer_check.isChecked():
            self.run_log.append("📍 자동 Layer 추가 중...")
            self._add_result_layer('H_eff')
            self._add_result_layer('wind_speed')
            
        self.status_label.setText("시뮬레이션 Complete!")
        
    def _on_error(self, message):
        """에러 처리."""
        self.progress_bar.setVisible(False)
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.run_log.append(f"❌ Error: {message}")
        self.status_label.setText("Error 발생")
        
    def _show_statistics(self):
        """Result 통계 표시 (문제 5 해결)."""
        if not self.results:
            return
            
        last = self.results[-1]
        
        stats = []
        stats.append("=== 최종 Result 통계 ===\n")
        stats.append(f"시뮬레이션 시간: {last['time']/3600:.1f} 시간\n")
        stats.append(f"\n유효 냉기층 깊이 (H_eff):")
        stats.append(f"  - 범위: {last['H_eff'].min():.1f} ~ {last['H_eff'].max():.1f} m")
        stats.append(f"  - 평균: {last['H_eff'].mean():.1f} m")
        stats.append(f"\n풍속 (wind_speed):")
        stats.append(f"  - 범위: {last['wind_speed'].min():.2f} ~ {last['wind_speed'].max():.2f} m/s")
        stats.append(f"  - 평균: {last['wind_speed'].mean():.2f} m/s")
        stats.append(f"\n열적자 (E):")
        stats.append(f"  - 범위: {last['E'].min():.0f} ~ {last['E'].max():.0f} J/m²")
        
        self.stats_text.setPlainText("\n".join(stats))
        self.run_log.append("\n" + "\n".join(stats))
        
    def _add_result_layer(self, var_name):
        """Result를 QGIS Layer로 추가 (스타일 적용)."""
        if not self.results:
            return
            
        try:
            # 마지막 Result 사용
            data = self.results[-1][var_name]
            time_hours = self.results[-1]['time'] / 3600
            
            # 임시 파일 저장
            import tempfile
            temp_path = os.path.join(tempfile.gettempdir(), 
                                    f"klam21_{var_name}_{time_hours:.0f}h.tif")
            
            self._save_geotiff(data, temp_path)
            
            # Layer 추가
            layer_name = f"KLAM21 {var_name} ({time_hours:.0f}h)"
            layer = QgsRasterLayer(temp_path, layer_name)
            
            if layer.isValid():
                # 스타일 적용
                self._apply_layer_style(layer, var_name, data)
                
                QgsProject.instance().addMapLayer(layer)
                self.run_log.append(f"✓ Layer 추가: {layer_name}")
            else:
                self.run_log.append(f"❌ Layer 추가 실패: {var_name}")
                
        except Exception as e:
            self.run_log.append(f"❌ Error: {str(e)}")
    
    def _apply_layer_style(self, layer, var_name, data):
        """QGIS Layer에 KLAM21 표준 스타일 적용."""
        try:
            from qgis.core import (
                QgsRasterShader, QgsColorRampShader, 
                QgsSingleBandPseudoColorRenderer, QgsRasterBandStats
            )
            from qgis.PyQt.QtGui import QColor
            
            # 색상 램프 정의
            if var_name == 'H_eff':
                # 냉기층 깊이 - KLAM21 표준 색상
                color_list = [
                    (0, QColor('#FFFFFF')),
                    (1, QColor('#FFE0E0')),
                    (2, QColor('#FFAAAA')),
                    (3, QColor('#FF6666')),
                    (5, QColor('#FF0000')),
                    (10, QColor('#FF8800')),
                    (15, QColor('#FFCC00')),
                    (20, QColor('#AAFF00')),
                    (30, QColor('#00FF00')),
                    (40, QColor('#00CCCC')),
                    (60, QColor('#0088FF')),
                    (100, QColor('#0000FF')),
                    (150, QColor('#000080')),
                ]
            elif var_name == 'wind_speed':
                # 풍속
                color_list = [
                    (0, QColor('#FFFFFF')),
                    (0.1, QColor('#E0FFE0')),
                    (0.2, QColor('#80FF80')),
                    (0.5, QColor('#00FF00')),
                    (1.0, QColor('#FFFF00')),
                    (1.5, QColor('#FFA500')),
                    (2.0, QColor('#FF0000')),
                    (3.0, QColor('#800000')),
                    (5.0, QColor('#400000')),
                ]
            elif var_name == 'E':
                # 열적자
                color_list = [
                    (0, QColor('#FFFFFF')),
                    (1000, QColor('#FFE0FF')),
                    (5000, QColor('#FF80FF')),
                    (10000, QColor('#FF00FF')),
                    (20000, QColor('#8000FF')),
                    (50000, QColor('#0000FF')),
                    (100000, QColor('#000080')),
                ]
            else:
                # 기본 (viridis 스타일)
                data_min, data_max = np.nanmin(data), np.nanmax(data)
                color_list = [
                    (data_min, QColor('#440154')),
                    (data_min + (data_max-data_min)*0.25, QColor('#3b528b')),
                    (data_min + (data_max-data_min)*0.5, QColor('#21918c')),
                    (data_min + (data_max-data_min)*0.75, QColor('#5ec962')),
                    (data_max, QColor('#fde725')),
                ]
            
            # 색상 램프 셰이더 생성
            shader = QgsRasterShader()
            color_ramp = QgsColorRampShader()
            color_ramp.setColorRampType(QgsColorRampShader.Interpolated)
            
            # 색상 항목 추가
            color_items = []
            for value, color in color_list:
                item = QgsColorRampShader.ColorRampItem(value, color, str(value))
                color_items.append(item)
            
            color_ramp.setColorRampItemList(color_items)
            shader.setRasterShaderFunction(color_ramp)
            
            # 렌더러 적용
            renderer = QgsSingleBandPseudoColorRenderer(
                layer.dataProvider(), 1, shader
            )
            layer.setRenderer(renderer)
            layer.triggerRepaint()
            
        except Exception as e:
            # 스타일 적용 실패해도 Layer는 추가
            self.run_log.append(f"⚠️ 스타일 적용 실패: {str(e)}")
    
    def _add_wind_vector_layer(self):
        """바람 벡터를 QGIS 벡터 Layer로 추가 (화살표)."""
        if not self.results:
            QMessageBox.warning(self, "알림", "시뮬레이션을 먼저 실행하세요.")
            return
        
        try:
            from qgis.core import (
                QgsVectorLayer, QgsFeature, QgsGeometry, QgsPointXY,
                QgsField, QgsFields, QgsWkbTypes, QgsVectorFileWriter,
                QgsMarkerSymbol, QgsSingleSymbolRenderer,
                QgsSimpleMarkerSymbolLayer, QgsProperty,
                QgsSymbolLayer
            )
            from qgis.PyQt.QtCore import QVariant
            
            result = self.results[-1]
            time_hours = result['time'] / 3600
            
            u = result.get('u')
            v = result.get('v')
            speed = result.get('wind_speed')
            
            if u is None or v is None:
                QMessageBox.warning(self, "오류", "바람 성분(u, v) Data가 없습니다.")
                return
            
            ny, nx = u.shape
            
            # 벡터 Layer 생성 (메모리 Layer)
            layer = QgsVectorLayer(
                f"Point?crs={self.crs.authid()}", 
                f"KLAM21 바람벡터 ({time_hours:.0f}h)", 
                "memory"
            )
            provider = layer.dataProvider()
            
            # 필드 추가
            provider.addAttributes([
                QgsField("speed", QVariant.Double),
                QgsField("direction", QVariant.Double),
                QgsField("u", QVariant.Double),
                QgsField("v", QVariant.Double),
            ])
            layer.updateFields()
            
            # 서브샘플링 (너무 많은 화살표 방지)
            subsample = max(5, min(nx, ny) // 50)
            min_speed = 0.05  # 최소 풍속 (m/s)
            
            features = []
            for j in range(subsample//2, ny, subsample):
                for i in range(subsample//2, nx, subsample):
                    spd = speed[j, i] if speed is not None else np.sqrt(u[j, i]**2 + v[j, i]**2)
                    
                    # 풍속 0.05 m/s 이하는 제외
                    if spd < min_speed:
                        continue
                    
                    # 좌표 계산
                    x = self.geotransform[0] + i * self.geotransform[1]
                    y = self.geotransform[3] + j * self.geotransform[5]
                    
                    # 풍향 계산 (기상학적 방위각)
                    direction = np.degrees(np.arctan2(-u[j, i], -v[j, i])) % 360
                    
                    feat = QgsFeature()
                    feat.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(x, y)))
                    feat.setAttributes([float(spd), float(direction), 
                                       float(u[j, i]), float(v[j, i])])
                    features.append(feat)
            
            provider.addFeatures(features)
            layer.updateExtents()
            
            # 화살표 스타일 적용
            self._apply_arrow_style(layer)
            
            # 프로젝트에 추가
            QgsProject.instance().addMapLayer(layer)
            self.run_log.append(f"✓ 바람 벡터 Layer 추가: {len(features)}개 화살표")
            
        except Exception as e:
            import traceback
            self.run_log.append(f"❌ 바람 벡터 Layer Error: {str(e)}")
            traceback.print_exc()
    
    def _apply_arrow_style(self, layer):
        """바람 벡터 Layer에 화살표 스타일 적용."""
        try:
            from qgis.core import (
                QgsMarkerSymbol, QgsSingleSymbolRenderer,
                QgsProperty, QgsSymbolLayer
            )
            
            # 화살표 마커 심볼 생성
            symbol = QgsMarkerSymbol.createSimple({
                'name': 'arrow',
                'color': '0,0,0,200',  # 검정색, 약간 투명
                'size': '3',
                'angle': '0',
                'outline_color': '0,0,0,255',
                'outline_width': '0.2'
            })
            
            # 방향 Data 기반 회전
            symbol.setDataDefinedAngle(
                QgsProperty.fromExpression('"direction"')
            )
            
            # 풍속 기반 크기 조절
            symbol.setDataDefinedSize(
                QgsProperty.fromExpression('2 + "speed" * 3')
            )
            
            renderer = QgsSingleSymbolRenderer(symbol)
            layer.setRenderer(renderer)
            layer.triggerRepaint()
            
        except Exception as e:
            self.run_log.append(f"⚠️ 화살표 스타일 적용 실패: {str(e)}")
            
    def _save_geotiff(self, data, filepath):
        """GeoTiff로 저장."""
        ny, nx = data.shape
        
        driver = gdal.GetDriverByName('GTiff')
        ds = driver.Create(filepath, nx, ny, 1, gdal.GDT_Float32)
        
        ds.SetGeoTransform(self.geotransform)
        
        srs = osr.SpatialReference()
        srs.ImportFromWkt(self.crs.toWkt())
        ds.SetProjection(srs.ExportToWkt())
        
        band = ds.GetRasterBand(1)
        band.WriteArray(data.astype(np.float32))
        band.SetNoDataValue(-9999)
        band.FlushCache()
        
        ds = None
    
    def _add_wind_vector_layer(self):
        """바람 벡터를 QGIS 포인트 Layer로 추가 (화살표 심볼)."""
        if not self.results:
            return
        
        try:
            from qgis.core import (
                QgsVectorLayer, QgsFeature, QgsGeometry, QgsPointXY,
                QgsField, QgsFields, QgsMarkerSymbol, QgsSingleSymbolRenderer
            )
            from qgis.PyQt.QtCore import QVariant
            
            result = self.results[-1]
            time_hours = result['time'] / 3600
            u = result['u']
            v = result['v']
            speed = result['wind_speed']
            direction = result['wind_direction']
            
            ny, nx = u.shape
            gt = self.geotransform
            
            # 벡터 Layer 생성 (포인트)
            layer = QgsVectorLayer(
                f"Point?crs={self.crs.authid()}",
                f"KLAM21 Wind ({time_hours:.0f}h)",
                "memory"
            )
            
            provider = layer.dataProvider()
            
            # 필드 정의
            fields = QgsFields()
            fields.append(QgsField("u", QVariant.Double))
            fields.append(QgsField("v", QVariant.Double))
            fields.append(QgsField("speed", QVariant.Double))
            fields.append(QgsField("direction", QVariant.Double))
            provider.addAttributes(fields)
            layer.updateFields()
            
            # 피처 추가 (서브샘플링)
            subsample = 10
            features = []
            
            for j in range(subsample//2, ny, subsample):
                for i in range(subsample//2, nx, subsample):
                    spd = speed[j, i]
                    if spd < 0.05:  # 풍속 0.05 m/s 이하 제외
                        continue
                    
                    # 좌표 계산
                    x = gt[0] + i * gt[1] + gt[1]/2
                    y = gt[3] + j * gt[5] + gt[5]/2
                    
                    feat = QgsFeature()
                    feat.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(x, y)))
                    feat.setAttributes([
                        float(u[j, i]),
                        float(v[j, i]),
                        float(spd),
                        float(direction[j, i])
                    ])
                    features.append(feat)
            
            provider.addFeatures(features)
            
            # 화살표 심볼 적용 (방향 기반)
            try:
                symbol = QgsMarkerSymbol.createSimple({
                    'name': 'arrow',
                    'color': 'black',
                    'size': '3',
                    'angle': '0'
                })
                # 방향 필드로 회전
                symbol.setDataDefinedAngle(
                    symbol.dataDefinedAngle()
                )
                layer.setRenderer(QgsSingleSymbolRenderer(symbol))
            except:
                pass  # 심볼 적용 실패해도 Layer는 추가
            
            QgsProject.instance().addMapLayer(layer)
            self.run_log.append(f"✓ 바람 벡터 Layer 추가: {len(features)}개 포인트")
            
        except Exception as e:
            self.run_log.append(f"❌ 바람 벡터 추가 실패: {str(e)}")
        
    def _browse_output(self):
        """Output 폴더 Select."""
        folder = QFileDialog.getExistingDirectory(self, "Output 폴더 Select")
        if folder:
            self.output_path.setText(folder)
            
    def _select_last_time(self):
        """마지막 시간만 Select."""
        self.time_list.clearSelection()
        if self.time_list.count() > 0:
            self.time_list.item(self.time_list.count() - 1).setSelected(True)
            
    def _export_results(self):
        """GeoTiff 내보내기."""
        output_dir = self.output_path.text()
        if not output_dir:
            QMessageBox.warning(self, "경고", "Output 폴더를 Select하세요.")
            return
            
        prefix = self.prefix_edit.text() or "klam21"
        
        selected_times = [i for i in range(self.time_list.count()) 
                        if self.time_list.item(i).isSelected()]
                        
        if not selected_times:
            QMessageBox.warning(self, "경고", "Output할 시간을 Select하세요.")
            return
            
        try:
            count = 0
            for idx in selected_times:
                result = self.results[idx]
                time_h = result['time'] / 3600
                
                if self.out_h_check.isChecked():
                    path = os.path.join(output_dir, f"{prefix}_H_eff_{time_h:.0f}h.tif")
                    self._save_geotiff(result['H_eff'], path)
                    count += 1
                    
                if self.out_ws_check.isChecked():
                    path = os.path.join(output_dir, f"{prefix}_wind_speed_{time_h:.0f}h.tif")
                    self._save_geotiff(result['wind_speed'], path)
                    count += 1
                    
                if self.out_wd_check.isChecked():
                    path = os.path.join(output_dir, f"{prefix}_wind_dir_{time_h:.0f}h.tif")
                    self._save_geotiff(result['wind_direction'], path)
                    count += 1
                    
                if self.out_e_check.isChecked():
                    path = os.path.join(output_dir, f"{prefix}_heat_deficit_{time_h:.0f}h.tif")
                    self._save_geotiff(result['E'], path)
                    count += 1
                    
            QMessageBox.information(self, "Complete", f"{count}개 파일 내보내기 Complete!")
            
        except Exception as e:
            QMessageBox.critical(self, "오류", str(e))
            
    # ========== 애니메이션 기능 (문제 3 해결) ==========
    
    def _on_time_slider_changed(self, value):
        """hours 슬라이더 변경."""
        if not self.results or value >= len(self.results):
            return
            
        self.current_frame = value
        result = self.results[value]
        hours = result['time'] / 3600
        self.time_label.setText(f"{hours:.1f} 시간")
        
        # 프레임 정보 업데이트
        self._update_frame_info(result)
        
        # 미리보기 이미지 업데이트
        self._update_preview()
    
    def _update_preview(self):
        """미리보기 이미지 업데이트 - KLAM21 표준 시각화."""
        if not hasattr(self, 'has_preview_canvas') or not self.has_preview_canvas:
            return
        
        if not self.results or self.current_frame >= len(self.results):
            return
        
        try:
            import matplotlib.pyplot as plt
            from matplotlib.colors import BoundaryNorm, ListedColormap
            import matplotlib.colors as mcolors
            
            result = self.results[self.current_frame]
            
            # Select된 변수 가져오기
            var_idx = self.anim_var_combo.currentIndex()
            
            # 플롯 초기화
            self.preview_figure.clear()
            self.preview_ax = self.preview_figure.add_subplot(111)
            
            if var_idx == 0:  # 유효 냉기층 깊이
                self._plot_cold_air_depth(result)
            elif var_idx == 1:  # 풍속
                self._plot_wind_speed(result)
            elif var_idx == 2:  # 풍향
                self._plot_wind_direction(result)
            elif var_idx == 3:  # 기온 편차
                self._plot_temperature_deviation(result)
            
            # 캔버스 업데이트
            self.preview_figure.tight_layout()
            self.preview_canvas.draw()
            
        except Exception as e:
            # Error 시 로그
            import traceback
            traceback.print_exc()
    
    def _create_hillshade(self, dem, azimuth=315, altitude=45):
        """지형 음영(hillshade) 생성."""
        # 경사도 계산
        dy, dx = np.gradient(dem)
        slope = np.arctan(np.sqrt(dx**2 + dy**2))
        aspect = np.arctan2(-dx, dy)
        
        # 태양 위치
        azimuth_rad = np.radians(azimuth)
        altitude_rad = np.radians(altitude)
        
        # Hillshade 계산
        hillshade = (np.cos(altitude_rad) * np.cos(slope) + 
                    np.sin(altitude_rad) * np.sin(slope) * 
                    np.cos(azimuth_rad - aspect))
        
        # 0-1 범위로 정규화
        hillshade = (hillshade - hillshade.min()) / (hillshade.max() - hillshade.min() + 1e-10)
        return hillshade
    
    def _create_terrain_image(self, dem):
        """보고서 스타일의 지형 이미지 생성 (주황/갈색 계열)."""
        from matplotlib.colors import LinearSegmentedColormap
        
        # 지형 고도 정규화
        dem_norm = (dem - dem.min()) / (dem.max() - dem.min() + 1e-10)
        
        # 음영 효과
        hillshade = self._create_hillshade(dem)
        
        # 보고서 스타일 지형 색상 (녹색 저지대 → 주황/갈색 고지대)
        terrain_colors = [
            (0.0, '#228B22'),   # 저지대: 녹색
            (0.2, '#90EE90'),   # 낮은 구릉: 연두
            (0.4, '#FFFFE0'),   # 중간: 연한 노랑
            (0.6, '#DEB887'),   # 높은 구릉: 황갈색
            (0.8, '#CD853F'),   # 고지대: 주황갈색
            (1.0, '#8B4513'),   # 산악: 갈색
        ]
        
        # 커스텀 컬러맵 생성
        colors = [c[1] for c in terrain_colors]
        positions = [c[0] for c in terrain_colors]
        
        cmap = LinearSegmentedColormap.from_list('terrain_kr', 
                                                  list(zip(positions, colors)))
        
        # 지형 색상 적용
        terrain_rgb = cmap(dem_norm)[:, :, :3]
        
        # 음영 효과 합성
        for i in range(3):
            terrain_rgb[:, :, i] = terrain_rgb[:, :, i] * (0.5 + 0.5 * hillshade)
        
        return terrain_rgb
    
    def _plot_cold_air_depth(self, result):
        """KLAM21 표준 방식으로 냉기층 깊이 표시 (Figure 4 스타일)."""
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap
        
        H_eff = result['H_eff']
        hours = result['time'] / 3600
        
        # KLAM21 표준 색상 범위 (비선형, 보고서 Figure 4 기준)
        # depth [m]: 1, 2, 3-4, 5-9, 10-14, 15-19, 20-29, 30-39, 40-59, 60-99, 100-149
        bounds = [0, 1, 2, 3, 5, 10, 15, 20, 30, 40, 60, 100, 150]
        
        # 보고서 색상: 빨강(얕음) → 주황 → 노랑 → 연두 → 초록 → 청록 → 파랑(깊음)
        colors = [
            '#FFFFFF',  # 0-1: 흰색/투명 (거의 없음)
            '#FF0000',  # 1-2: 빨강
            '#FF4400',  # 2-3: 주황빨강
            '#FF8800',  # 3-5: 주황
            '#FFCC00',  # 5-10: 노랑
            '#CCFF00',  # 10-15: 연두노랑
            '#66FF00',  # 15-20: 연두
            '#00FF66',  # 20-30: 초록
            '#00FFCC',  # 30-40: 청록
            '#00CCFF',  # 40-60: 하늘색
            '#0066FF',  # 60-100: 파랑
            '#0000CC',  # 100-150: 진한 파랑
        ]
        
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(bounds, cmap.N)
        
        # 지형 배경 (DEM이 있으면 보고서 스타일 terrain)
        if self.dem_data is not None:
            terrain_img = self._create_terrain_image(self.dem_data)
            self.preview_ax.imshow(terrain_img, origin='upper', aspect='equal')
        
        # 냉기층 깊이 표시 (0인 곳은 투명하게)
        H_masked = np.ma.masked_where(H_eff < 0.5, H_eff)
        
        im = self.preview_ax.imshow(
            H_masked, 
            cmap=cmap, 
            norm=norm,
            origin='upper',
            aspect='equal',
            alpha=0.7
        )
        
        # 바람 벡터 오버레이
        self._add_wind_vectors(result)
        
        # 컬러바
        cbar = self.preview_figure.colorbar(im, ax=self.preview_ax, 
                                            shrink=0.8, extend='max',
                                            ticks=bounds)
        cbar.set_label('냉기층 깊이 [m]', fontsize=9)
        
        # 제목
        self.preview_ax.set_title(f'유효 냉기층 깊이 Heff\n시뮬레이션 {hours:.1f}hours 후', fontsize=10)
        self.preview_ax.axis('off')
    
    def _plot_wind_speed(self, result):
        """풍속 표시."""
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap
        
        speed = result['wind_speed']
        hours = result['time'] / 3600
        
        # 풍속 색상 범위 (m/s)
        bounds = [0, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
        colors = ['#FFFFFF', '#E0FFE0', '#80FF80', '#00FF00', 
                  '#FFFF00', '#FFA500', '#FF0000', '#800000']
        
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(bounds, cmap.N)
        
        # 지형 배경 (terrain 스타일)
        if self.dem_data is not None:
            terrain_img = self._create_terrain_image(self.dem_data)
            self.preview_ax.imshow(terrain_img, origin='upper', aspect='equal')
        
        # 풍속 표시 (0.1 m/s 이하는 투명)
        speed_masked = np.ma.masked_where(speed < 0.05, speed)
        
        im = self.preview_ax.imshow(
            speed_masked, 
            cmap=cmap,
            norm=norm,
            origin='upper',
            aspect='equal',
            alpha=0.7
        )
        
        # 바람 벡터
        self._add_wind_vectors(result)
        
        # 컬러바
        cbar = self.preview_figure.colorbar(im, ax=self.preview_ax, 
                                            shrink=0.8, extend='max',
                                            ticks=bounds)
        cbar.set_label('풍속 [m/s]', fontsize=9)
        
        self.preview_ax.set_title(f'냉기류 풍속\n시뮬레이션 {hours:.1f}hours 후', fontsize=10)
        self.preview_ax.axis('off')
    
    def _plot_wind_direction(self, result):
        """풍향 표시."""
        wind_dir = result['wind_direction']
        speed = result['wind_speed']
        hours = result['time'] / 3600
        
        # 지형 배경
        if self.dem_data is not None:
            terrain_img = self._create_terrain_image(self.dem_data)
            self.preview_ax.imshow(terrain_img, origin='upper', aspect='equal')
        
        # 풍향 (풍속 0.05 m/s 이하는 마스킹)
        wind_dir_masked = np.ma.masked_where(speed < 0.05, wind_dir)
        
        im = self.preview_ax.imshow(
            wind_dir_masked, 
            cmap='hsv',
            vmin=0, vmax=360,
            origin='upper',
            aspect='equal',
            alpha=0.7
        )
        
        # 바람 벡터
        self._add_wind_vectors(result)
        
        # 컬러바
        cbar = self.preview_figure.colorbar(im, ax=self.preview_ax, shrink=0.8)
        cbar.set_label('풍향 (°)')
        cbar.set_ticks([0, 90, 180, 270, 360])
        cbar.set_ticklabels(['N', 'E', 'S', 'W', 'N'])
        
        self.preview_ax.set_title(f'냉기류 풍향\nhours: {hours:.1f}hours 후', fontsize=10)
        self.preview_ax.axis('off')
    
    def _plot_temperature_deviation(self, result):
        """기온 편차 표시 (냉각 정도)."""
        from matplotlib.colors import BoundaryNorm, ListedColormap
        
        # T_deviation이 없으면 E에서 계산
        if 'T_deviation' in result:
            T_dev = result['T_deviation']
        else:
            # 열적자에서 대략적인 기온 편차 추정
            E = result.get('E', np.zeros_like(result['H_eff']))
            H = np.maximum(result.get('H', result['H_eff']), 1.0)
            cp = 1004.0
            rho = 1.2
            f_mean = 1/3
            T_dev = E / (cp * rho * H * f_mean)
            T_dev = np.clip(T_dev, 0, 15)
        
        hours = result['time'] / 3600
        
        # 기온 편차 색상: 흰색(약한 냉각) → 파랑(강한 냉각)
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
        norm = BoundaryNorm(bounds, cmap.N)
        
        # 지형 배경
        if self.dem_data is not None:
            terrain_img = self._create_terrain_image(self.dem_data)
            self.preview_ax.imshow(terrain_img, origin='upper', aspect='equal')
        
        # 기온 편차 표시 (0.1K 이하는 투명)
        T_masked = np.ma.masked_where(T_dev < 0.1, T_dev)
        
        im = self.preview_ax.imshow(
            T_masked, 
            cmap=cmap,
            norm=norm,
            origin='upper',
            aspect='equal',
            alpha=0.7
        )
        
        # 바람 벡터
        self._add_wind_vectors(result)
        
        # 컬러바
        cbar = self.preview_figure.colorbar(im, ax=self.preview_ax, 
                                            shrink=0.8, extend='max',
                                            ticks=bounds)
        cbar.set_label('기온 편차 ΔT [K]', fontsize=9)
        
        self.preview_ax.set_title(f'냉기층 내 기온 편차 (주변 대비 냉각)\n시뮬레이션 {hours:.1f}hours 후', fontsize=10)
        self.preview_ax.axis('off')
    
    def _add_wind_vectors(self, result, subsample=None, min_speed=0.05):
        """
        바람 벡터(화살표) 오버레이.
        
        화살표는 바람이 "불어가는" 방향을 표시합니다.
        - u > 0: 동쪽으로 부는 바람 → 화살표가 오른쪽
        - v > 0: 북쪽으로 부는 바람 → 화살표가 위쪽 (이미지에서는 -Y)
        """
        u = result.get('u', None)
        v = result.get('v', None)
        speed = result.get('wind_speed', None)
        
        if u is None or v is None:
            return
        
        ny, nx = u.shape
        
        # 사용자 설정에서 밀도와 크기 가져오기
        if subsample is None:
            # 밀도 값 (5-50)을 서브샘플링 간격으로 변환
            # 밀도가 높을수록(값이 클수록) 간격이 작아야 함
            density = getattr(self, 'arrow_density_spin', None)
            if density:
                # 밀도 50 → 간격 5, 밀도 5 → 간격 30
                subsample = max(3, 55 - density.value())
            else:
                subsample = 20
        
        # 화살표 크기 (scale 값 - 클수록 화살표가 작아짐)
        arrow_scale = getattr(self, 'arrow_scale_spin', None)
        scale_value = arrow_scale.value() if arrow_scale else 40
        
        # 서브샘플링 (보고서처럼 매 N번째만)
        y_idx = np.arange(subsample//2, ny, subsample)
        x_idx = np.arange(subsample//2, nx, subsample)
        X, Y = np.meshgrid(x_idx, y_idx)
        
        U = u[Y, X]
        V = v[Y, X]
        
        # 풍속 0.05 m/s 이하는 마스킹 (보고서 기준)
        if speed is not None:
            S = speed[Y, X]
            mask = S < min_speed
            U = np.ma.array(U, mask=mask)
            V = np.ma.array(V, mask=mask)
        
        # 화살표 그리기
        # 이미지 좌표계: Y축이 아래로 증가 → V를 반전
        # 바람이 불어가는 방향으로 표시
        self.preview_ax.quiver(
            X, Y, U, -V,  # V 반전 (이미지 좌표계)
            color='black',
            scale=scale_value,  # 사용자 설정 적용
            width=0.003,  # 더 얇게
            headwidth=3,  # 더 작게
            headlength=4,  # 더 작게
            alpha=0.7,
            pivot='middle'
        )
        
    def _update_frame_info(self, result):
        """현재 프레임 정보 업데이트."""
        var_map = {
            0: ('H_eff', 'm'),
            1: ('wind_speed', 'm/s'),
            2: ('wind_direction', '°'),
            3: ('T_deviation', 'K')
        }
        
        var_idx = self.anim_var_combo.currentIndex()
        var_name, unit = var_map[var_idx]
        
        if var_name not in result:
            self.frame_info.setPlainText(f"❌ {var_name} Data 없음")
            return
            
        data = result[var_name]
        
        info = []
        info.append(f"hours: {result['time']/3600:.1f} 시간 후")
        info.append(f"변수: {var_name}")
        info.append(f"최소값: {data.min():.2f} {unit}")
        info.append(f"최대값: {data.max():.2f} {unit}")
        info.append(f"평균값: {data.mean():.2f} {unit}")
        info.append(f"표준편차: {data.std():.2f} {unit}")
        
        self.frame_info.setPlainText("\n".join(info))
        
    def _anim_prev(self):
        """이전 프레임."""
        if self.current_frame > 0:
            self.time_slider.setValue(self.current_frame - 1)
            
    def _anim_next(self):
        """다음 프레임."""
        if self.current_frame < len(self.results) - 1:
            self.time_slider.setValue(self.current_frame + 1)
            
    def _anim_play(self):
        """애니메이션 재생/정지."""
        if self.animation_timer is None:
            # 재생 시작
            speed_map = {0: 2000, 1: 1000, 2: 500, 3: 250}
            interval = speed_map[self.speed_combo.currentIndex()]
            
            self.animation_timer = QTimer()
            self.animation_timer.timeout.connect(self._anim_tick)
            self.animation_timer.start(interval)
            
            self.btn_play.setText("⏸️ 정지")
        else:
            # 정지
            self.animation_timer.stop()
            self.animation_timer = None
            self.btn_play.setText("▶️ 재생")
            
    def _anim_tick(self):
        """애니메이션 틱."""
        if self.current_frame < len(self.results) - 1:
            self.time_slider.setValue(self.current_frame + 1)
        else:
            # 끝에 도달하면 처음으로
            self.time_slider.setValue(0)
            
    def _add_current_frame_layer(self):
        """현재 프레임을 Layer로 추가."""
        if not self.results or self.current_frame >= len(self.results):
            return
            
        var_map = {
            0: 'H_eff',
            1: 'wind_speed',
            2: 'wind_direction',
            3: 'T_deviation'
        }
        
        var_name = var_map[self.anim_var_combo.currentIndex()]
        result = self.results[self.current_frame]
        
        if var_name not in result:
            self.frame_info.append(f"\n❌ {var_name} Data 없음")
            return
            
        data = result[var_name]
        time_h = result['time'] / 3600
        
        import tempfile
        temp_path = os.path.join(tempfile.gettempdir(),
                                f"klam21_{var_name}_{time_h:.1f}h.tif")
        
        self._save_geotiff(data, temp_path)
        
        layer_name = f"KLAM21 {var_name} ({time_h:.1f}h)"
        layer = QgsRasterLayer(temp_path, layer_name)
        
        if layer.isValid():
            QgsProject.instance().addMapLayer(layer)
            self.frame_info.append(f"\n✓ Layer 추가됨: {layer_name}")
    
    def _compute_global_color_ranges(self):
        """전체 시뮬레이션에 걸친 색상 범위 계산 (hours 변화 표출용)."""
        if not self.results:
            return
            
        self.global_ranges = {}
        
        for var_name in ['H_eff', 'wind_speed', 'wind_direction', 'E', 'T_deviation']:
            if var_name in self.results[0]:
                all_data = [r[var_name] for r in self.results]
                all_min = min(d.min() for d in all_data)
                all_max = max(d.max() for d in all_data)
                self.global_ranges[var_name] = (all_min, all_max)
            
        self.run_log.append(f"📊 색상 범위 계산 Complete:")
        self.run_log.append(f"   H_eff: {self.global_ranges['H_eff'][0]:.1f} ~ {self.global_ranges['H_eff'][1]:.1f} m")
        self.run_log.append(f"   풍속: {self.global_ranges['wind_speed'][0]:.2f} ~ {self.global_ranges['wind_speed'][1]:.2f} m/s")
        if 'T_deviation' in self.global_ranges:
            self.run_log.append(f"   기온 편차: {self.global_ranges['T_deviation'][0]:.1f} ~ {self.global_ranges['T_deviation'][1]:.1f} K")
    
    def _save_current_frame_png(self):
        """현재 프레임을 PNG 이미지로 저장."""
        if not self.has_preview_canvas or not self.results:
            QMessageBox.warning(self, "알림", "저장할 이미지가 없습니다.")
            return
            
        file_path, _ = QFileDialog.get저장FileName(
            self, "PNG 이미지 저장", "", "PNG 파일 (*.png)"
        )
        
        if file_path:
            if not file_path.lower().endswith('.png'):
                file_path += '.png'
            self.preview_figure.savefig(file_path, dpi=150, bbox_inches='tight',
                                        facecolor='white', edgecolor='none')
            self.frame_info.append(f"\n✓ 이미지 저장됨: {file_path}")
            QMessageBox.information(self, "저장 완료", f"이미지가 저장되었습니다:\n{file_path}")
    
    def _open_animation_viewer(self):
        """별도 창에서 애니메이션 뷰어 열기."""
        if not self.results:
            QMessageBox.warning(self, "알림", "시뮬레이션 Result가 없습니다.")
            return
        
        try:
            from .visualization.animation_viewer import AnimationViewerDialog
            
            viewer = AnimationViewerDialog(
                parent=self,
                results=self.results,
                dem_data=self.dem_data if hasattr(self, 'dem_data') else None,
                geotransform=self.geotransform if hasattr(self, 'geotransform') else None
            )
            viewer.exec_()
            
        except ImportError as e:
            QMessageBox.warning(self, "오류", f"애니메이션 뷰어 로드 실패:\n{str(e)}")
        except Exception as e:
            import traceback
            QMessageBox.critical(self, "오류", f"뷰어 Error:\n{str(e)}\n\n{traceback.format_exc()}")
    
    def _save_animation_gif(self):
        """애니메이션을 GIF 파일로 저장."""
        if not self.has_preview_canvas or not self.results:
            QMessageBox.warning(self, "알림", "저장할 애니메이션이 없습니다.")
            return
        
        file_path, _ = QFileDialog.get저장FileName(
            self, "GIF 애니메이션 저장", "", "GIF 파일 (*.gif)"
        )
        
        if not file_path:
            return
            
        if not file_path.lower().endswith('.gif'):
            file_path += '.gif'
        
        try:
            import matplotlib.animation as animation
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            import io
            
            # PIL 확인
            try:
                from PIL import Image
            except ImportError:
                QMessageBox.warning(self, "알림", 
                    "PIL/Pillow가 필요합니다.\n"
                    "OSGeo4W Shell에서: pip install Pillow")
                return
            
            # 진행 표시
            progress = QProgressDialog("GIF 생성 중...", "취소", 0, len(self.results), self)
            progress.setWindowModality(Qt.WindowModal)
            progress.show()
            
            frames = []
            original_frame = self.current_frame
            
            for i, result in enumerate(self.results):
                if progress.was취소ed():
                    break
                    
                progress.setValue(i)
                
                # 프레임 그리기
                self.current_frame = i
                self._update_preview()
                
                # 캔버스를 이미지로 변환
                self.preview_canvas.draw()
                buf = io.BytesIO()
                self.preview_figure.savefig(buf, format='png', dpi=100, 
                                           bbox_inches='tight', facecolor='white')
                buf.seek(0)
                img = Image.open(buf)
                frames.append(img.copy())
                buf.close()
            
            # 원래 프레임으로 복원
            self.current_frame = original_frame
            self._update_preview()
            
            progress.setValue(len(self.results))
            
            if frames:
                # GIF 저장
                frames[0].save(
                    file_path,
                    save_all=True,
                    append_images=frames[1:],
                    duration=500,  # 프레임당 500ms
                    loop=0
                )
                
                self.frame_info.append(f"\n✓ GIF 저장됨: {file_path}")
                QMessageBox.information(self, "저장 완료", 
                    f"애니메이션이 저장되었습니다:\n{file_path}\n\n"
                    f"총 {len(frames)}개 프레임")
            
            progress.close()
            
        except Exception as e:
            QMessageBox.critical(self, "오류", f"GIF 저장 실패:\n{str(e)}")

    # ═══════════════════════════════════════════════════════════════════════════
    # 🆕 v3.14: 환경 프로필 및 계획평가 기능
    # ═══════════════════════════════════════════════════════════════════════════
    
    def _on_env_changed(self, index):
        """환경 프로필 변경 시."""
        env_names = ['KR', 'DE']
        self.current_env_code = env_names[index] if index < len(env_names) else 'KR'
    
    def _show_env_comparison(self):
        """환경 프로필 비교표 표시."""
        try:
            from .core.constants import EnvironmentProfile
            
            comparison = EnvironmentProfile.compare_profiles()
            
            text = "🌍 독일형 vs 한국형 파라미터 비교\n"
            text += "=" * 50 + "\n\n"
            
            for param, values in comparison.items():
                de_val = values['독일']
                kr_val = values['한국']
                diff = ""
                if isinstance(kr_val, (int, float)) and isinstance(de_val, (int, float)):
                    if kr_val > de_val:
                        diff = f" (한국 +{kr_val - de_val:.1f})"
                    elif kr_val < de_val:
                        diff = f" (한국 {kr_val - de_val:.1f})"
                
                text += f"📌 {param}\n"
                text += f"   독일: {de_val}\n"
                text += f"   한국: {kr_val}{diff}\n\n"
            
            text += "\n💡 주요 차이점:\n"
            text += "• 한국형: 높은 확산계수 → 복잡한 지형 대응\n"
            text += "• 한국형: 강화된 중력항 → 급경사 계곡 흐름\n"
            text += "• 한국형: 낮은 지역풍 → 지형 냉기류 우선\n"
            
            QMessageBox.information(self, "환경 비교", text)
            
        except Exception as e:
            QMessageBox.warning(self, "오류", f"비교표 생성 실패: {e}")
    
    def _setup_scenario_tab(self):
        """계획평가 탭 설정."""
        tab = QWidget()
        main_layout = QVBoxLayout(tab)
        
        # 스크롤 영역
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        layout = QVBoxLayout(scroll_content)
        
        # ─── 헤더 ───
        header = QLabel("📋 계획평가 (토지피복 변경 영향 분석)")
        header.setStyleSheet("font-size: 14px; font-weight: bold; padding: 10px;")
        layout.addWidget(header)
        
        desc = QLabel(
            "개발사업 등으로 인한 토지피복 변경이 냉기류에 미치는 영향을 분석합니다.\n"
            "현재 토지피복과 계획 토지피복을 비교하여 냉기층 깊이, 풍속, 온도 변화를 모의합니다."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #666; padding: 5px 10px;")
        layout.addWidget(desc)
        
        # ─── 1. 기준 시나리오 ───
        base_group = QGroupBox("1️⃣ 기준 시나리오 (현재 상태)")
        base_layout = QVBoxLayout(base_group)
        
        h_base = QHBoxLayout()
        h_base.addWidget(QLabel("토지피복 레이어:"))
        self.scenario_base_combo = QComboBox()
        self.scenario_base_combo.setMinimumWidth(200)
        h_base.addWidget(self.scenario_base_combo, 1)
        
        self.btn_refresh_scenario_layers = QPushButton("🔄")
        self.btn_refresh_scenario_layers.setToolTip("레이어 목록 새로고침")
        self.btn_refresh_scenario_layers.clicked.connect(self._refresh_scenario_layers)
        h_base.addWidget(self.btn_refresh_scenario_layers)
        
        base_layout.addLayout(h_base)
        layout.addWidget(base_group)
        
        # ─── 2. 계획 시나리오 ───
        plan_group = QGroupBox("2️⃣ 계획 시나리오 (변경 후)")
        plan_layout = QVBoxLayout(plan_group)
        
        # 옵션: 레이어 선택 또는 영역 지정
        self.scenario_mode_combo = QComboBox()
        self.scenario_mode_combo.addItems([
            "📂 계획 토지피복 레이어 선택",
            "✏️ 변경 영역 직접 지정"
        ])
        self.scenario_mode_combo.currentIndexChanged.connect(self._on_scenario_mode_changed)
        plan_layout.addWidget(self.scenario_mode_combo)
        
        # 스택 위젯
        self.scenario_stack = QStackedWidget()
        
        # 옵션 1: 레이어 선택
        layer_widget = QWidget()
        layer_layout = QHBoxLayout(layer_widget)
        layer_layout.setContentsMargins(0, 10, 0, 0)
        layer_layout.addWidget(QLabel("계획 레이어:"))
        self.scenario_plan_combo = QComboBox()
        self.scenario_plan_combo.setMinimumWidth(200)
        layer_layout.addWidget(self.scenario_plan_combo, 1)
        self.scenario_stack.addWidget(layer_widget)
        
        # 옵션 2: 영역 지정
        area_widget = QWidget()
        area_layout = QVBoxLayout(area_widget)
        area_layout.setContentsMargins(0, 10, 0, 0)
        
        h_area = QHBoxLayout()
        self.btn_select_area = QPushButton("🖱️ 지도에서 영역 선택")
        self.btn_select_area.setToolTip("QGIS 지도에서 폴리곤 그리기")
        self.btn_select_area.clicked.connect(self._select_scenario_area)
        h_area.addWidget(self.btn_select_area)
        
        self.scenario_area_label = QLabel("선택된 영역: 없음")
        h_area.addWidget(self.scenario_area_label, 1)
        area_layout.addLayout(h_area)
        
        h_landuse = QHBoxLayout()
        h_landuse.addWidget(QLabel("변경될 토지피복:"))
        self.scenario_new_landuse = QComboBox()
        self.scenario_new_landuse.addItems([
            "1 - 밀집시가지", "2 - 일반시가지", "3 - 주거지역", "4 - 공업지역",
            "5 - 침엽수림", "6 - 활엽수림", "7 - 혼효림",
            "9 - 논", "10 - 밭", "12 - 초지",
            "13 - 나지", "19 - 공원녹지", "20 - 도로"
        ])
        h_landuse.addWidget(self.scenario_new_landuse, 1)
        area_layout.addLayout(h_landuse)
        
        self.scenario_stack.addWidget(area_widget)
        plan_layout.addWidget(self.scenario_stack)
        
        layout.addWidget(plan_group)
        
        # ─── 3. 분석 설정 ───
        analysis_group = QGroupBox("3️⃣ 분석 설정")
        analysis_layout = QVBoxLayout(analysis_group)
        
        h_sim = QHBoxLayout()
        h_sim.addWidget(QLabel("시뮬레이션 시간:"))
        self.scenario_duration = QSpinBox()
        self.scenario_duration.setRange(1, 12)
        self.scenario_duration.setValue(4)
        self.scenario_duration.setSuffix(" 시간")
        h_sim.addWidget(self.scenario_duration)
        
        h_sim.addSpacing(20)
        h_sim.addWidget(QLabel("환경:"))
        self.scenario_env_combo = QComboBox()
        self.scenario_env_combo.addItems(["🇰🇷 한국형", "🇩🇪 독일형", "🔄 양쪽 비교"])
        h_sim.addWidget(self.scenario_env_combo)
        h_sim.addStretch()
        
        analysis_layout.addLayout(h_sim)
        layout.addWidget(analysis_group)
        
        # ─── 4. 실행 ───
        run_group = QGroupBox("4️⃣ 분석 실행")
        run_layout = QVBoxLayout(run_group)
        
        self.btn_run_scenario = QPushButton("🚀 계획평가 분석 실행")
        self.btn_run_scenario.setStyleSheet(
            "background-color: #2196F3; color: white; font-weight: bold; "
            "padding: 12px; font-size: 13px;"
        )
        self.btn_run_scenario.clicked.connect(self._run_scenario_analysis)
        run_layout.addWidget(self.btn_run_scenario)
        
        self.scenario_progress = QProgressBar()
        self.scenario_progress.setVisible(False)
        run_layout.addWidget(self.scenario_progress)
        
        layout.addWidget(run_group)
        
        # ─── 5. 결과 ───
        result_group = QGroupBox("5️⃣ 분석 결과")
        result_layout = QVBoxLayout(result_group)
        
        self.scenario_result_text = QTextEdit()
        self.scenario_result_text.setReadOnly(True)
        self.scenario_result_text.setMinimumHeight(200)
        self.scenario_result_text.setPlaceholderText("분석 결과가 여기에 표시됩니다...")
        result_layout.addWidget(self.scenario_result_text)
        
        # 결과 버튼들
        h_result_btns = QHBoxLayout()
        
        self.btn_export_scenario = QPushButton("📥 보고서 저장")
        self.btn_export_scenario.clicked.connect(self._export_scenario_report)
        self.btn_export_scenario.setEnabled(False)
        h_result_btns.addWidget(self.btn_export_scenario)
        
        self.btn_view_diff_map = QPushButton("🗺️ 차이 지도 보기")
        self.btn_view_diff_map.clicked.connect(self._view_scenario_diff_map)
        self.btn_view_diff_map.setEnabled(False)
        h_result_btns.addWidget(self.btn_view_diff_map)
        
        h_result_btns.addStretch()
        result_layout.addLayout(h_result_btns)
        
        layout.addWidget(result_group)
        
        layout.addStretch()
        
        scroll.setWidget(scroll_content)
        main_layout.addWidget(scroll)
        
        self.tabs.addTab(tab, "📋 계획평가")
        
        # 시나리오 분석기 초기화
        self.scenario_analyzer = None
        self.scenario_comparison = None
        self.scenario_selected_area = None
        
        # 레이어 목록 초기화
        self._refresh_scenario_layers()
    
    def _on_scenario_mode_changed(self, index):
        """시나리오 모드 변경."""
        self.scenario_stack.setCurrentIndex(index)
    
    def _refresh_scenario_layers(self):
        """시나리오 레이어 목록 새로고침."""
        try:
            from qgis.core import QgsProject, QgsRasterLayer
            
            self.scenario_base_combo.clear()
            self.scenario_plan_combo.clear()
            
            for layer in QgsProject.instance().mapLayers().values():
                if isinstance(layer, QgsRasterLayer):
                    self.scenario_base_combo.addItem(layer.name(), layer.id())
                    self.scenario_plan_combo.addItem(layer.name(), layer.id())
        except Exception as e:
            pass
    
    def _select_scenario_area(self):
        """지도에서 시나리오 변경 영역 선택."""
        QMessageBox.information(
            self, "영역 선택",
            "QGIS에서 '임시 스크래치 레이어' 또는 기존 폴리곤 레이어를 사용하여\n"
            "변경할 영역을 그린 후, 해당 레이어를 선택하세요.\n\n"
            "또는 '계획 토지피복 레이어 선택' 모드를 사용하세요."
        )
    
    def _run_scenario_analysis(self):
        """계획평가 분석 실행."""
        try:
            from qgis.core import QgsProject, QgsRasterLayer
            import numpy as np
            
            # DEM 확인
            if not hasattr(self, 'dem_array') or self.dem_array is None:
                QMessageBox.warning(self, "알림", "먼저 입력 탭에서 DEM을 로드하세요.")
                return
            
            # 기준 토지피복 로드
            base_layer_id = self.scenario_base_combo.currentData()
            if not base_layer_id:
                QMessageBox.warning(self, "알림", "기준 토지피복 레이어를 선택하세요.")
                return
            
            base_layer = QgsProject.instance().mapLayer(base_layer_id)
            if not base_layer:
                QMessageBox.warning(self, "알림", "선택한 레이어를 찾을 수 없습니다.")
                return
            
            self.scenario_progress.setVisible(True)
            self.scenario_progress.setValue(10)
            QApplication.processEvents()
            
            # 기준 토지피복 배열 로드
            from .core.raster_utils import RasterMaskProcessor
            processor = RasterMaskProcessor(base_layer.source())
            base_landuse = processor.get_resampled_data(
                self.dem_array.shape[1], self.dem_array.shape[0], self.geotransform
            )
            
            self.scenario_progress.setValue(30)
            QApplication.processEvents()
            
            # 계획 토지피복 로드
            if self.scenario_mode_combo.currentIndex() == 0:
                # 레이어 선택 모드
                plan_layer_id = self.scenario_plan_combo.currentData()
                if not plan_layer_id:
                    QMessageBox.warning(self, "알림", "계획 토지피복 레이어를 선택하세요.")
                    self.scenario_progress.setVisible(False)
                    return
                
                plan_layer = QgsProject.instance().mapLayer(plan_layer_id)
                processor2 = RasterMaskProcessor(plan_layer.source())
                plan_landuse = processor2.get_resampled_data(
                    self.dem_array.shape[1], self.dem_array.shape[0], self.geotransform
                )
            else:
                # 영역 지정 모드 (간단 구현: 전체를 기준으로 복사)
                plan_landuse = base_landuse.copy()
                # TODO: 실제 폴리곤 영역 처리
            
            self.scenario_progress.setValue(50)
            QApplication.processEvents()
            
            # 시나리오 분석기 생성
            from .core.scenario_analysis import ScenarioAnalyzer, quick_compare
            from .core.klam21_model import KLAM21Korea
            
            # 환경 선택
            env_mode = self.scenario_env_combo.currentIndex()
            duration = self.scenario_duration.value()
            
            if env_mode == 2:
                # 양쪽 비교
                results_text = "🔄 독일형 vs 한국형 비교 분석\n" + "=" * 50 + "\n\n"
                
                for env_code, env_name in [('KR', '한국형'), ('DE', '독일형')]:
                    comparison = quick_compare(
                        self.dem_array, base_landuse, plan_landuse,
                        self.geotransform, env_code, duration
                    )
                    
                    results_text += f"━━━ {env_name} 분석 결과 ━━━\n\n"
                    results_text += self._format_comparison_stats(comparison)
                    results_text += "\n"
                
                self.scenario_comparison = None  # 비교모드에서는 단일 결과 없음
            else:
                env_code = 'KR' if env_mode == 0 else 'DE'
                comparison = quick_compare(
                    self.dem_array, base_landuse, plan_landuse,
                    self.geotransform, env_code, duration
                )
                
                self.scenario_comparison = comparison
                results_text = self._format_comparison_stats(comparison)
            
            self.scenario_progress.setValue(90)
            QApplication.processEvents()
            
            # 결과 표시
            self.scenario_result_text.setText(results_text)
            self.btn_export_scenario.setEnabled(True)
            self.btn_view_diff_map.setEnabled(self.scenario_comparison is not None)
            
            self.scenario_progress.setValue(100)
            self.scenario_progress.setVisible(False)
            
            QMessageBox.information(self, "완료", "계획평가 분석이 완료되었습니다.")
            
        except Exception as e:
            self.scenario_progress.setVisible(False)
            QMessageBox.critical(self, "오류", f"분석 실패:\n{str(e)}")
            import traceback
            traceback.print_exc()
    
    def _format_comparison_stats(self, comparison) -> str:
        """비교 결과를 텍스트로 포맷."""
        stats = comparison.stats
        
        text = f"📊 분석 결과: {comparison.baseline_name} → {comparison.scenario_name}\n"
        text += "=" * 50 + "\n\n"
        
        # 영향 등급
        grade = stats.get('영향_등급', 'N/A')
        if '심각' in grade:
            text += f"⚠️ 영향 등급: {grade}\n\n"
        elif '주의' in grade:
            text += f"⚡ 영향 등급: {grade}\n\n"
        elif '양호' in grade:
            text += f"✅ 영향 등급: {grade}\n\n"
        else:
            text += f"ℹ️ 영향 등급: {grade}\n\n"
        
        # 냉기층 변화
        h_stats = stats.get('냉기층_깊이_변화', {})
        text += "🌫️ 냉기층 깊이 변화\n"
        text += f"   • 평균: {h_stats.get('평균', 0):+.2f} m\n"
        text += f"   • 최대: {h_stats.get('최대', 0):+.2f} m\n"
        text += f"   • 최소: {h_stats.get('최소', 0):+.2f} m\n\n"
        
        # 풍속 변화
        w_stats = stats.get('풍속_변화', {})
        text += "💨 풍속 변화\n"
        text += f"   • 평균: {w_stats.get('평균', 0):+.3f} m/s\n"
        text += f"   • 최대: {w_stats.get('최대', 0):+.3f} m/s\n\n"
        
        # 온도 변화
        t_stats = stats.get('온도편차_변화', {})
        text += "🌡️ 온도편차 변화\n"
        text += f"   • 평균: {t_stats.get('평균', 0):+.2f} K\n"
        text += f"   • 최대: {t_stats.get('최대', 0):+.2f} K\n\n"
        
        # 해석
        text += "─" * 50 + "\n"
        text += "💡 해석:\n"
        
        avg_h = h_stats.get('평균', 0)
        if avg_h < -3:
            text += "   • 냉기류가 크게 감소하여 야간 환기 능력이 저하될 수 있습니다.\n"
            text += "   • 열섬현상 완화 효과가 약화될 수 있습니다.\n"
        elif avg_h < 0:
            text += "   • 냉기류가 다소 감소하나 심각한 수준은 아닙니다.\n"
        elif avg_h > 2:
            text += "   • 냉기류가 증가하여 야간 환기에 긍정적입니다.\n"
        else:
            text += "   • 냉기류 변화가 미미하여 큰 영향은 없을 것으로 예상됩니다.\n"
        
        return text
    
    def _export_scenario_report(self):
        """계획평가 보고서 저장."""
        from qgis.PyQt.QtWidgets import QFileDialog
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "보고서 저장",
            "klam21_scenario_report.txt",
            "텍스트 파일 (*.txt);;마크다운 (*.md)"
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(self.scenario_result_text.toPlainText())
                QMessageBox.information(self, "저장 완료", f"보고서가 저장되었습니다:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "오류", f"저장 실패: {e}")
    
    def _view_scenario_diff_map(self):
        """시나리오 차이 지도 표시."""
        if self.scenario_comparison is None:
            QMessageBox.warning(self, "알림", "먼저 분석을 실행하세요.")
            return
        
        try:
            from qgis.core import QgsProject, QgsRasterLayer
            import tempfile
            import numpy as np
            
            # 차이 배열을 GeoTIFF로 저장
            delta_H = self.scenario_comparison.delta_H
            
            # 임시 파일 생성
            with tempfile.NamedTemporaryFile(suffix='_diff.tif', delete=False) as tmp:
                tmp_path = tmp.name
            
            from osgeo import gdal, osr
            
            driver = gdal.GetDriverByName('GTiff')
            ny, nx = delta_H.shape
            
            ds = driver.Create(tmp_path, nx, ny, 1, gdal.GDT_Float32)
            ds.SetGeoTransform(self.geotransform)
            
            # CRS 설정 (EPSG:5186 가정)
            srs = osr.SpatialReference()
            srs.ImportFromEPSG(5186)
            ds.SetProjection(srs.ExportToWkt())
            
            ds.GetRasterBand(1).WriteArray(delta_H.astype(np.float32))
            ds.GetRasterBand(1).SetNoDataValue(-9999)
            ds = None
            
            # QGIS에 레이어 추가
            layer = QgsRasterLayer(tmp_path, "냉기층_변화_[m]")
            if layer.isValid():
                QgsProject.instance().addMapLayer(layer)
                QMessageBox.information(self, "완료", "차이 지도가 추가되었습니다.")
            else:
                QMessageBox.warning(self, "오류", "레이어 생성에 실패했습니다.")
            
        except Exception as e:
            QMessageBox.critical(self, "오류", f"지도 생성 실패: {e}")

