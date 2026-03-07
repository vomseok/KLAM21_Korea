# -*- coding: utf-8 -*-
"""
KLAM21 Korea QGIS Plugin v2.0
=============================

야간 냉기류 배출 모델 KLAM21의 한국형 QGIS 플러그인.

개선사항 (v2.0):
1. 격자 해상도 사용자 정의 기능 수정
2. 분석 속도 대폭 개선 (벡터화된 계산)
3. 시계열 애니메이션 기능 추가
4. 자동 레이어 추가 옵션
5. 결과값 범위 및 통계 표시
"""

from qgis.PyQt.QtWidgets import QAction
from qgis.PyQt.QtGui import QIcon
import os


class KLAM21KoreaPlugin:
    """KLAM21 Korea QGIS 플러그인."""
    
    def __init__(self, iface):
        """플러그인 초기화."""
        self.iface = iface
        self.plugin_dir = os.path.dirname(__file__)
        self.action = None
        self.dialog = None
        
    def initGui(self):
        """GUI 초기화."""
        icon_path = os.path.join(self.plugin_dir, 'icon.png')
        
        self.action = QAction(
            QIcon(icon_path) if os.path.exists(icon_path) else QIcon(),
            "KLAM21-K 냉기류 모델",
            self.iface.mainWindow()
        )
        self.action.triggered.connect(self.run)
        
        # 메뉴와 툴바에 추가
        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToMenu("KLAM21-K", self.action)
        
    def unload(self):
        """플러그인 언로드."""
        self.iface.removePluginMenu("KLAM21-K", self.action)
        self.iface.removeToolBarIcon(self.action)
        
    def run(self):
        """플러그인 실행."""
        from .klam21_dialog import KLAM21Dialog
        
        self.dialog = KLAM21Dialog(self.iface)
        self.dialog.show()


def classFactory(iface):
    """QGIS 플러그인 팩토리 함수."""
    return KLAM21KoreaPlugin(iface)
