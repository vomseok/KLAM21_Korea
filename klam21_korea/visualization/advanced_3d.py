"""
advanced_3d.py - KLAM21-K 고급 3D 분석 및 시각화

추가 기능:
  - 단면도 (Cross-section): 임의 방향 수직 단면
  - 등치면 (Isosurface): 냉기층 깊이 3D 등치면
  - 스트림라인 (Streamlines): 냉기류 유선 시각화
  - 볼륨 렌더링: 냉기층 밀도 분포
  - 비교 뷰: 두 시점 비교

Author: KLAM21-K Development Team
Version: 3.0.0
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging

logger = logging.getLogger(__name__)

try:
    import pyvista as pv
    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False

try:
    from PyQt5.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QSlider, QLabel,
        QPushButton, QComboBox, QSpinBox, QDoubleSpinBox,
        QGroupBox, QCheckBox, QTabWidget, QSplitter
    )
    from PyQt5.QtCore import Qt, pyqtSignal
    HAS_QT = True
except ImportError:
    HAS_QT = False


# ═══════════════════════════════════════════════════════════════════════
# 단면도 분석 클래스
# ═══════════════════════════════════════════════════════════════════════

class CrossSectionAnalyzer:
    """
    임의 방향 수직 단면도 분석.
    
    계곡을 가로지르는 단면에서 냉기층 분포를 시각화.
    """
    
    def __init__(self, dem: np.ndarray,
                 geotransform: Tuple[float, ...],
                 results: List[Dict[str, np.ndarray]]):
        """
        Args:
            dem: DEM 배열
            geotransform: GDAL geotransform
            results: KLAM21-K 시뮬레이션 결과
        """
        self.dem = dem
        self.gt = geotransform
        self.results = results
        
        self.rows, self.cols = dem.shape
        self.x_coords = self.gt[0] + np.arange(self.cols) * self.gt[1]
        self.y_coords = self.gt[3] + np.arange(self.rows) * self.gt[5]
    
    def extract_section(self, 
                       start_point: Tuple[float, float],
                       end_point: Tuple[float, float],
                       time_idx: int = 0,
                       n_samples: int = 200) -> Dict[str, np.ndarray]:
        """
        두 점을 잇는 수직 단면 추출.
        
        Args:
            start_point: 시작점 (x, y) 좌표
            end_point: 끝점 (x, y) 좌표
            time_idx: 시간 인덱스
            n_samples: 샘플링 포인트 수
            
        Returns:
            {
                'distance': 시작점으로부터의 거리 배열,
                'x': x 좌표 배열,
                'y': y 좌표 배열,
                'terrain': 지형 고도,
                'cold_air_top': 냉기층 상단 고도,
                'H': 냉기층 깊이,
                'H_eff': 유효 냉기층 깊이,
                'u': u 풍속 성분,
                'v': v 풍속 성분,
                'speed': 풍속,
                'E': 열적자,
            }
        """
        x1, y1 = start_point
        x2, y2 = end_point
        
        # 샘플링 라인 생성
        t = np.linspace(0, 1, n_samples)
        x_line = x1 + t * (x2 - x1)
        y_line = y1 + t * (y2 - y1)
        
        # 거리 계산
        total_dist = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        distance = t * total_dist
        
        # 좌표 → 인덱스 변환
        col_idx = ((x_line - self.gt[0]) / self.gt[1]).astype(int)
        row_idx = ((y_line - self.gt[3]) / self.gt[5]).astype(int)
        
        # 범위 클리핑
        col_idx = np.clip(col_idx, 0, self.cols - 1)
        row_idx = np.clip(row_idx, 0, self.rows - 1)
        
        # 데이터 추출
        terrain = self.dem[row_idx, col_idx]
        
        r = self.results[time_idx] if time_idx < len(self.results) else self.results[0]
        H = r.get('H', np.zeros_like(self.dem))[row_idx, col_idx]
        E = r.get('E', np.zeros_like(self.dem))[row_idx, col_idx]
        u = r.get('u', np.zeros_like(self.dem))[row_idx, col_idx]
        v = r.get('v', np.zeros_like(self.dem))[row_idx, col_idx]
        
        H_eff = H * (5/12)
        cold_air_top = terrain + H_eff
        speed = np.sqrt(u**2 + v**2)
        
        return {
            'distance': distance,
            'x': x_line,
            'y': y_line,
            'terrain': terrain,
            'cold_air_top': cold_air_top,
            'H': H,
            'H_eff': H_eff,
            'u': u,
            'v': v,
            'speed': speed,
            'E': E,
            'start_point': start_point,
            'end_point': end_point,
            'time_idx': time_idx,
        }
    
    def plot_section_matplotlib(self, section_data: Dict,
                                ax=None, show_cold_air: bool = True,
                                show_vectors: bool = True):
        """
        Matplotlib로 단면도 플롯.
        """
        import matplotlib.pyplot as plt
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 5))
        
        dist = section_data['distance']
        terrain = section_data['terrain']
        cold_top = section_data['cold_air_top']
        
        # 지형 채우기
        ax.fill_between(dist, 0, terrain, color='saddlebrown', 
                       alpha=0.7, label='지형')
        ax.plot(dist, terrain, 'k-', linewidth=1.5)
        
        # 냉기층 채우기
        if show_cold_air:
            ax.fill_between(dist, terrain, cold_top, color='lightblue',
                           alpha=0.5, label='냉기층')
            ax.plot(dist, cold_top, 'b-', linewidth=1.5, label='냉기층 상단')
        
        # 풍속 벡터 (화살표)
        if show_vectors:
            step = max(1, len(dist) // 20)
            for i in range(0, len(dist), step):
                # 단면 방향으로의 풍속 성분 계산
                dx = section_data['x'][-1] - section_data['x'][0]
                dy = section_data['y'][-1] - section_data['y'][0]
                dir_mag = np.sqrt(dx**2 + dy**2)
                dir_x, dir_y = dx / dir_mag, dy / dir_mag
                
                u, v = section_data['u'][i], section_data['v'][i]
                along_section = u * dir_x + v * dir_y
                
                # 화살표 그리기 (수평 방향)
                mid_z = (terrain[i] + cold_top[i]) / 2
                ax.annotate('', 
                    xy=(dist[i] + along_section * 10, mid_z),
                    xytext=(dist[i], mid_z),
                    arrowprops=dict(arrowstyle='->', color='navy', lw=1.5)
                )
        
        ax.set_xlabel('거리 (m)')
        ax.set_ylabel('고도 (m)')
        ax.set_title(f"수직 단면도 (시간: {section_data['time_idx']})")
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        return ax
    
    def create_section_pyvista(self, section_data: Dict,
                               z_scale: float = 1.0) -> 'pv.PolyData':
        """
        PyVista 단면 메쉬 생성.
        """
        if not HAS_PYVISTA:
            raise RuntimeError("PyVista 필요")
        
        dist = section_data['distance']
        terrain = section_data['terrain'] * z_scale
        cold_top = section_data['cold_air_top'] * z_scale
        
        n = len(dist)
        
        # 지형 + 냉기층 상단 포인트
        points_terrain = np.column_stack([dist, np.zeros(n), terrain])
        points_cold = np.column_stack([dist, np.zeros(n), cold_top])
        
        # 단면 폴리곤 생성
        all_points = np.vstack([points_terrain, points_cold])
        
        # 삼각형 면 정의
        faces = []
        for i in range(n - 1):
            # 아래 삼각형
            faces.extend([3, i, i + 1, i + n])
            # 위 삼각형
            faces.extend([3, i + 1, i + n + 1, i + n])
        
        mesh = pv.PolyData(all_points, faces=faces)
        mesh['H_eff'] = np.concatenate([
            np.zeros(n),  # 지형면
            section_data['H_eff']  # 냉기층 상단
        ])
        
        return mesh


# ═══════════════════════════════════════════════════════════════════════
# 스트림라인 분석
# ═══════════════════════════════════════════════════════════════════════

class StreamlineAnalyzer:
    """
    냉기류 유선 (Streamline) 분석.
    
    바람장을 따라 흐르는 입자 궤적을 시각화.
    """
    
    def __init__(self, dem: np.ndarray,
                 geotransform: Tuple[float, ...],
                 results: List[Dict[str, np.ndarray]]):
        self.dem = dem
        self.gt = geotransform
        self.results = results
        
        self.rows, self.cols = dem.shape
        self.x_coords = self.gt[0] + np.arange(self.cols) * self.gt[1]
        self.y_coords = self.gt[3] + np.arange(self.rows) * self.gt[5]
        self.X, self.Y = np.meshgrid(self.x_coords, self.y_coords)
    
    def compute_streamlines(self, time_idx: int = 0,
                           seed_points: Optional[np.ndarray] = None,
                           n_seeds: int = 50,
                           max_steps: int = 1000,
                           step_size: float = None) -> List[np.ndarray]:
        """
        스트림라인 계산.
        
        Args:
            time_idx: 시간 인덱스
            seed_points: 시작점 배열 [(x, y), ...], None이면 자동 생성
            n_seeds: 자동 시작점 개수
            max_steps: 최대 적분 스텝
            step_size: 적분 스텝 크기 (None이면 자동)
            
        Returns:
            스트림라인 리스트, 각 요소는 (N, 3) 배열 [x, y, z]
        """
        r = self.results[time_idx] if time_idx < len(self.results) else self.results[0]
        u = r.get('u', np.zeros_like(self.dem))
        v = r.get('v', np.zeros_like(self.dem))
        H = r.get('H', np.zeros_like(self.dem))
        
        if step_size is None:
            step_size = abs(self.gt[1]) * 0.5
        
        # 시작점 생성
        if seed_points is None:
            seed_points = self._generate_seed_points(n_seeds, u, v)
        
        streamlines = []
        
        for seed in seed_points:
            line = self._trace_streamline(
                seed, u, v, H, max_steps, step_size
            )
            if len(line) > 10:  # 너무 짧은 라인 제외
                streamlines.append(np.array(line))
        
        return streamlines
    
    def _generate_seed_points(self, n_seeds: int,
                              u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """고속 영역에 시작점 배치."""
        speed = np.sqrt(u**2 + v**2)
        
        # 속도 상위 영역에서 샘플링
        threshold = np.percentile(speed[speed > 0], 70) if np.any(speed > 0) else 0
        high_speed_mask = speed > threshold
        
        if np.sum(high_speed_mask) < n_seeds:
            # 랜덤 샘플링
            rows = np.random.randint(0, self.rows, n_seeds)
            cols = np.random.randint(0, self.cols, n_seeds)
        else:
            # 고속 영역에서 샘플링
            indices = np.where(high_speed_mask)
            sample_idx = np.random.choice(len(indices[0]), 
                                         min(n_seeds, len(indices[0])), 
                                         replace=False)
            rows = indices[0][sample_idx]
            cols = indices[1][sample_idx]
        
        x = self.x_coords[cols]
        y = self.y_coords[rows]
        
        return np.column_stack([x, y])
    
    def _trace_streamline(self, seed: np.ndarray,
                          u: np.ndarray, v: np.ndarray, H: np.ndarray,
                          max_steps: int, step_size: float) -> List[List[float]]:
        """RK4 적분으로 스트림라인 추적."""
        line = []
        x, y = seed
        
        for _ in range(max_steps):
            # 범위 체크
            col = int((x - self.gt[0]) / self.gt[1])
            row = int((y - self.gt[3]) / self.gt[5])
            
            if not (0 <= col < self.cols and 0 <= row < self.rows):
                break
            
            # 현재 위치의 속도
            ux, uy = u[row, col], v[row, col]
            speed = np.sqrt(ux**2 + uy**2)
            
            if speed < 0.01:  # 정체 영역
                break
            
            # 고도 (지형 + 냉기층 중간)
            z = self.dem[row, col] + H[row, col] * (5/12) * 0.5
            line.append([x, y, z])
            
            # RK4 적분
            x, y = self._rk4_step(x, y, u, v, step_size)
        
        return line
    
    def _rk4_step(self, x: float, y: float,
                  u: np.ndarray, v: np.ndarray,
                  dt: float) -> Tuple[float, float]:
        """RK4 1스텝."""
        def get_velocity(x, y):
            col = int((x - self.gt[0]) / self.gt[1])
            row = int((y - self.gt[3]) / self.gt[5])
            if 0 <= col < self.cols and 0 <= row < self.rows:
                return u[row, col], v[row, col]
            return 0, 0
        
        k1x, k1y = get_velocity(x, y)
        k2x, k2y = get_velocity(x + 0.5*dt*k1x, y + 0.5*dt*k1y)
        k3x, k3y = get_velocity(x + 0.5*dt*k2x, y + 0.5*dt*k2y)
        k4x, k4y = get_velocity(x + dt*k3x, y + dt*k3y)
        
        new_x = x + dt/6 * (k1x + 2*k2x + 2*k3x + k4x)
        new_y = y + dt/6 * (k1y + 2*k2y + 2*k3y + k4y)
        
        return new_x, new_y
    
    def create_streamlines_pyvista(self, streamlines: List[np.ndarray],
                                   z_scale: float = 1.0) -> 'pv.PolyData':
        """PyVista 스트림라인 메쉬 생성."""
        if not HAS_PYVISTA:
            raise RuntimeError("PyVista 필요")
        
        all_points = []
        all_lines = []
        offset = 0
        
        for line in streamlines:
            if len(line) < 2:
                continue
            
            # Z 스케일 적용
            scaled_line = line.copy()
            scaled_line[:, 2] *= z_scale
            all_points.append(scaled_line)
            
            # 라인 연결 정보
            n = len(line)
            line_conn = [n] + list(range(offset, offset + n))
            all_lines.extend(line_conn)
            offset += n
        
        if not all_points:
            return pv.PolyData()
        
        points = np.vstack(all_points)
        mesh = pv.PolyData(points, lines=all_lines)
        
        return mesh


# ═══════════════════════════════════════════════════════════════════════
# 등치면 (Isosurface) 분석
# ═══════════════════════════════════════════════════════════════════════

class IsosurfaceAnalyzer:
    """
    3D 등치면 분석.
    
    냉기층 깊이나 열적자의 특정 값을 가지는 3D 표면.
    """
    
    def __init__(self, dem: np.ndarray,
                 geotransform: Tuple[float, ...],
                 results: List[Dict[str, np.ndarray]]):
        self.dem = dem
        self.gt = geotransform
        self.results = results
        
        self.rows, self.cols = dem.shape
        self.x_coords = self.gt[0] + np.arange(self.cols) * self.gt[1]
        self.y_coords = self.gt[3] + np.arange(self.rows) * self.gt[5]
    
    def create_3d_volume(self, time_idx: int = 0,
                        n_z_levels: int = 20,
                        max_height: float = 100.0) -> 'pv.UniformGrid':
        """
        3D 볼륨 데이터 생성.
        
        지형 위로 냉기 밀도 분포를 3D 격자로 생성.
        """
        if not HAS_PYVISTA:
            raise RuntimeError("PyVista 필요")
        
        r = self.results[time_idx] if time_idx < len(self.results) else self.results[0]
        H = r.get('H', np.zeros_like(self.dem))
        H_eff = H * (5/12)
        
        # 3D 격자 생성
        z_levels = np.linspace(0, max_height, n_z_levels)
        
        # 볼륨 데이터: 각 (x, y, z)에서의 냉기 밀도
        # z가 냉기층 내부면 1, 외부면 0
        volume = np.zeros((self.rows, self.cols, n_z_levels))
        
        for k, z in enumerate(z_levels):
            # z가 해당 위치의 냉기층 깊이보다 작으면 냉기 존재
            volume[:, :, k] = (z < H_eff).astype(float)
        
        # PyVista UniformGrid
        grid = pv.ImageData(
            dimensions=(self.cols, self.rows, n_z_levels),
            spacing=(abs(self.gt[1]), abs(self.gt[5]), max_height / n_z_levels),
            origin=(self.gt[0], self.gt[3] + self.rows * self.gt[5], 0)
        )
        
        # 스칼라 데이터 추가
        grid['cold_air_density'] = volume.flatten(order='F')
        
        return grid
    
    def extract_isosurface(self, volume: 'pv.UniformGrid',
                          isovalue: float = 0.5) -> 'pv.PolyData':
        """
        등치면 추출.
        
        Args:
            volume: 3D 볼륨 데이터
            isovalue: 등치면 값
            
        Returns:
            등치면 메쉬
        """
        if not HAS_PYVISTA:
            raise RuntimeError("PyVista 필요")
        
        return volume.contour([isovalue], scalars='cold_air_density')


# ═══════════════════════════════════════════════════════════════════════
# 통합 고급 3D 뷰어 위젯
# ═══════════════════════════════════════════════════════════════════════

class Advanced3DViewer(QWidget):
    """
    고급 3D 분석 기능 통합 뷰어.
    
    탭으로 구성:
    - 기본 3D 뷰
    - 단면도 뷰
    - 스트림라인 뷰
    - 등치면 뷰
    """
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        if not HAS_PYVISTA:
            raise RuntimeError("PyVista가 필요합니다.")
        
        self.dem = None
        self.geotransform = None
        self.results = None
        
        self.section_analyzer = None
        self.streamline_analyzer = None
        self.isosurface_analyzer = None
        
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # 탭 위젯
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        
        # 각 탭 생성 (데이터 설정 후 활성화)
        self.tabs.addTab(QWidget(), "3D 지형")
        self.tabs.addTab(QWidget(), "단면도")
        self.tabs.addTab(QWidget(), "스트림라인")
        self.tabs.addTab(QWidget(), "등치면")
        
        # 하단 정보 바
        self.info_label = QLabel("데이터를 로드하세요.")
        layout.addWidget(self.info_label)
    
    def set_data(self, dem: np.ndarray,
                 geotransform: Tuple[float, ...],
                 results: List[Dict[str, np.ndarray]]):
        """데이터 설정."""
        self.dem = dem
        self.geotransform = geotransform
        self.results = results
        
        # 분석기 초기화
        self.section_analyzer = CrossSectionAnalyzer(dem, geotransform, results)
        self.streamline_analyzer = StreamlineAnalyzer(dem, geotransform, results)
        self.isosurface_analyzer = IsosurfaceAnalyzer(dem, geotransform, results)
        
        self.info_label.setText(
            f"데이터 로드 완료: {dem.shape[1]}x{dem.shape[0]} 격자, "
            f"{len(results)} 시간 스텝"
        )
        
        # 탭 활성화 (구현 시 각 탭 위젯 교체)


# ═══════════════════════════════════════════════════════════════════════
# 유틸리티 함수
# ═══════════════════════════════════════════════════════════════════════

def create_animation_frames(dem: np.ndarray,
                           geotransform: Tuple[float, ...],
                           results: List[Dict[str, np.ndarray]],
                           output_dir: str,
                           view_preset: str = '조감도 (북동)',
                           z_scale: float = 3.0,
                           dpi: int = 150) -> List[str]:
    """
    애니메이션 프레임 이미지 생성.
    
    Args:
        dem: DEM 배열
        geotransform: GDAL geotransform
        results: 시뮬레이션 결과
        output_dir: 출력 디렉토리
        view_preset: 시점 프리셋
        z_scale: 수직 과장
        dpi: 이미지 해상도
        
    Returns:
        생성된 이미지 파일 경로 리스트
    """
    if not HAS_PYVISTA:
        raise RuntimeError("PyVista 필요")
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    from .viewer_3d import KLAM3DDataPreparer, PyVista3DViewer
    
    preparer = KLAM3DDataPreparer(dem, geotransform, results)
    
    # 오프스크린 플로터
    plotter = pv.Plotter(off_screen=True)
    plotter.set_background('white')
    
    frames = []
    
    for i in range(len(results)):
        plotter.clear()
        
        # 지형
        terrain = preparer.create_terrain_mesh(z_scale)
        plotter.add_mesh(terrain, scalars=dem.flatten(order='F'),
                        cmap='terrain', opacity=0.8, show_scalar_bar=False)
        
        # 냉기층
        cold_air = preparer.create_cold_air_mesh(i, z_scale)
        plotter.add_mesh(cold_air, scalars='H_eff', cmap='Blues',
                        opacity=0.6, show_scalar_bar=True)
        
        # 시간 텍스트
        data = preparer.get_time_data(i)
        plotter.add_text(f"시간: {data['time_str']}", position='upper_left')
        
        # 시점 설정
        if view_preset in PyVista3DViewer.VIEW_PRESETS:
            preset = PyVista3DViewer.VIEW_PRESETS[view_preset]
            plotter.camera.azimuth = preset['azimuth']
            plotter.camera.elevation = preset['elevation']
        
        plotter.reset_camera()
        
        # 저장
        frame_path = os.path.join(output_dir, f"frame_{i:04d}.png")
        plotter.screenshot(frame_path)
        frames.append(frame_path)
    
    plotter.close()
    
    return frames


def frames_to_gif(frame_paths: List[str],
                  output_path: str,
                  fps: int = 5,
                  loop: int = 0):
    """
    프레임 이미지들을 GIF로 변환.
    
    Args:
        frame_paths: 프레임 이미지 경로 리스트
        output_path: 출력 GIF 경로
        fps: 초당 프레임 수
        loop: 반복 횟수 (0 = 무한)
    """
    try:
        from PIL import Image
    except ImportError:
        raise RuntimeError("Pillow 필요: pip install Pillow")
    
    images = [Image.open(p) for p in frame_paths]
    
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=1000 // fps,
        loop=loop
    )
    
    logger.info(f"GIF 저장 완료: {output_path}")


def frames_to_mp4(frame_paths: List[str],
                  output_path: str,
                  fps: int = 10):
    """
    프레임 이미지들을 MP4로 변환.
    
    Args:
        frame_paths: 프레임 이미지 경로 리스트
        output_path: 출력 MP4 경로
        fps: 초당 프레임 수
    """
    try:
        import cv2
    except ImportError:
        raise RuntimeError("OpenCV 필요: pip install opencv-python")
    
    # 첫 프레임에서 크기 확인
    frame = cv2.imread(frame_paths[0])
    height, width = frame.shape[:2]
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for path in frame_paths:
        frame = cv2.imread(path)
        out.write(frame)
    
    out.release()
    logger.info(f"MP4 저장 완료: {output_path}")
