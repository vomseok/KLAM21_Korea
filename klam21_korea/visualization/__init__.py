# -*- coding: utf-8 -*-
"""
KLAM21-K Visualization Package

3D 시각화, 애니메이션, 단면도 등 시각화 관련 모듈.
"""

from .viewer_3d import (
    PyVista3DViewer,
    Matplotlib3DViewer,
    KLAM3DDataPreparer,
    create_3d_viewer,
    check_3d_support,
)

from .advanced_3d import (
    CrossSectionAnalyzer,
    StreamlineAnalyzer,
    IsosurfaceAnalyzer,
    Advanced3DViewer,
    create_animation_frames,
    frames_to_gif,
    frames_to_mp4,
)

# 애니메이션 뷰어 (선택적)
try:
    from .animation_viewer import AnimationViewerDialog
    HAS_ANIMATION_VIEWER = True
except ImportError:
    HAS_ANIMATION_VIEWER = False
    AnimationViewerDialog = None

# 3D 애니메이션 뷰어 (선택적)
try:
    from .animated_3d_viewer import (
        Animated3DViewer,
        create_animated_3d_viewer,
        check_3d_animation_available,
    )
    HAS_ANIMATED_3D_VIEWER = True
except ImportError:
    HAS_ANIMATED_3D_VIEWER = False
    Animated3DViewer = None
    create_animated_3d_viewer = None
    check_3d_animation_available = None

# 🆕 통합 3D 뷰어 (선택적)
try:
    from .integrated_3d_viewer import (
        Integrated3DViewer,
        create_integrated_3d_viewer,
        check_3d_viewer_available,
    )
    HAS_INTEGRATED_3D_VIEWER = True
except ImportError:
    HAS_INTEGRATED_3D_VIEWER = False
    Integrated3DViewer = None
    create_integrated_3d_viewer = None
    check_3d_viewer_available = None

__all__ = [
    # 기본 3D 뷰어
    'PyVista3DViewer',
    'Matplotlib3DViewer', 
    'KLAM3DDataPreparer',
    'create_3d_viewer',
    'check_3d_support',
    # 고급 분석
    'CrossSectionAnalyzer',
    'StreamlineAnalyzer',
    'IsosurfaceAnalyzer',
    'Advanced3DViewer',
    # 애니메이션 유틸리티
    'create_animation_frames',
    'frames_to_gif',
    'frames_to_mp4',
    # 2D 애니메이션 뷰어
    'AnimationViewerDialog',
    'HAS_ANIMATION_VIEWER',
    # 3D 애니메이션 뷰어
    'Animated3DViewer',
    'create_animated_3d_viewer',
    'check_3d_animation_available',
    'HAS_ANIMATED_3D_VIEWER',
]
