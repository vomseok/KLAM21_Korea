"""
vector_rasterizer.py - 벡터 토지이용 데이터를 KLAM21-K 래스터로 변환

벡터(SHP 등) 형식의 한국 토지피복지도, 비오톱지도, 토지이용현황도 등을
KLAM21-K 내부 토지이용 코드(1-20)로 매핑하여 DEM과 정합된 래스터로 변환.

지원 프리셋:
  - 환경부 토지피복지도 대분류 (7종)
  - 환경부 토지피복지도 중분류 (22종)
  - 환경부 세분류 (41종)
  - 비오톱 유형도
  - 사용자 정의 매핑

Author: KLAM21-K Development Team
Version: 3.0.0
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union
import os
import tempfile
import logging

logger = logging.getLogger(__name__)

try:
    from osgeo import gdal, ogr, osr
    HAS_GDAL = True
except ImportError:
    HAS_GDAL = False

try:
    from qgis.core import (
        QgsVectorLayer, QgsRasterLayer, QgsProject,
        QgsField, QgsFeature, QgsGeometry,
        QgsCoordinateReferenceSystem, QgsCoordinateTransform,
        QgsRectangle, QgsVectorFileWriter
    )
    HAS_QGIS = True
except ImportError:
    HAS_QGIS = False


# ═══════════════════════════════════════════════════════════════════════
# 한국 토지피복지도 매핑 프리셋
# ═══════════════════════════════════════════════════════════════════════

class KoreanLandUsePresets:
    """
    한국 주요 토지피복 분류체계 → KLAM21-K 코드(1-20) 매핑 프리셋.
    
    KLAM21-K 내부 코드:
        1:밀집시가지  2:일반시가지  3:주거지역  4:공업지역
        5:침엽수림    6:활엽수림    7:혼효림    8:대나무림
        9:논         10:밭        11:과수원   12:초지
       13:나지       14:암반      15:습지
       16:하천       17:호수      18:해양
       19:공원녹지   20:도로
    """
    
    # ─────────────────────────────────────────────────
    # 환경부 토지피복지도 대분류 (7종)
    # 속성 필드: 'LCLA_CD' 또는 'UC1'
    # ─────────────────────────────────────────────────
    EGIS_MAJOR = {
        'name': '환경부 토지피복 대분류',
        'description': '환경부 토지피복지도 대분류 7종 → KLAM21-K',
        'typical_fields': ['LCLA_CD', 'UC1', 'L1_CODE', 'MAINCODE'],
        'mapping': {
            100: 2,   # 시가화·건조지역 → 일반시가지
            200: 10,  # 농업지역 → 밭
            300: 7,   # 산림지역 → 혼효림
            400: 12,  # 초지 → 초지
            500: 15,  # 습지 → 습지
            600: 17,  # 나지 → 호수 (※대분류 '나지'는 실제 수역 포함)
            700: 13,  # 수역 → 나지
            # 문자열 키도 지원
            '100': 2, '200': 10, '300': 7, '400': 12,
            '500': 15, '600': 13, '700': 17,
            # 이름 기반도 지원
            '시가화건조지역': 2, '농업지역': 10, '산림지역': 7,
            '초지': 12, '습지': 15, '나지': 13, '수역': 17,
        },
        'default_klam_code': 13,  # 매핑 실패 시 기본값: 나지
    }
    
    # ─────────────────────────────────────────────────
    # 환경부 토지피복지도 중분류 (22종)
    # 속성 필드: 'LCLA_CD' 또는 'UC2'
    # ─────────────────────────────────────────────────
    EGIS_MEDIUM = {
        'name': '환경부 토지피복 중분류',
        'description': '환경부 토지피복지도 중분류 22종 → KLAM21-K',
        'typical_fields': ['LCLA_CD', 'UC2', 'L2_CODE', 'SUBCODE'],
        'mapping': {
            # 시가화·건조지역
            110: 3,   # 주거지역 → 주거지역
            120: 4,   # 공업지역 → 공업지역
            130: 2,   # 상업지역 → 일반시가지
            140: 20,  # 교통지역 → 도로
            150: 2,   # 공공시설지역 → 일반시가지
            160: 2,   # 문화체육휴양지역 → 일반시가지 (복합용도)
            # 농업지역
            210: 9,   # 논 → 논
            220: 10,  # 밭 → 밭
            230: 10,  # 시설재배지 → 밭 (비닐하우스 등)
            240: 11,  # 과수원 → 과수원
            250: 12,  # 기타재배지 → 초지
            # 산림지역
            310: 5,   # 침엽수림 → 침엽수림
            320: 6,   # 활엽수림 → 활엽수림
            330: 7,   # 혼효림 → 혼효림
            # 초지
            410: 12,  # 자연초지 → 초지
            420: 19,  # 인공초지(골프장 등) → 공원녹지
            # 습지
            510: 15,  # 내륙습지 → 습지
            520: 15,  # 연안습지 → 습지
            # 나지
            610: 13,  # 자연나지 → 나지
            620: 13,  # 인공나지 → 나지
            # 수역
            710: 16,  # 내륙수 → 하천
            720: 18,  # 해양수 → 해양
            # 문자열 변환
            '110': 3, '120': 4, '130': 2, '140': 20, '150': 2, '160': 2,
            '210': 9, '220': 10, '230': 10, '240': 11, '250': 12,
            '310': 5, '320': 6, '330': 7,
            '410': 12, '420': 19,
            '510': 15, '520': 15,
            '610': 13, '620': 13,
            '710': 16, '720': 18,
        },
        'default_klam_code': 13,
    }
    
    # ─────────────────────────────────────────────────
    # 환경부 토지피복지도 세분류 (41종)
    # 속성 필드: 'LCLA_CD' 또는 'UC3'
    # ─────────────────────────────────────────────────
    EGIS_DETAIL = {
        'name': '환경부 토지피복 세분류',
        'description': '환경부 토지피복지도 세분류 41종 → KLAM21-K',
        'typical_fields': ['LCLA_CD', 'UC3', 'L3_CODE'],
        'mapping': {
            # 주거지역
            111: 1,   # 단독주거시설 → 밀집시가지 (고밀)
            112: 3,   # 공동주거시설 → 주거지역
            # 공업지역
            121: 4,   # 제조업시설 → 공업지역
            122: 4,   # 기타산업시설 → 공업지역
            # 상업지역
            131: 1,   # 상업·업무시설 → 밀집시가지
            # 교통지역
            141: 20,  # 도로 → 도로
            142: 20,  # 철도 → 도로
            143: 20,  # 공항 → 도로
            144: 20,  # 항만 → 도로
            # 공공시설
            151: 2,   # 교육·행정시설 → 일반시가지
            152: 2,   # 환경기초시설 → 일반시가지
            153: 2,   # 기타공공시설 → 일반시가지
            # 문화체육
            161: 19,  # 체육시설 → 공원녹지
            162: 19,  # 문화시설 → 공원녹지
            # 농업지역
            211: 9,   # 논 → 논
            212: 9,   # 휴경논 → 논
            221: 10,  # 밭 → 밭
            222: 10,  # 휴경밭 → 밭
            231: 10,  # 시설재배 → 밭
            241: 11,  # 과수원 → 과수원
            251: 12,  # 기타재배지 → 초지
            # 산림지역
            311: 5,   # 침엽수림 → 침엽수림
            312: 6,   # 활엽수림 → 활엽수림
            313: 7,   # 혼효림 → 혼효림
            # 초지
            411: 12,  # 자연초지 → 초지
            421: 19,  # 인공초지 → 공원녹지
            # 습지
            511: 15,  # 내륙습지 → 습지
            521: 15,  # 갯벌 → 습지
            522: 15,  # 기타연안습지 → 습지
            # 나지
            611: 14,  # 자연나지(암반 등) → 암반
            612: 13,  # 기타자연나지 → 나지
            621: 13,  # 인공나지 → 나지
            # 수역
            711: 16,  # 하천 → 하천
            712: 17,  # 호소 → 호수
            713: 16,  # 기타내륙수 → 하천
            721: 18,  # 해양수 → 해양
        },
        'default_klam_code': 13,
    }
    
    # ─────────────────────────────────────────────────
    # 비오톱 유형도 (간이 프리셋)
    # 주요 속성 필드: 'BTP_CD', 'BIOTOPE_CD'
    # ─────────────────────────────────────────────────
    BIOTOPE = {
        'name': '비오톱 유형도',
        'description': '도시생태현황도(비오톱) 유형 → KLAM21-K',
        'typical_fields': ['BTP_CD', 'BIOTOPE_CD', 'BIO_CD'],
        'mapping': {
            # 1등급 (자연적 비오톱)
            'A1': 6,  # 자연림 → 활엽수림
            'A2': 16, # 자연하천 → 하천
            'A3': 15, # 자연습지 → 습지
            # 2등급
            'B1': 7,  # 이차림 → 혼효림
            'B2': 12, # 자연초지 → 초지
            # 3등급
            'C1': 19, # 공원녹지 → 공원녹지
            'C2': 11, # 경작지(과수) → 과수원
            'C3': 9,  # 논 → 논
            # 4등급
            'D1': 3,  # 저층주거 → 주거지역
            'D2': 10, # 밭 → 밭
            # 5등급
            'E1': 1,  # 고층시가 → 밀집시가지
            'E2': 4,  # 공업단지 → 공업지역
            'E3': 20, # 도로·포장 → 도로
        },
        'default_klam_code': 13,
    }
    
    # ─────────────────────────────────────────────────
    # 국토교통부 토지이용현황도 (간이 프리셋)
    # 속성 필드: 'UQ_CD', 'JIMOK'
    # ─────────────────────────────────────────────────
    MOLIT_LANDUSE = {
        'name': '국토부 토지이용현황도',
        'description': '국토교통부 토지이용현황도 지목 → KLAM21-K',
        'typical_fields': ['UQ_CD', 'JIMOK', 'LAND_USE'],
        'mapping': {
            '전': 10,   # 전 → 밭
            '답': 9,    # 답 → 논
            '과': 11,   # 과수원 → 과수원
            '목': 12,   # 목장용지 → 초지
            '임': 7,    # 임야 → 혼효림
            '대': 3,    # 대지 → 주거지역
            '공': 4,    # 공장용지 → 공업지역
            '학': 2,    # 학교용지 → 일반시가지
            '도': 20,   # 도로 → 도로
            '철': 20,   # 철도용지 → 도로
            '하': 16,   # 하천 → 하천
            '제': 13,   # 제방 → 나지
            '구': 13,   # 구거 → 나지
            '유': 17,   # 유지 → 호수
            '양': 15,   # 양어장 → 습지
            '수': 20,   # 수도용지 → 도로
            '공원': 19, # 공원 → 공원녹지
            '체': 19,   # 체육용지 → 공원녹지
            '종': 2,    # 종교용지 → 일반시가지
            '사': 2,    # 사적지 → 일반시가지
            '묘': 12,   # 묘지 → 초지
            '잡': 13,   # 잡종지 → 나지
        },
        'default_klam_code': 13,
    }
    
    # 프리셋 목록
    ALL_PRESETS = {
        'egis_major': EGIS_MAJOR,
        'egis_medium': EGIS_MEDIUM,
        'egis_detail': EGIS_DETAIL,
        'biotope': BIOTOPE,
        'molit_landuse': MOLIT_LANDUSE,
    }
    
    @classmethod
    def get_preset(cls, preset_name: str) -> Optional[Dict]:
        """프리셋 이름으로 매핑 딕셔너리 반환."""
        return cls.ALL_PRESETS.get(preset_name)
    
    @classmethod
    def get_preset_names(cls) -> List[Tuple[str, str]]:
        """모든 프리셋의 (key, display_name) 리스트 반환."""
        return [(k, v['name']) for k, v in cls.ALL_PRESETS.items()]
    
    @classmethod
    def guess_preset(cls, field_name: str) -> Optional[str]:
        """
        속성 필드 이름으로 적절한 프리셋 추정.
        
        Returns:
            프리셋 키 또는 None
        """
        field_upper = field_name.upper()
        for key, preset in cls.ALL_PRESETS.items():
            for tf in preset.get('typical_fields', []):
                if tf.upper() == field_upper:
                    return key
        return None


# ═══════════════════════════════════════════════════════════════════════
# VectorRasterizer 메인 클래스
# ═══════════════════════════════════════════════════════════════════════

class VectorRasterizer:
    """
    벡터 토지이용 데이터를 KLAM21-K 래스터로 변환.
    
    기능:
    1. 벡터 레이어의 속성 필드 분석
    2. 속성값 → KLAM21-K 코드 매핑 (프리셋 또는 사용자 정의)
    3. DEM과 동일 해상도·범위·CRS로 래스터화
    4. 매핑 결과 검증 및 통계 보고
    
    사용 예시:
        rasterizer = VectorRasterizer()
        result = rasterizer.rasterize(
            vector_path='landuse.shp',
            dem_path='dem.tif',
            field_name='LCLA_CD',
            preset='egis_medium',
        )
        land_use_array = result['array']
    """
    
    def __init__(self):
        if not HAS_GDAL:
            raise RuntimeError("GDAL이 설치되어 있지 않습니다.")
        self._last_stats = {}
    
    # ─────────────────────────────────────────────────
    # 벡터 레이어 분석
    # ─────────────────────────────────────────────────
    
    def get_vector_fields(self, vector_source) -> List[Dict[str, str]]:
        """
        벡터 레이어의 속성 필드 목록 반환.
        
        Args:
            vector_source: 파일 경로(str), QgsVectorLayer, 또는 OGR DataSource
            
        Returns:
            [{'name': 'LCLA_CD', 'type': 'Integer', 'suggested_preset': 'egis_medium'}, ...]
        """
        ds, layer, should_close = self._open_vector(vector_source)
        if layer is None:
            logger.warning(f"벡터 레이어를 열 수 없음: {vector_source}")
            return []
        
        fields = []
        try:
            layer_defn = layer.GetLayerDefn()
            field_count = layer_defn.GetFieldCount()
            
            logger.info(f"벡터 레이어 필드 수: {field_count}")
            
            for i in range(field_count):
                field_defn = layer_defn.GetFieldDefn(i)
                fname = field_defn.GetName()
                ftype = field_defn.GetTypeName()
                
                # 필드명 인코딩 처리 (한글 깨짐 방지)
                if isinstance(fname, bytes):
                    try:
                        fname = fname.decode('cp949')
                    except UnicodeDecodeError:
                        try:
                            fname = fname.decode('utf-8')
                        except UnicodeDecodeError:
                            fname = fname.decode('latin-1')
                
                suggested = KoreanLandUsePresets.guess_preset(fname)
                fields.append({
                    'name': fname,
                    'type': ftype,
                    'suggested_preset': suggested,
                })
                
                logger.debug(f"  필드 {i}: {fname} ({ftype})")
                
        except Exception as e:
            logger.error(f"필드 읽기 오류: {e}")
        finally:
            if should_close and ds:
                ds = None
                
        return fields
    
    def get_unique_values(self, vector_source, field_name: str,
                          max_values: int = 500) -> List[Any]:
        """
        특정 필드의 고유값 목록 반환 (매핑 테이블 구성용).
        
        Args:
            vector_source: 파일 경로(str), QgsVectorLayer, 또는 OGR DataSource
            field_name: 속성 필드 이름
            max_values: 최대 반환 개수
            
        Returns:
            고유값 리스트 (정렬됨)
        """
        ds, layer, should_close = self._open_vector(vector_source)
        if layer is None:
            logger.warning(f"벡터 레이어를 열 수 없음: {vector_source}")
            return []
        
        unique = set()
        try:
            layer.ResetReading()
            feat = layer.GetNextFeature()
            while feat is not None and len(unique) < max_values:
                val = feat.GetField(field_name)
                
                # 값 인코딩 처리
                if isinstance(val, bytes):
                    try:
                        val = val.decode('cp949')
                    except UnicodeDecodeError:
                        try:
                            val = val.decode('utf-8')
                        except UnicodeDecodeError:
                            val = val.decode('latin-1')
                
                if val is not None:
                    unique.add(val)
                feat = layer.GetNextFeature()
                
        except Exception as e:
            logger.error(f"고유값 읽기 오류 ({field_name}): {e}")
        finally:
            if should_close and ds:
                ds = None
        
        # 정렬 (숫자와 문자 혼재 가능)
        try:
            return sorted(unique, key=lambda x: (isinstance(x, str), x))
        except TypeError:
            return sorted(unique, key=str)
    
    def preview_mapping(self, vector_source, field_name: str,
                        mapping: Dict, default_code: int = 13) -> Dict[str, Any]:
        """
        매핑 적용 결과 미리보기 (래스터화 전 검증용).
        
        Returns:
            {
                'total_features': int,
                'mapped_count': int,
                'unmapped_count': int,
                'unmapped_values': list,
                'klam_code_distribution': {code: count, ...},
                'coverage_ratio': float,
            }
        """
        ds, layer, should_close = self._open_vector(vector_source)
        if layer is None:
            return {'error': 'Failed to open vector source'}
        
        total = 0
        mapped = 0
        unmapped_vals = set()
        code_dist = {}
        
        try:
            layer.ResetReading()
            feat = layer.GetNextFeature()
            while feat is not None:
                total += 1
                val = feat.GetField(field_name)
                
                # 인코딩 처리
                if isinstance(val, bytes):
                    try:
                        val = val.decode('cp949')
                    except UnicodeDecodeError:
                        try:
                            val = val.decode('utf-8')
                        except UnicodeDecodeError:
                            val = val.decode('latin-1')
                
                klam_code = self._resolve_mapping(val, mapping, None)
                
                if klam_code is not None:
                    mapped += 1
                    code_dist[klam_code] = code_dist.get(klam_code, 0) + 1
                else:
                    if val is not None:
                        unmapped_vals.add(val)
                    # default 적용
                    code_dist[default_code] = code_dist.get(default_code, 0) + 1
                
                feat = layer.GetNextFeature()
                
        except Exception as e:
            logger.error(f"매핑 미리보기 오류: {e}")
            return {'error': str(e)}
        finally:
            if should_close and ds:
                ds = None
        
        if should_close and ds:
            ds = None
        
        from .constants import LandUseParams
        named_dist = {}
        for code, count in sorted(code_dist.items()):
            params = LandUseParams.get_params(code)
            named_dist[f"{code}:{params['name']}"] = count
        
        return {
            'total_features': total,
            'mapped_count': mapped,
            'unmapped_count': total - mapped,
            'unmapped_values': sorted(unmapped_vals, key=str)[:50],
            'klam_code_distribution': named_dist,
            'coverage_ratio': mapped / max(total, 1),
        }
    
    # ─────────────────────────────────────────────────
    # 핵심: 래스터화 실행
    # ─────────────────────────────────────────────────
    
    def rasterize(self,
                  vector_source,
                  dem_source,
                  field_name: str,
                  mapping: Optional[Dict] = None,
                  preset: Optional[str] = None,
                  default_code: int = 13,
                  output_path: Optional[str] = None,
                  nodata: int = 0,
                  all_touched: bool = True) -> Dict[str, Any]:
        """
        벡터 토지이용을 KLAM21-K 래스터로 변환.
        
        DEM의 해상도, 범위, CRS에 정확히 정합된 래스터를 생성.
        
        Args:
            vector_source: 벡터 파일 경로 또는 QgsVectorLayer
            dem_source: DEM 파일 경로 또는 QgsRasterLayer
            field_name: 매핑에 사용할 속성 필드 이름
            mapping: 사용자 정의 매핑 딕셔너리 {원본값: KLAM21-K코드}
            preset: 프리셋 이름 (mapping과 동시 지정 시 mapping 우선)
            default_code: 매핑 실패 시 기본 KLAM21-K 코드
            output_path: 결과 래스터 저장 경로 (None이면 임시파일)
            nodata: NoData 값
            all_touched: True면 폴리곤에 닿는 모든 픽셀 포함
            
        Returns:
            {
                'array': np.ndarray,        # KLAM21-K 코드 2D 배열
                'output_path': str,         # 래스터 파일 경로
                'geotransform': tuple,      # (x_origin, pixel_w, 0, y_origin, 0, pixel_h)
                'projection': str,          # WKT projection
                'shape': (rows, cols),
                'stats': dict,              # 매핑 통계
            }
        """
        # 1. 매핑 테이블 결정
        effective_mapping = self._build_mapping(mapping, preset)
        if effective_mapping is None:
            raise ValueError(
                f"매핑을 결정할 수 없습니다. mapping 또는 preset을 지정하세요. "
                f"사용 가능한 프리셋: {[k for k in KoreanLandUsePresets.ALL_PRESETS]}"
            )
        
        if preset and not mapping:
            preset_data = KoreanLandUsePresets.get_preset(preset)
            if preset_data:
                default_code = preset_data.get('default_klam_code', default_code)
        
        # 2. DEM 정보 읽기
        dem_info = self._read_dem_info(dem_source)
        
        # 3. 벡터를 DEM CRS로 재투영한 임시 레이어 생성
        #    (원본과 CRS가 다를 경우)
        vec_path = self._get_path(vector_source)
        reprojected_path = self._ensure_same_crs(vec_path, dem_info)
        
        # 4. 속성값을 KLAM21-K 코드로 변환한 임시 벡터 생성
        mapped_path, stats = self._create_mapped_vector(
            reprojected_path, field_name, effective_mapping, default_code
        )
        
        # 5. GDAL로 래스터화
        if output_path is None:
            output_path = tempfile.mktemp(suffix='_klam_landuse.tif')
        
        self._gdal_rasterize(
            mapped_path, output_path, dem_info,
            burn_field='KLAM_CODE', nodata=nodata,
            all_touched=all_touched
        )
        
        # 6. 결과 읽기
        ds = gdal.Open(output_path, gdal.GA_ReadOnly)
        if ds is None:
            raise RuntimeError(f"래스터화 결과를 열 수 없습니다: {output_path}")
        
        arr = ds.GetRasterBand(1).ReadAsArray().astype(np.int32)
        gt = ds.GetGeoTransform()
        proj = ds.GetProjection()
        ds = None
        
        # 7. NoData 영역을 default_code로 채우기
        arr[arr == nodata] = default_code
        
        # 8. 래스터 내 코드 분포 통계
        raster_stats = self._compute_raster_stats(arr)
        stats['raster_distribution'] = raster_stats
        
        self._last_stats = stats
        
        # 9. 임시 파일 정리
        self._cleanup_temp(reprojected_path, vec_path)
        self._cleanup_temp(mapped_path, reprojected_path)
        
        logger.info(
            f"벡터 래스터화 완료: {arr.shape}, "
            f"매핑률 {stats.get('mapped_ratio', 0):.1%}, "
            f"고유 KLAM 코드 {len(raster_stats)}개"
        )
        
        return {
            'array': arr,
            'output_path': output_path,
            'geotransform': gt,
            'projection': proj,
            'shape': arr.shape,
            'stats': stats,
        }
    
    @property
    def last_stats(self) -> Dict:
        """마지막 래스터화 통계."""
        return self._last_stats
    
    # ─────────────────────────────────────────────────
    # 내부 메서드
    # ─────────────────────────────────────────────────
    
    def _open_vector(self, source) -> Tuple:
        """
        다양한 소스 유형으로부터 OGR DataSource, Layer를 반환.
        
        한국 Shapefile의 인코딩(CP949/EUC-KR)을 자동 처리합니다.
        
        Returns:
            (datasource, layer, should_close)
        """
        # 한국 Shapefile 인코딩 설정 (CP949, EUC-KR)
        # GDAL이 DBF 파일의 한글을 올바르게 읽도록 설정
        gdal.SetConfigOption('SHAPE_ENCODING', 'CP949')
        gdal.SetConfigOption('GDAL_FILENAME_IS_UTF8', 'YES')
        
        if isinstance(source, str):
            # 파일 경로인 경우
            ds = ogr.Open(source, 0)  # 0 = 읽기 전용
            if ds is None:
                # CP949로 실패하면 UTF-8 시도
                gdal.SetConfigOption('SHAPE_ENCODING', 'UTF-8')
                ds = ogr.Open(source, 0)
                if ds is None:
                    # 마지막으로 EUC-KR 시도
                    gdal.SetConfigOption('SHAPE_ENCODING', 'EUC-KR')
                    ds = ogr.Open(source, 0)
                    
            if ds is None:
                logger.error(f"벡터 파일을 열 수 없음: {source}")
                return None, None, False
            return ds, ds.GetLayer(0), True
        
        if HAS_QGIS and isinstance(source, QgsVectorLayer):
            # QGIS 레이어인 경우 - 소스 경로 추출
            source_str = source.source()
            # GeoPackage, SpatiaLite 등의 레이어명 제거
            path = source_str.split('|')[0]
            
            ds = ogr.Open(path, 0)
            if ds is None:
                # 인코딩 변경 시도
                for enc in ['CP949', 'UTF-8', 'EUC-KR']:
                    gdal.SetConfigOption('SHAPE_ENCODING', enc)
                    ds = ogr.Open(path, 0)
                    if ds is not None:
                        break
                        
            if ds is None:
                logger.error(f"QGIS 벡터 레이어 경로를 열 수 없음: {path}")
                return None, None, False
            return ds, ds.GetLayer(0), True
        
        # 이미 OGR DataSource인 경우
        if hasattr(source, 'GetLayer'):
            return source, source.GetLayer(0), False
        
        return None, None, False
    
    def _get_path(self, source) -> str:
        """소스에서 파일 경로 추출."""
        if isinstance(source, str):
            return source
        if HAS_QGIS and isinstance(source, QgsVectorLayer):
            return source.source().split('|')[0]
        if HAS_QGIS and isinstance(source, QgsRasterLayer):
            return source.source()
        return str(source)
    
    def _read_dem_info(self, dem_source) -> Dict[str, Any]:
        """DEM의 지리정보 읽기."""
        path = self._get_path(dem_source)
        ds = gdal.Open(path, gdal.GA_ReadOnly)
        if ds is None:
            raise FileNotFoundError(f"DEM을 열 수 없습니다: {path}")
        
        gt = ds.GetGeoTransform()
        proj = ds.GetProjection()
        cols = ds.RasterXSize
        rows = ds.RasterYSize
        
        x_min = gt[0]
        y_max = gt[3]
        pixel_w = gt[1]
        pixel_h = gt[5]  # 음수
        x_max = x_min + cols * pixel_w
        y_min = y_max + rows * pixel_h
        
        srs = osr.SpatialReference()
        srs.ImportFromWkt(proj)
        
        ds = None
        
        return {
            'path': path,
            'geotransform': gt,
            'projection': proj,
            'srs': srs,
            'cols': cols,
            'rows': rows,
            'pixel_w': pixel_w,
            'pixel_h': pixel_h,
            'extent': (x_min, y_min, x_max, y_max),
        }
    
    def _ensure_same_crs(self, vec_path: str, dem_info: Dict) -> str:
        """벡터 CRS가 DEM과 다르면 재투영."""
        ds = ogr.Open(vec_path)
        if ds is None:
            return vec_path
        
        layer = ds.GetLayer(0)
        vec_srs = layer.GetSpatialRef()
        dem_srs = dem_info['srs']
        
        if vec_srs is None:
            logger.warning("벡터 CRS 정보 없음. DEM CRS와 동일하다고 가정.")
            ds = None
            return vec_path
        
        # CRS 비교
        if vec_srs.IsSame(dem_srs):
            ds = None
            return vec_path
        
        # 재투영 필요
        logger.info(f"벡터 CRS 재투영: {vec_srs.GetAuthorityCode(None)} → "
                     f"{dem_srs.GetAuthorityCode(None)}")
        
        out_path = tempfile.mktemp(suffix='_reproj.shp')
        driver = ogr.GetDriverByName('ESRI Shapefile')
        out_ds = driver.CreateDataSource(out_path)
        out_layer = out_ds.CreateLayer('reprojected', dem_srs, layer.GetGeomType())
        
        # 필드 복사
        layer_defn = layer.GetLayerDefn()
        for i in range(layer_defn.GetFieldCount()):
            out_layer.CreateField(layer_defn.GetFieldDefn(i))
        
        # 좌표 변환기
        transform = osr.CoordinateTransformation(vec_srs, dem_srs)
        
        # 피처 복사 + 좌표 변환
        layer.ResetReading()
        feat = layer.GetNextFeature()
        while feat is not None:
            geom = feat.GetGeometryRef()
            if geom is not None:
                geom.Transform(transform)
                new_feat = ogr.Feature(out_layer.GetLayerDefn())
                new_feat.SetGeometry(geom)
                for i in range(layer_defn.GetFieldCount()):
                    new_feat.SetField(i, feat.GetField(i))
                out_layer.CreateFeature(new_feat)
                new_feat = None
            feat = layer.GetNextFeature()
        
        ds = None
        out_ds = None
        return out_path
    
    def _create_mapped_vector(self, vec_path: str, field_name: str,
                              mapping: Dict, default_code: int
                              ) -> Tuple[str, Dict]:
        """
        속성값을 KLAM21-K 코드로 변환한 새 벡터 생성.
        
        원본 벡터에 'KLAM_CODE' 정수 필드를 추가한 사본 생성.
        """
        # 인코딩 설정
        gdal.SetConfigOption('SHAPE_ENCODING', 'CP949')
        
        ds = ogr.Open(vec_path)
        if ds is None:
            raise FileNotFoundError(f"벡터를 열 수 없음: {vec_path}")
        
        layer = ds.GetLayer(0)
        srs = layer.GetSpatialRef()
        
        out_path = tempfile.mktemp(suffix='_mapped.shp')
        driver = ogr.GetDriverByName('ESRI Shapefile')
        out_ds = driver.CreateDataSource(out_path)
        out_layer = out_ds.CreateLayer('mapped', srs, layer.GetGeomType())
        
        # KLAM_CODE 필드 추가
        klam_field = ogr.FieldDefn('KLAM_CODE', ogr.OFTInteger)
        out_layer.CreateField(klam_field)
        
        # 통계
        total = 0
        mapped_count = 0
        unmapped_values = set()
        code_counts = {}
        
        layer.ResetReading()
        feat = layer.GetNextFeature()
        while feat is not None:
            total += 1
            val = feat.GetField(field_name)
            
            # 값 인코딩 처리
            if isinstance(val, bytes):
                try:
                    val = val.decode('cp949')
                except UnicodeDecodeError:
                    try:
                        val = val.decode('utf-8')
                    except UnicodeDecodeError:
                        val = val.decode('latin-1')
            
            klam_code = self._resolve_mapping(val, mapping, default_code)
            
            if self._resolve_mapping(val, mapping, None) is not None:
                mapped_count += 1
            else:
                if val is not None:
                    unmapped_values.add(str(val))
            
            code_counts[klam_code] = code_counts.get(klam_code, 0) + 1
            
            geom = feat.GetGeometryRef()
            if geom is not None:
                new_feat = ogr.Feature(out_layer.GetLayerDefn())
                new_feat.SetGeometry(geom.Clone())
                new_feat.SetField('KLAM_CODE', klam_code)
                out_layer.CreateFeature(new_feat)
                new_feat = None
            
            feat = layer.GetNextFeature()
        
        ds = None
        out_ds = None
        
        stats = {
            'total_features': total,
            'mapped_count': mapped_count,
            'unmapped_count': total - mapped_count,
            'mapped_ratio': mapped_count / max(total, 1),
            'unmapped_values': sorted(unmapped_values)[:30],
            'vector_code_distribution': code_counts,
        }
        
        return out_path, stats
    
    def _gdal_rasterize(self, vec_path: str, out_path: str,
                        dem_info: Dict, burn_field: str = 'KLAM_CODE',
                        nodata: int = 0, all_touched: bool = True):
        """GDAL로 벡터를 래스터화."""
        x_min, y_min, x_max, y_max = dem_info['extent']
        cols = dem_info['cols']
        rows = dem_info['rows']
        
        # 출력 래스터 생성
        driver = gdal.GetDriverByName('GTiff')
        out_ds = driver.Create(out_path, cols, rows, 1, gdal.GDT_Int16)
        out_ds.SetGeoTransform(dem_info['geotransform'])
        out_ds.SetProjection(dem_info['projection'])
        
        band = out_ds.GetRasterBand(1)
        band.SetNoDataValue(nodata)
        band.Fill(nodata)
        
        # 벡터 열기
        vec_ds = ogr.Open(vec_path)
        if vec_ds is None:
            out_ds = None
            raise RuntimeError(f"매핑된 벡터를 열 수 없음: {vec_path}")
        
        vec_layer = vec_ds.GetLayer(0)
        
        # 래스터화 옵션
        options = [f'ATTRIBUTE={burn_field}']
        if all_touched:
            options.append('ALL_TOUCHED=TRUE')
        
        # 래스터화 실행
        err = gdal.RasterizeLayer(out_ds, [1], vec_layer, options=options)
        if err != 0:
            logger.error(f"GDAL RasterizeLayer 오류 코드: {err}")
        
        band.FlushCache()
        vec_ds = None
        out_ds = None
    
    def _build_mapping(self, user_mapping: Optional[Dict],
                       preset_name: Optional[str]) -> Optional[Dict]:
        """사용자 매핑과 프리셋을 결합하여 최종 매핑 생성."""
        if user_mapping:
            return user_mapping
        
        if preset_name:
            preset = KoreanLandUsePresets.get_preset(preset_name)
            if preset:
                return preset['mapping']
        
        return None
    
    def _resolve_mapping(self, value, mapping: Dict,
                         default) -> Optional[int]:
        """
        값을 매핑에서 찾기.
        
        정수, 문자열, 정수→문자열, 문자열→정수 순으로 시도.
        """
        if value is None:
            return default
        
        # 직접 매핑
        if value in mapping:
            return mapping[value]
        
        # 정수↔문자열 변환 시도
        if isinstance(value, (int, float)):
            str_val = str(int(value))
            if str_val in mapping:
                return mapping[str_val]
        elif isinstance(value, str):
            try:
                int_val = int(value)
                if int_val in mapping:
                    return mapping[int_val]
            except (ValueError, TypeError):
                pass
            # 공백 제거 후 재시도
            stripped = value.strip()
            if stripped in mapping:
                return mapping[stripped]
        
        return default
    
    def _compute_raster_stats(self, arr: np.ndarray) -> Dict[int, int]:
        """래스터 배열의 코드별 픽셀 수 계산."""
        unique, counts = np.unique(arr, return_counts=True)
        return {int(u): int(c) for u, c in zip(unique, counts)}
    
    def _cleanup_temp(self, path: str, original: str):
        """임시 파일이 원본과 다르면 삭제."""
        if path != original and os.path.exists(path):
            try:
                base = os.path.splitext(path)[0]
                for ext in ['.shp', '.shx', '.dbf', '.prj', '.cpg']:
                    f = base + ext
                    if os.path.exists(f):
                        os.remove(f)
            except Exception as e:
                logger.warning(f"임시 파일 삭제 실패: {e}")


# ═══════════════════════════════════════════════════════════════════════
# 유틸리티 함수
# ═══════════════════════════════════════════════════════════════════════

def create_custom_mapping(value_code_pairs: List[Tuple[Any, int]]) -> Dict:
    """
    사용자 정의 매핑 딕셔너리 생성 헬퍼.
    
    Args:
        value_code_pairs: [(원본값, KLAM21-K코드), ...]
        
    Returns:
        매핑 딕셔너리
    
    예시:
        mapping = create_custom_mapping([
            (100, 2),   # 시가화 → 일반시가지
            (200, 10),  # 농업 → 밭
            (300, 7),   # 산림 → 혼효림
        ])
    """
    return {val: code for val, code in value_code_pairs}


def format_mapping_report(stats: Dict, include_names: bool = True) -> str:
    """
    래스터화 통계를 사람이 읽을 수 있는 보고서로 포맷.
    
    Args:
        stats: VectorRasterizer.rasterize()가 반환한 stats 딕셔너리
        include_names: KLAM21-K 코드 이름 포함 여부
    """
    from .constants import LandUseParams
    
    lines = []
    lines.append("=" * 50)
    lines.append("벡터 → KLAM21-K 래스터 변환 보고서")
    lines.append("=" * 50)
    lines.append(f"총 피처 수: {stats.get('total_features', '?')}")
    lines.append(f"매핑 성공: {stats.get('mapped_count', '?')} "
                 f"({stats.get('mapped_ratio', 0):.1%})")
    lines.append(f"매핑 실패: {stats.get('unmapped_count', '?')}")
    
    unmapped = stats.get('unmapped_values', [])
    if unmapped:
        lines.append(f"매핑 안 된 값(상위 10개): {unmapped[:10]}")
    
    lines.append("")
    lines.append("── 벡터 코드 분포 ──")
    for code, count in sorted(stats.get('vector_code_distribution', {}).items()):
        if include_names:
            params = LandUseParams.get_params(code)
            lines.append(f"  {code:2d} ({params['name']:6s}): {count:>8,}개")
        else:
            lines.append(f"  코드 {code:2d}: {count:>8,}개")
    
    raster_dist = stats.get('raster_distribution', {})
    if raster_dist:
        lines.append("")
        lines.append("── 래스터 픽셀 분포 ──")
        total_pixels = sum(raster_dist.values())
        for code, count in sorted(raster_dist.items()):
            if include_names:
                params = LandUseParams.get_params(code)
                pct = count / max(total_pixels, 1) * 100
                lines.append(
                    f"  {code:2d} ({params['name']:6s}): "
                    f"{count:>10,}px ({pct:5.1f}%)"
                )
            else:
                lines.append(f"  코드 {code:2d}: {count:>10,}px")
    
    lines.append("=" * 50)
    return "\n".join(lines)
