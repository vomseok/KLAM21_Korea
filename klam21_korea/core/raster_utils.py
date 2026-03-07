# -*- coding: utf-8 -*-
"""
KLAM21-K Raster Utilities
래스터 마스크 처리 및 교집합 영역 추출 유틸리티

DEM과 토지피복지도의 유효 데이터 영역 교집합 처리로
불필요한 분석 영역 제거 및 계산 효율화
"""

import numpy as np
from osgeo import gdal, osr
from typing import Tuple, Optional, Dict, Any
import os


class RasterMaskProcessor:
    """
    DEM과 토지피복지도의 교집합 영역 마스크 처리 클래스
    """
    
    def __init__(self):
        self.dem_extent = None
        self.landuse_extent = None
        self.common_extent = None
        self.mask = None
        self.geotransform = None
        self.projection = None
        
    def get_raster_info(self, raster_path: str) -> Dict[str, Any]:
        """
        래스터 파일 정보 추출
        
        Returns:
            dict: extent, resolution, nodata, shape 등
        """
        ds = gdal.Open(raster_path)
        if ds is None:
            raise ValueError(f"래스터 파일을 열 수 없습니다: {raster_path}")
        
        gt = ds.GetGeoTransform()
        band = ds.GetRasterBand(1)
        nodata = band.GetNoDataValue()
        data = band.ReadAsArray()
        
        # Extent 계산
        x_min = gt[0]
        y_max = gt[3]
        x_max = x_min + gt[1] * ds.RasterXSize
        y_min = y_max + gt[5] * ds.RasterYSize
        
        info = {
            'path': raster_path,
            'extent': (x_min, y_min, x_max, y_max),  # (minX, minY, maxX, maxY)
            'resolution': (abs(gt[1]), abs(gt[5])),
            'shape': (ds.RasterYSize, ds.RasterXSize),
            'nodata': nodata,
            'geotransform': gt,
            'projection': ds.GetProjection(),
            'data': data
        }
        
        ds = None
        return info
    
    def calculate_common_extent(self, dem_path: str, landuse_path: str) -> Tuple[float, float, float, float]:
        """
        DEM과 토지피복지도의 공통 영역(교집합) 계산
        
        Returns:
            tuple: (minX, minY, maxX, maxY) - 공통 영역 범위
        """
        dem_info = self.get_raster_info(dem_path)
        lu_info = self.get_raster_info(landuse_path)
        
        self.dem_extent = dem_info['extent']
        self.landuse_extent = lu_info['extent']
        
        # 교집합 계산
        common_minX = max(self.dem_extent[0], self.landuse_extent[0])
        common_minY = max(self.dem_extent[1], self.landuse_extent[1])
        common_maxX = min(self.dem_extent[2], self.landuse_extent[2])
        common_maxY = min(self.dem_extent[3], self.landuse_extent[3])
        
        # 유효성 검사
        if common_minX >= common_maxX or common_minY >= common_maxY:
            raise ValueError("DEM과 토지피복지도의 공통 영역이 없습니다!")
        
        self.common_extent = (common_minX, common_minY, common_maxX, common_maxY)
        
        return self.common_extent
    
    def clip_raster_to_extent(self, raster_path: str, extent: Tuple[float, float, float, float],
                              target_resolution: Optional[float] = None) -> Tuple[np.ndarray, tuple, str]:
        """
        래스터를 지정된 extent로 클리핑
        
        Args:
            raster_path: 입력 래스터 경로
            extent: (minX, minY, maxX, maxY)
            target_resolution: 목표 해상도 (None이면 원본 유지)
            
        Returns:
            tuple: (clipped_data, geotransform, projection)
        """
        ds = gdal.Open(raster_path)
        gt = ds.GetGeoTransform()
        proj = ds.GetProjection()
        band = ds.GetRasterBand(1)
        nodata = band.GetNoDataValue()
        
        orig_res_x = abs(gt[1])
        orig_res_y = abs(gt[5])
        
        if target_resolution is None:
            res_x = orig_res_x
            res_y = orig_res_y
        else:
            res_x = target_resolution
            res_y = target_resolution
        
        minX, minY, maxX, maxY = extent
        
        # 출력 크기 계산
        out_cols = int(np.ceil((maxX - minX) / res_x))
        out_rows = int(np.ceil((maxY - minY) / res_y))
        
        # 새 geotransform
        new_gt = (minX, res_x, 0, maxY, 0, -res_y)
        
        # gdal.Warp으로 리샘플링 및 클리핑
        mem_driver = gdal.GetDriverByName('MEM')
        out_ds = mem_driver.Create('', out_cols, out_rows, 1, band.DataType)
        out_ds.SetGeoTransform(new_gt)
        out_ds.SetProjection(proj)
        
        if nodata is not None:
            out_ds.GetRasterBand(1).SetNoDataValue(nodata)
        
        gdal.ReprojectImage(ds, out_ds, proj, proj, gdal.GRA_Bilinear)
        
        clipped_data = out_ds.GetRasterBand(1).ReadAsArray()
        
        ds = None
        out_ds = None
        
        return clipped_data, new_gt, proj
    
    def create_valid_data_mask(self, dem_data: np.ndarray, landuse_data: np.ndarray,
                                dem_nodata: Optional[float] = None,
                                landuse_nodata: Optional[float] = None) -> np.ndarray:
        """
        DEM과 토지피복지도 모두 유효한 데이터가 있는 영역 마스크 생성
        
        Args:
            dem_data: DEM 배열
            landuse_data: 토지피복 배열
            dem_nodata: DEM NoData 값
            landuse_nodata: 토지피복 NoData 값
            
        Returns:
            np.ndarray: 유효 데이터 마스크 (True = 유효)
        """
        # DEM 유효 영역
        if dem_nodata is not None:
            dem_valid = ~np.isclose(dem_data, dem_nodata)
        else:
            dem_valid = ~np.isnan(dem_data)
        
        # 토지피복 유효 영역
        if landuse_nodata is not None:
            lu_valid = ~np.isclose(landuse_data, landuse_nodata)
        else:
            lu_valid = (landuse_data > 0)  # 토지피복은 보통 0이 NoData
        
        # 교집합 마스크
        self.mask = dem_valid & lu_valid
        
        return self.mask
    
    def process_common_area(self, dem_path: str, landuse_path: str,
                            target_resolution: Optional[float] = None,
                            buffer_cells: int = 0) -> Dict[str, Any]:
        """
        DEM과 토지피복지도의 공통 영역 추출 및 마스크 처리 통합 함수
        
        Args:
            dem_path: DEM 파일 경로
            landuse_path: 토지피복지도 파일 경로
            target_resolution: 목표 해상도 (None이면 작은 쪽으로 자동 결정)
            buffer_cells: 경계 버퍼 셀 수
            
        Returns:
            dict: 처리된 데이터 및 메타정보
        """
        # 1. 래스터 정보 수집
        dem_info = self.get_raster_info(dem_path)
        lu_info = self.get_raster_info(landuse_path)
        
        # 2. 해상도 결정 (작은 쪽으로 or 사용자 지정)
        if target_resolution is None:
            target_resolution = max(
                max(dem_info['resolution']),
                max(lu_info['resolution'])
            )
        
        # 3. 공통 영역 계산
        common_extent = self.calculate_common_extent(dem_path, landuse_path)
        
        # 버퍼 적용
        if buffer_cells > 0:
            buffer_dist = buffer_cells * target_resolution
            common_extent = (
                common_extent[0] + buffer_dist,
                common_extent[1] + buffer_dist,
                common_extent[2] - buffer_dist,
                common_extent[3] - buffer_dist
            )
        
        # 4. 래스터 클리핑 및 리샘플링
        dem_clipped, gt, proj = self.clip_raster_to_extent(
            dem_path, common_extent, target_resolution
        )
        lu_clipped, _, _ = self.clip_raster_to_extent(
            landuse_path, common_extent, target_resolution
        )
        
        # 5. 유효 데이터 마스크 생성
        mask = self.create_valid_data_mask(
            dem_clipped, lu_clipped,
            dem_info['nodata'], lu_info['nodata']
        )
        
        # 6. 마스크 적용
        dem_masked = np.where(mask, dem_clipped, np.nan)
        lu_masked = np.where(mask, lu_clipped, 0)
        
        # 통계 계산
        valid_ratio = np.sum(mask) / mask.size * 100
        original_cells = dem_info['shape'][0] * dem_info['shape'][1]
        processed_cells = np.sum(mask)
        
        self.geotransform = gt
        self.projection = proj
        
        return {
            'dem': dem_masked,
            'landuse': lu_masked.astype(np.int32),
            'mask': mask,
            'geotransform': gt,
            'projection': proj,
            'resolution': target_resolution,
            'extent': common_extent,
            'shape': dem_masked.shape,
            'statistics': {
                'valid_ratio': valid_ratio,
                'original_cells': original_cells,
                'processed_cells': processed_cells,
                'cells_saved': original_cells - processed_cells,
                'dem_extent': dem_info['extent'],
                'landuse_extent': lu_info['extent'],
                'common_extent': common_extent
            }
        }
    
    def apply_mask_to_results(self, data: np.ndarray, fill_value: float = np.nan) -> np.ndarray:
        """
        결과 데이터에 마스크 적용
        """
        if self.mask is None:
            return data
        return np.where(self.mask, data, fill_value)
    
    def save_masked_raster(self, data: np.ndarray, output_path: str,
                           geotransform: tuple = None, projection: str = None,
                           nodata: float = -9999) -> str:
        """
        마스크 처리된 래스터 저장
        """
        if geotransform is None:
            geotransform = self.geotransform
        if projection is None:
            projection = self.projection
            
        driver = gdal.GetDriverByName('GTiff')
        ny, nx = data.shape
        
        out_ds = driver.Create(output_path, nx, ny, 1, gdal.GDT_Float32,
                               options=['COMPRESS=LZW'])
        out_ds.SetGeoTransform(geotransform)
        out_ds.SetProjection(projection)
        
        band = out_ds.GetRasterBand(1)
        band.SetNoDataValue(nodata)
        
        # NaN을 NoData로 변환
        data_out = np.where(np.isnan(data), nodata, data)
        band.WriteArray(data_out.astype(np.float32))
        band.FlushCache()
        
        out_ds = None
        
        return output_path


def get_extent_comparison_info(dem_path: str, landuse_path: str) -> str:
    """
    DEM과 토지피복지도의 영역 비교 정보 텍스트 생성
    """
    processor = RasterMaskProcessor()
    dem_info = processor.get_raster_info(dem_path)
    lu_info = processor.get_raster_info(landuse_path)
    
    try:
        common_extent = processor.calculate_common_extent(dem_path, landuse_path)
        
        dem_area = ((dem_info['extent'][2] - dem_info['extent'][0]) * 
                    (dem_info['extent'][3] - dem_info['extent'][1])) / 1e6
        lu_area = ((lu_info['extent'][2] - lu_info['extent'][0]) * 
                   (lu_info['extent'][3] - lu_info['extent'][1])) / 1e6
        common_area = ((common_extent[2] - common_extent[0]) * 
                       (common_extent[3] - common_extent[1])) / 1e6
        
        info = f"""📊 영역 비교 정보:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DEM 영역: {dem_area:.2f} km²
  해상도: {dem_info['resolution'][0]:.1f} m
  크기: {dem_info['shape'][1]} × {dem_info['shape'][0]} cells

토지피복 영역: {lu_area:.2f} km²
  해상도: {lu_info['resolution'][0]:.1f} m
  크기: {lu_info['shape'][1]} × {lu_info['shape'][0]} cells

공통 영역: {common_area:.2f} km²
  절감율: {(1 - common_area/max(dem_area, lu_area))*100:.1f}%
━━━━━━━━━━━━━━━━━━━━━━━━━━━━"""
        
    except ValueError as e:
        info = f"⚠️ 영역 비교 오류: {str(e)}"
    
    return info
