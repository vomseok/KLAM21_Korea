"""
KLAM21-K 기상청 API 연동 모듈

기상자료개방포털(data.kma.go.kr) API를 통해
AWS/ASOS 관측자료 및 예보자료를 자동으로 가져옵니다.

Author: Yongseok Kwon
Version: 1.0.0
"""

import json
import urllib.request
import urllib.parse
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import math

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


@dataclass
class WeatherStation:
    """기상 관측소 정보."""
    stn_id: str           # 관측소 ID
    stn_name: str         # 관측소명
    latitude: float       # 위도
    longitude: float      # 경도
    altitude: float       # 고도 [m]
    station_type: str     # 'ASOS' 또는 'AWS'


@dataclass
class WeatherObservation:
    """기상 관측 데이터."""
    datetime: datetime    # 관측 시각
    station_id: str       # 관측소 ID
    temperature: float    # 기온 [°C]
    humidity: float       # 상대습도 [%]
    wind_speed: float     # 풍속 [m/s]
    wind_direction: float # 풍향 [°]
    precipitation: float  # 강수량 [mm]
    pressure: float       # 기압 [hPa]
    cloud_cover: Optional[float] = None  # 운량 [0-10]


class KMAAPIClient:
    """
    기상청 공공데이터 API 클라이언트.
    
    지원 API:
    - 지상관측자료 (ASOS 시간자료)
    - 방재기상관측자료 (AWS 시간자료)
    - 동네예보 (단기예보)
    """
    
    # API 엔드포인트
    BASE_URL = "http://apis.data.go.kr/1360000"
    
    ENDPOINTS = {
        'asos_hourly': '/AsosHourlyInfoService/getWthrDataList',
        'aws_hourly': '/AwsHourlyInfoService/getAwsHourlyList',
        'forecast': '/VilageFcstInfoService_2.0/getVilageFcst',
        'ultrashort': '/VilageFcstInfoService_2.0/getUltraSrtFcst',
    }
    
    # 주요 ASOS 관측소 목록 (종관기상관측)
    ASOS_STATIONS = {
        '108': WeatherStation('108', '서울', 37.5714, 126.9658, 85.8, 'ASOS'),
        '112': WeatherStation('112', '인천', 37.4778, 126.6247, 68.2, 'ASOS'),
        '119': WeatherStation('119', '수원', 37.2700, 126.9875, 34.1, 'ASOS'),
        '133': WeatherStation('133', '대전', 36.3689, 127.3742, 68.9, 'ASOS'),
        '143': WeatherStation('143', '대구', 35.8850, 128.6189, 57.3, 'ASOS'),
        '152': WeatherStation('152', '울산', 35.5597, 129.3200, 81.3, 'ASOS'),
        '156': WeatherStation('156', '광주', 35.1728, 126.8914, 72.4, 'ASOS'),
        '159': WeatherStation('159', '부산', 35.1047, 129.0319, 69.6, 'ASOS'),
        '184': WeatherStation('184', '제주', 33.5142, 126.5297, 20.5, 'ASOS'),
        '201': WeatherStation('201', '강릉', 37.7514, 128.8908, 26.0, 'ASOS'),
        '221': WeatherStation('221', '제천', 37.1592, 128.1942, 263.6, 'ASOS'),
        '232': WeatherStation('232', '천안', 36.7789, 127.1211, 21.3, 'ASOS'),
        '238': WeatherStation('238', '금산', 36.1058, 127.4822, 170.4, 'ASOS'),
        '243': WeatherStation('243', '부여', 36.2719, 126.9208, 11.3, 'ASOS'),
        '247': WeatherStation('247', '남원', 35.4036, 127.3328, 90.1, 'ASOS'),
        '260': WeatherStation('260', '장수', 35.6536, 127.5214, 406.5, 'ASOS'),
        '261': WeatherStation('261', '해남', 34.5536, 126.5692, 13.1, 'ASOS'),
        '272': WeatherStation('272', '영주', 36.8719, 128.5169, 210.8, 'ASOS'),
        '279': WeatherStation('279', '구미', 36.1306, 128.3206, 48.9, 'ASOS'),
        '281': WeatherStation('281', '영천', 35.9772, 128.9514, 93.7, 'ASOS'),
        '285': WeatherStation('285', '합천', 35.5656, 128.1656, 33.0, 'ASOS'),
        '288': WeatherStation('288', '밀양', 35.4914, 128.7442, 11.1, 'ASOS'),
        '289': WeatherStation('289', '산청', 35.4128, 127.8789, 138.0, 'ASOS'),
        '294': WeatherStation('294', '거제', 34.8869, 128.6044, 45.6, 'ASOS'),
        '295': WeatherStation('295', '남해', 34.8169, 127.9264, 45.0, 'ASOS'),
    }
    
    def __init__(self, api_key: str):
        """
        API 클라이언트 초기화.
        
        Parameters
        ----------
        api_key : str
            공공데이터포털에서 발급받은 API 인증키
        """
        self.api_key = api_key
        self._last_error = None
    
    def test_connection(self) -> Tuple[bool, str]:
        """
        API 연결 테스트.
        
        Returns
        -------
        success : bool
            연결 성공 여부
        message : str
            결과 메시지
        """
        try:
            # 간단한 요청으로 테스트
            yesterday = (datetime.now() - timedelta(days=1)).strftime('%Y%m%d')
            
            params = {
                'serviceKey': self.api_key,
                'numOfRows': '1',
                'pageNo': '1',
                'dataType': 'JSON',
                'dataCd': 'ASOS',
                'dateCd': 'HR',
                'startDt': yesterday,
                'startHh': '12',
                'endDt': yesterday,
                'endHh': '12',
                'stnIds': '108'
            }
            
            response = self._request(self.ENDPOINTS['asos_hourly'], params)
            
            if response and 'response' in response:
                header = response['response'].get('header', {})
                if header.get('resultCode') == '00':
                    return True, "✅ API 연결 성공!"
                else:
                    return False, f"❌ API 오류: {header.get('resultMsg', '알 수 없는 오류')}"
            
            return False, "❌ 응답 파싱 실패"
            
        except Exception as e:
            return False, f"❌ 연결 실패: {str(e)}"
    
    def get_nearby_stations(self, lat: float, lon: float, 
                           radius_km: float = 50,
                           station_type: str = 'all') -> List[WeatherStation]:
        """
        지정 좌표 근처의 관측소 검색.
        
        Parameters
        ----------
        lat : float
            중심 위도
        lon : float
            중심 경도
        radius_km : float
            검색 반경 [km]
        station_type : str
            'ASOS', 'AWS', 또는 'all'
            
        Returns
        -------
        list[WeatherStation]
            거리순 정렬된 관측소 목록
        """
        stations = []
        
        for stn_id, stn in self.ASOS_STATIONS.items():
            if station_type != 'all' and stn.station_type != station_type:
                continue
                
            dist = self._haversine_distance(lat, lon, stn.latitude, stn.longitude)
            
            if dist <= radius_km:
                stations.append((dist, stn))
        
        # 거리순 정렬
        stations.sort(key=lambda x: x[0])
        
        return [s[1] for s in stations]
    
    def get_asos_hourly(self, 
                        station_ids: List[str],
                        start_date: str,
                        start_hour: str,
                        end_date: str,
                        end_hour: str) -> List[WeatherObservation]:
        """
        ASOS (종관기상관측) 시간자료 조회.
        
        Parameters
        ----------
        station_ids : list[str]
            관측소 ID 목록 (예: ['108', '119'])
        start_date : str
            시작일 (YYYYMMDD)
        start_hour : str
            시작시각 (HH)
        end_date : str
            종료일 (YYYYMMDD)
        end_hour : str
            종료시각 (HH)
            
        Returns
        -------
        list[WeatherObservation]
            관측 데이터 목록
        """
        observations = []
        
        params = {
            'serviceKey': self.api_key,
            'numOfRows': '999',
            'pageNo': '1',
            'dataType': 'JSON',
            'dataCd': 'ASOS',
            'dateCd': 'HR',
            'startDt': start_date,
            'startHh': start_hour,
            'endDt': end_date,
            'endHh': end_hour,
            'stnIds': ','.join(station_ids)
        }
        
        try:
            response = self._request(self.ENDPOINTS['asos_hourly'], params)
            
            if not response:
                return observations
            
            items = self._extract_items(response)
            
            for item in items:
                obs = self._parse_asos_item(item)
                if obs:
                    observations.append(obs)
                    
        except Exception as e:
            self._last_error = str(e)
            
        return observations
    
    def get_aws_hourly(self,
                       station_ids: List[str],
                       date: str,
                       hour: str) -> List[WeatherObservation]:
        """
        AWS (방재기상관측) 시간자료 조회.
        
        Parameters
        ----------
        station_ids : list[str]
            관측소 ID 목록
        date : str
            조회일 (YYYYMMDD)
        hour : str
            조회시각 (HH)
            
        Returns
        -------
        list[WeatherObservation]
            관측 데이터 목록
        """
        observations = []
        
        params = {
            'serviceKey': self.api_key,
            'numOfRows': '999',
            'pageNo': '1',
            'dataType': 'JSON',
            'tm': f'{date}{hour}00'
        }
        
        try:
            response = self._request(self.ENDPOINTS['aws_hourly'], params)
            
            if not response:
                return observations
            
            items = self._extract_items(response)
            
            for item in items:
                if item.get('stnId') in station_ids:
                    obs = self._parse_aws_item(item)
                    if obs:
                        observations.append(obs)
                        
        except Exception as e:
            self._last_error = str(e)
            
        return observations
    
    def get_forecast(self, 
                     lat: float, 
                     lon: float,
                     base_date: str,
                     base_time: str) -> Dict[str, List[Dict]]:
        """
        동네예보 조회.
        
        Parameters
        ----------
        lat : float
            위도
        lon : float
            경도
        base_date : str
            발표일 (YYYYMMDD)
        base_time : str
            발표시각 (HHMM, 예: 0500, 1100, 1700, 2300)
            
        Returns
        -------
        dict
            시간별 예보 데이터
        """
        # 위경도 → 격자 좌표 변환
        nx, ny = self._latlon_to_grid(lat, lon)
        
        params = {
            'serviceKey': self.api_key,
            'numOfRows': '1000',
            'pageNo': '1',
            'dataType': 'JSON',
            'base_date': base_date,
            'base_time': base_time,
            'nx': str(nx),
            'ny': str(ny)
        }
        
        try:
            response = self._request(self.ENDPOINTS['forecast'], params)
            
            if not response:
                return {}
            
            items = self._extract_items(response)
            
            return self._parse_forecast_items(items)
            
        except Exception as e:
            self._last_error = str(e)
            return {}
    
    def get_nighttime_observations(self,
                                   station_ids: List[str],
                                   date: str) -> List[WeatherObservation]:
        """
        야간(18시~익일06시) 관측자료 조회.
        
        Parameters
        ----------
        station_ids : list[str]
            관측소 ID 목록
        date : str
            시작일 (YYYYMMDD) - 해당 날짜 18시부터
            
        Returns
        -------
        list[WeatherObservation]
            야간 관측 데이터
        """
        # 다음날 날짜 계산
        start_dt = datetime.strptime(date, '%Y%m%d')
        end_dt = start_dt + timedelta(days=1)
        
        return self.get_asos_hourly(
            station_ids=station_ids,
            start_date=date,
            start_hour='18',
            end_date=end_dt.strftime('%Y%m%d'),
            end_hour='06'
        )
    
    # ─── 내부 헬퍼 메서드 ───
    
    def _request(self, endpoint: str, params: Dict) -> Optional[Dict]:
        """API 요청 실행."""
        url = self.BASE_URL + endpoint
        query_string = urllib.parse.urlencode(params)
        full_url = f"{url}?{query_string}"
        
        try:
            with urllib.request.urlopen(full_url, timeout=30) as response:
                data = response.read().decode('utf-8')
                return json.loads(data)
        except Exception as e:
            self._last_error = str(e)
            return None
    
    def _extract_items(self, response: Dict) -> List[Dict]:
        """응답에서 items 추출."""
        try:
            body = response['response']['body']
            items = body.get('items', {})
            
            if isinstance(items, dict):
                item_list = items.get('item', [])
            else:
                item_list = items or []
            
            if isinstance(item_list, dict):
                return [item_list]
            
            return item_list
            
        except (KeyError, TypeError):
            return []
    
    def _parse_asos_item(self, item: Dict) -> Optional[WeatherObservation]:
        """ASOS 항목 파싱."""
        try:
            tm_str = item.get('tm', '')  # YYYY-MM-DD HH:MM
            
            return WeatherObservation(
                datetime=datetime.strptime(tm_str, '%Y-%m-%d %H:%M') if tm_str else datetime.now(),
                station_id=str(item.get('stnId', '')),
                temperature=self._safe_float(item.get('ta')),
                humidity=self._safe_float(item.get('hm')),
                wind_speed=self._safe_float(item.get('ws')),
                wind_direction=self._safe_float(item.get('wd')) * 10 if item.get('wd') else 0,  # 풍향16방위→각도
                precipitation=self._safe_float(item.get('rn')),
                pressure=self._safe_float(item.get('pa')),
                cloud_cover=self._safe_float(item.get('dc10Tca'))
            )
        except Exception:
            return None
    
    def _parse_aws_item(self, item: Dict) -> Optional[WeatherObservation]:
        """AWS 항목 파싱."""
        try:
            tm_str = item.get('tm', '')
            
            return WeatherObservation(
                datetime=datetime.strptime(tm_str, '%Y%m%d%H%M') if tm_str else datetime.now(),
                station_id=str(item.get('stnId', '')),
                temperature=self._safe_float(item.get('ta')),
                humidity=self._safe_float(item.get('hm')),
                wind_speed=self._safe_float(item.get('ws')),
                wind_direction=self._safe_float(item.get('wd')),
                precipitation=self._safe_float(item.get('rn')),
                pressure=self._safe_float(item.get('pa'))
            )
        except Exception:
            return None
    
    def _parse_forecast_items(self, items: List[Dict]) -> Dict[str, List[Dict]]:
        """예보 항목 파싱."""
        forecasts = {}
        
        for item in items:
            fcst_date = item.get('fcstDate', '')
            fcst_time = item.get('fcstTime', '')
            category = item.get('category', '')
            value = item.get('fcstValue', '')
            
            key = f"{fcst_date}_{fcst_time}"
            
            if key not in forecasts:
                forecasts[key] = {}
            
            forecasts[key][category] = value
        
        return forecasts
    
    def _safe_float(self, value) -> float:
        """안전한 float 변환."""
        if value is None or value == '' or value == 'null':
            return 0.0
        try:
            return float(value)
        except (ValueError, TypeError):
            return 0.0
    
    def _haversine_distance(self, lat1: float, lon1: float, 
                           lat2: float, lon2: float) -> float:
        """두 좌표 간 거리 계산 [km]."""
        R = 6371  # 지구 반경 [km]
        
        lat1_rad = math.radians(lat1)
        lat2_rad = math.radians(lat2)
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        
        a = (math.sin(dlat/2)**2 + 
             math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2)**2)
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        
        return R * c
    
    def _latlon_to_grid(self, lat: float, lon: float) -> Tuple[int, int]:
        """
        위경도를 기상청 격자 좌표로 변환.
        
        LCC (Lambert Conformal Conic) 투영 사용.
        """
        RE = 6371.00877  # 지구 반경 [km]
        GRID = 5.0       # 격자 간격 [km]
        SLAT1 = 30.0     # 표준 위도 1
        SLAT2 = 60.0     # 표준 위도 2
        OLON = 126.0     # 기준 경도
        OLAT = 38.0      # 기준 위도
        XO = 43          # 기준점 X
        YO = 136         # 기준점 Y
        
        DEGRAD = math.pi / 180.0
        
        re = RE / GRID
        slat1 = SLAT1 * DEGRAD
        slat2 = SLAT2 * DEGRAD
        olon = OLON * DEGRAD
        olat = OLAT * DEGRAD
        
        sn = math.tan(math.pi * 0.25 + slat2 * 0.5) / math.tan(math.pi * 0.25 + slat1 * 0.5)
        sn = math.log(math.cos(slat1) / math.cos(slat2)) / math.log(sn)
        sf = math.tan(math.pi * 0.25 + slat1 * 0.5)
        sf = math.pow(sf, sn) * math.cos(slat1) / sn
        ro = math.tan(math.pi * 0.25 + olat * 0.5)
        ro = re * sf / math.pow(ro, sn)
        
        ra = math.tan(math.pi * 0.25 + lat * DEGRAD * 0.5)
        ra = re * sf / math.pow(ra, sn)
        theta = lon * DEGRAD - olon
        if theta > math.pi:
            theta -= 2.0 * math.pi
        if theta < -math.pi:
            theta += 2.0 * math.pi
        theta *= sn
        
        x = int(ra * math.sin(theta) + XO + 0.5)
        y = int(ro - ra * math.cos(theta) + YO + 0.5)
        
        return x, y
    
    def get_last_error(self) -> Optional[str]:
        """마지막 오류 메시지 반환."""
        return self._last_error


class WeatherDataInterpolator:
    """
    관측소 데이터를 격자로 공간 보간.
    """
    
    def __init__(self):
        pass
    
    def interpolate_idw(self,
                       observations: List[WeatherObservation],
                       stations: Dict[str, WeatherStation],
                       target_lats: 'np.ndarray',
                       target_lons: 'np.ndarray',
                       variable: str = 'temperature',
                       power: float = 2.0) -> 'np.ndarray':
        """
        역거리 가중(IDW) 보간.
        
        Parameters
        ----------
        observations : list
            관측 데이터
        stations : dict
            관측소 정보 (ID → WeatherStation)
        target_lats : ndarray
            목표 위도 배열
        target_lons : ndarray
            목표 경도 배열
        variable : str
            보간 변수 ('temperature', 'humidity', 'wind_speed')
        power : float
            거리 지수
            
        Returns
        -------
        ndarray
            보간된 값 배열
        """
        if not HAS_NUMPY:
            raise ImportError("NumPy가 필요합니다.")
        
        # 관측값 추출
        obs_lats = []
        obs_lons = []
        obs_vals = []
        
        for obs in observations:
            if obs.station_id in stations:
                stn = stations[obs.station_id]
                obs_lats.append(stn.latitude)
                obs_lons.append(stn.longitude)
                obs_vals.append(getattr(obs, variable, 0))
        
        if len(obs_vals) < 1:
            return np.zeros_like(target_lats)
        
        obs_lats = np.array(obs_lats)
        obs_lons = np.array(obs_lons)
        obs_vals = np.array(obs_vals)
        
        # 결과 배열
        result = np.zeros_like(target_lats, dtype=float)
        
        # IDW 계산
        for i in range(target_lats.shape[0]):
            for j in range(target_lats.shape[1]):
                lat = target_lats[i, j]
                lon = target_lons[i, j]
                
                # 거리 계산
                dlat = obs_lats - lat
                dlon = obs_lons - lon
                dist = np.sqrt(dlat**2 + dlon**2) * 111  # 대략적 km 변환
                
                # 매우 가까운 점 처리
                if np.min(dist) < 0.01:
                    result[i, j] = obs_vals[np.argmin(dist)]
                else:
                    weights = 1.0 / (dist ** power)
                    result[i, j] = np.sum(weights * obs_vals) / np.sum(weights)
        
        return result
    
    def interpolate_with_elevation(self,
                                   observations: List[WeatherObservation],
                                   stations: Dict[str, WeatherStation],
                                   target_lats: 'np.ndarray',
                                   target_lons: 'np.ndarray',
                                   target_elevs: 'np.ndarray',
                                   lapse_rate: float = -0.0065) -> 'np.ndarray':
        """
        고도 보정을 포함한 기온 보간.
        
        Parameters
        ----------
        lapse_rate : float
            기온 체감률 [K/m], 기본값 -6.5 K/km
            
        Returns
        -------
        ndarray
            고도 보정된 기온 배열
        """
        if not HAS_NUMPY:
            raise ImportError("NumPy가 필요합니다.")
        
        # 기본 IDW 보간
        temp_base = self.interpolate_idw(
            observations, stations,
            target_lats, target_lons,
            variable='temperature'
        )
        
        # 관측소 평균 고도 계산
        mean_elev = np.mean([
            stations[obs.station_id].altitude 
            for obs in observations 
            if obs.station_id in stations
        ])
        
        # 고도 보정
        elev_diff = target_elevs - mean_elev
        temp_corrected = temp_base + lapse_rate * elev_diff
        
        return temp_corrected


def create_weather_conditions_from_api(
    observations: List[WeatherObservation],
    target_time: Optional[datetime] = None
) -> Dict[str, float]:
    """
    관측 데이터에서 KLAM21용 기상조건 생성.
    
    Parameters
    ----------
    observations : list
        관측 데이터 목록
    target_time : datetime, optional
        목표 시각 (가장 가까운 관측 사용)
        
    Returns
    -------
    dict
        기상조건 딕셔너리
    """
    if not observations:
        return {
            'T_air': 0.0,
            'RH': 80.0,
            'wind_speed': 1.0,
            'wind_direction': 0.0,
            'cloud_cover': 0.0
        }
    
    # 시간 필터링
    if target_time:
        obs_sorted = sorted(
            observations,
            key=lambda x: abs((x.datetime - target_time).total_seconds())
        )
        obs = obs_sorted[0]
    else:
        # 가장 최근 관측
        obs_sorted = sorted(observations, key=lambda x: x.datetime, reverse=True)
        obs = obs_sorted[0]
    
    return {
        'T_air': obs.temperature,
        'RH': obs.humidity,
        'wind_speed': obs.wind_speed,
        'wind_direction': obs.wind_direction,
        'cloud_cover': obs.cloud_cover if obs.cloud_cover else 0.0,
        'pressure': obs.pressure,
        'observation_time': obs.datetime.isoformat(),
        'station_id': obs.station_id
    }
