"""
KLAM21-K 기상청 API 연동 모듈

기상청 공공데이터포털 API를 통해 관측/예보 자료를 가져옵니다.

지원 API:
- ASOS (종관기상관측): 주요 기상관측소
- AWS (자동기상관측): 전국 촘촘한 관측망
- 동네예보: 3시간 간격 예보
- 초단기실황: 1시간 간격 실황

Author: Yongseok Kwon
"""

import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from urllib.parse import urlencode
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError
import numpy as np

# 관측소 정보 (주요 ASOS)
ASOS_STATIONS = {
    '108': {'name': '서울', 'lat': 37.5714, 'lon': 126.9658},
    '112': {'name': '인천', 'lat': 37.4777, 'lon': 126.6249},
    '119': {'name': '수원', 'lat': 37.2700, 'lon': 126.9875},
    '133': {'name': '대전', 'lat': 36.3690, 'lon': 127.3743},
    '143': {'name': '대구', 'lat': 35.8850, 'lon': 128.6189},
    '152': {'name': '울산', 'lat': 35.5597, 'lon': 129.3200},
    '156': {'name': '광주', 'lat': 35.1728, 'lon': 126.8914},
    '159': {'name': '부산', 'lat': 35.1047, 'lon': 129.0322},
    '184': {'name': '제주', 'lat': 33.5142, 'lon': 126.5297},
    '192': {'name': '진주', 'lat': 35.1636, 'lon': 128.0403},
    '201': {'name': '강릉', 'lat': 37.7514, 'lon': 128.8908},
    '202': {'name': '춘천', 'lat': 37.9026, 'lon': 127.7357},
    '203': {'name': '백령도', 'lat': 37.9747, 'lon': 124.6303},
    '211': {'name': '울릉도', 'lat': 37.4808, 'lon': 130.8989},
    '221': {'name': '제천', 'lat': 37.1592, 'lon': 128.1942},
    '226': {'name': '원주', 'lat': 37.3375, 'lon': 127.9464},
    '232': {'name': '천안', 'lat': 36.7647, 'lon': 127.1211},
    '235': {'name': '청주', 'lat': 36.6392, 'lon': 127.4403},
    '243': {'name': '안동', 'lat': 36.5728, 'lon': 128.7069},
    '245': {'name': '포항', 'lat': 36.0328, 'lon': 129.3794},
    '247': {'name': '김해', 'lat': 35.2286, 'lon': 128.8811},
    '256': {'name': '목포', 'lat': 34.8172, 'lon': 126.3814},
    '260': {'name': '여수', 'lat': 34.7392, 'lon': 127.7406},
    '262': {'name': '전주', 'lat': 35.8214, 'lon': 127.1547},
    '273': {'name': '청송', 'lat': 36.4364, 'lon': 129.0572},
    '277': {'name': '영덕', 'lat': 36.5331, 'lon': 129.4094},
    '279': {'name': '구미', 'lat': 36.1306, 'lon': 128.3203},
    '281': {'name': '영천', 'lat': 35.9772, 'lon': 128.9514},
    '285': {'name': '거창', 'lat': 35.6717, 'lon': 127.9097},
    '288': {'name': '밀양', 'lat': 35.4914, 'lon': 128.7439},
    '289': {'name': '산청', 'lat': 35.4136, 'lon': 127.8786},
    '294': {'name': '거제', 'lat': 34.8881, 'lon': 128.6044},
    '295': {'name': '남해', 'lat': 34.8167, 'lon': 127.9261},
}


@dataclass
class WeatherObservation:
    """기상 관측 자료."""
    station_id: str
    station_name: str
    datetime: datetime
    temperature: float  # 기온 [°C]
    humidity: float  # 상대습도 [%]
    wind_speed: float  # 풍속 [m/s]
    wind_direction: float  # 풍향 [°]
    precipitation: float = 0.0  # 강수량 [mm]
    pressure: float = 1013.25  # 기압 [hPa]
    cloud_cover: float = 0.0  # 운량 [0-10]
    lat: float = 0.0
    lon: float = 0.0


@dataclass
class WeatherForecast:
    """기상 예보 자료."""
    datetime: datetime
    temperature: float
    humidity: float
    wind_speed: float
    wind_direction: float
    precipitation_prob: float = 0.0
    sky_condition: int = 1  # 1:맑음, 3:구름많음, 4:흐림


class KMAAPIClient:
    """기상청 API 클라이언트."""
    
    # ═══════════════════════════════════════════════════════════
    # 공공데이터포털 API 엔드포인트 (정확한 서비스명 기준)
    # ═══════════════════════════════════════════════════════════
    
    # 1. 기상청_지상(종관, ASOS) 시간자료 조회서비스
    #    https://www.data.go.kr/data/15057210/openapi.do
    #    승인: 자동승인
    ASOS_HOURLY_URL = "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"
    
    # 2. 기상청_지상(종관, ASOS) 일자료 조회서비스
    #    https://www.data.go.kr/data/15059093/openapi.do
    #    승인: 자동승인
    ASOS_DAILY_URL = "https://apis.data.go.kr/1360000/AsosDalyInfoService/getWthrDataList"
    
    # 3. 기상청_단기예보 조회서비스 (동네예보)
    #    https://www.data.go.kr/data/15084084/openapi.do
    FORECAST_URL = "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getVilageFcst"
    ULTRANCST_URL = "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getUltraSrtNcst"
    
    # 4. 한국천문연구원_출몰시각 정보 (일출/일몰)
    #    https://www.data.go.kr/data/15012688/openapi.do
    #    승인: 자동승인
    SUNRISE_URL = "https://apis.data.go.kr/B090041/openapi/service/RiseSetInfoService/getLCRiseSetInfo"
    
    # ※ AWS(방재기상관측) API는 공공기관만 사용 가능하여 제외
    # ※ 필요시 https://www.data.go.kr/data/15057084/openapi.do 에서 심의승인 필요
    
    # 레거시 호환
    ASOS_URL = ASOS_HOURLY_URL
    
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
    
    @property
    def last_error(self) -> Optional[str]:
        """마지막 오류 메시지."""
        return self._last_error
    
    def test_connection(self) -> bool:
        """
        API 연결 테스트.
        
        v3.15.1 수정: 
        - 필수 파라미터 dataCd, dateCd 추가 (코드 11 오류 해결)
        - 코드 03 (NODATA)도 API 연결 성공으로 처리
        - 테스트 날짜를 7일 전으로 변경 (데이터 확보 가능성 높음)
        - 실패 시 다른 날짜/관측소로 재시도
        
        Returns
        -------
        bool
            연결 성공 여부
        """
        try:
            # 테스트 날짜 후보: 7일 전, 14일 전, 30일 전
            test_dates = [
                datetime.now() - timedelta(days=7),
                datetime.now() - timedelta(days=14),
                datetime.now() - timedelta(days=30),
            ]
            
            # 테스트 관측소 후보: 서울, 인천, 수원
            test_stations = ['108', '112', '119']
            
            for test_date in test_dates:
                for station_id in test_stations:
                    params = {
                        'dataCd': 'ASOS',      # ★ 필수: 자료 구분 코드
                        'dateCd': 'HR',        # ★ 필수: 날짜 구분 코드 (시간)
                        'stnIds': station_id,
                        'startDt': test_date.strftime('%Y%m%d'),
                        'endDt': test_date.strftime('%Y%m%d'),
                        'startHh': '12',
                        'endHh': '12',
                        'numOfRows': '1',
                        'pageNo': '1',
                    }
                    
                    result = self._request(self.ASOS_HOURLY_URL, params)
                    
                    # 응답이 있으면 성공
                    if result and result.get('items'):
                        self._last_error = None
                        return True
                    
                    # 코드 03 (NODATA)도 연결은 성공
                    if self._last_error and '코드: 03' in self._last_error:
                        self._last_error = None
                        return True
                    
                    # 코드 00 (정상)인데 데이터만 없는 경우도 성공
                    if result is not None and isinstance(result, dict):
                        self._last_error = None
                        return True
                    
                    # 인증 오류(20, 30)면 바로 실패
                    if self._last_error and ('코드: 20' in self._last_error or '코드: 30' in self._last_error):
                        return False
            
            return False
            
        except Exception as e:
            self._last_error = str(e)
            return False
    
    def _request(self, url: str, params: Dict) -> Dict:
        """API 요청 실행."""
        from urllib.parse import quote, unquote
        
        service_key = self.api_key.strip()
        params['dataType'] = 'JSON'
        
        # serviceKey 제외한 파라미터 인코딩
        other_params = {k: v for k, v in params.items() if k != 'serviceKey'}
        query_string = urlencode(other_params)
        
        # ★ 키 형식 자동 감지
        is_encoded = '%' in service_key and ('%2B' in service_key or '%2F' in service_key or '%3D' in service_key)
        
        if is_encoded:
            encoded_key = service_key
        else:
            encoded_key = quote(service_key, safe='')
        
        full_url = f"{url}?serviceKey={encoded_key}&{query_string}"
        
        # ★ 디버그: URL 저장 (키는 마스킹)
        self._debug_url = f"{url}?serviceKey=***&{query_string}"
        
        try:
            req = Request(full_url)
            req.add_header('Accept', 'application/json')
            req.add_header('User-Agent', 'KLAM21-K/3.7')
            
            with urlopen(req, timeout=30) as response:
                raw_data = response.read().decode('utf-8')
                data = json.loads(raw_data)
                
                # ★ 디버그: 원본 응답 저장
                self._debug_response = raw_data[:500]  # 앞 500자만
                
            # 응답 코드 확인
            if 'response' in data:
                header = data['response'].get('header', {})
                result_code = header.get('resultCode', '99')
                result_msg = header.get('resultMsg', '')
                
                # ★ 디버그 정보
                self._debug_result_code = result_code
                self._debug_result_msg = result_msg
                
                # 인증 실패 시 반대 방식으로 재시도
                if result_code in ('20', '30') and not is_encoded:
                    full_url_retry = f"{url}?serviceKey={service_key}&{query_string}"
                    req_retry = Request(full_url_retry)
                    req_retry.add_header('Accept', 'application/json')
                    
                    with urlopen(req_retry, timeout=30) as resp2:
                        data = json.loads(resp2.read().decode('utf-8'))
                        if 'response' in data:
                            header = data['response'].get('header', {})
                            result_code = header.get('resultCode', '99')
                
                if result_code != '00':
                    error_msgs = {
                        '01': 'APPLICATION ERROR',
                        '02': 'DB ERROR',
                        '03': 'NODATA ERROR (데이터 없음 - 날짜/시간 확인)',
                        '04': 'HTTP ERROR',
                        '05': 'SERVICETIME OUT',
                        '10': 'INVALID REQUEST PARAMETER (파라미터 오류)',
                        '11': 'NO MANDATORY REQUEST PARAMETERS',
                        '12': 'NO OPENAPI SERVICE ERROR',
                        '20': 'SERVICE ACCESS DENIED (인증키 오류 - Decoding 키 확인)',
                        '21': 'TEMPORARILY DISABLE THE SERVICEKEY (키 일시 중지)',
                        '22': 'LIMITED NUMBER OF SERVICE REQUESTS EXCEEDS (호출 횟수 초과)',
                        '30': 'SERVICE KEY IS NOT REGISTERED (등록되지 않은 키)',
                        '31': 'DEADLINE HAS EXPIRED (사용기간 만료)',
                        '32': 'UNREGISTERED IP',
                        '99': '기타 오류'
                    }
                    self._last_error = f"{error_msgs.get(result_code, result_msg)} (코드: {result_code})"
                    return {}
                    
                return data['response'].get('body', {})
            
            return data
            
        except HTTPError as e:
            self._last_error = f"HTTP 오류: {e.code}"
            return {}
        except URLError as e:
            self._last_error = f"연결 오류: {e.reason}"
            return {}
        except json.JSONDecodeError as e:
            self._last_error = f"JSON 파싱 오류: {str(e)}"
            return {}
        except Exception as e:
            self._last_error = f"요청 오류: {str(e)}"
            return {}
    
    def get_asos_hourly(
        self,
        station_id: str,
        start_date: datetime,
        end_date: datetime,
        start_hour: int = 0,
        end_hour: int = 23
    ) -> List[WeatherObservation]:
        """
        ASOS(종관기상관측) 시간자료 조회.
        
        Parameters
        ----------
        station_id : str
            관측소 ID (예: '108' for 서울)
        start_date : datetime
            시작 날짜
        end_date : datetime
            종료 날짜
        start_hour : int
            시작 시간 (0-23)
        end_hour : int
            종료 시간 (0-23)
            
        Returns
        -------
        List[WeatherObservation]
            관측 자료 목록
        """
        params = {
            'numOfRows': 999,
            'pageNo': 1,
            'dataCd': 'ASOS',
            'dateCd': 'HR',
            'startDt': start_date.strftime('%Y%m%d'),
            'startHh': f'{start_hour:02d}',
            'endDt': end_date.strftime('%Y%m%d'),
            'endHh': f'{end_hour:02d}',
            'stnIds': station_id
        }
        
        body = self._request(self.ASOS_URL, params)
        
        if not body:
            return []
        
        items = body.get('items', {}).get('item', [])
        if not isinstance(items, list):
            items = [items] if items else []
        
        observations = []
        station_info = ASOS_STATIONS.get(station_id, {'name': station_id, 'lat': 0, 'lon': 0})
        
        for item in items:
            try:
                dt = datetime.strptime(f"{item['tm']}", '%Y-%m-%d %H:%M')
                
                obs = WeatherObservation(
                    station_id=station_id,
                    station_name=station_info['name'],
                    datetime=dt,
                    temperature=float(item.get('ta', 0) or 0),
                    humidity=float(item.get('hm', 0) or 0),
                    wind_speed=float(item.get('ws', 0) or 0),
                    wind_direction=float(item.get('wd', 0) or 0) * 10,  # 16방위 → 도
                    precipitation=float(item.get('rn', 0) or 0),
                    pressure=float(item.get('pa', 1013.25) or 1013.25),
                    cloud_cover=float(item.get('dc10Tca', 0) or 0),
                    lat=station_info['lat'],
                    lon=station_info['lon']
                )
                observations.append(obs)
            except (KeyError, ValueError) as e:
                continue
        
        return observations
    
    def get_asos_daily(
        self,
        station_id: str,
        start_date: datetime,
        end_date: datetime
    ) -> List[Dict]:
        """
        ASOS 일자료 조회 (오래된 데이터도 조회 가능).
        
        Parameters
        ----------
        station_id : str
            관측소 ID
        start_date, end_date : datetime
            조회 기간
            
        Returns
        -------
        List[Dict]
            일자료 목록 (일최저/최고/평균 기온, 일사량, 운량 등)
        """
        params = {
            'numOfRows': 999,
            'pageNo': 1,
            'dataCd': 'ASOS',
            'dateCd': 'DAY',
            'startDt': start_date.strftime('%Y%m%d'),
            'endDt': end_date.strftime('%Y%m%d'),
            'stnIds': station_id
        }
        
        body = self._request(self.ASOS_DAILY_URL, params)
        
        if not body:
            return []
        
        items = body.get('items', {}).get('item', [])
        if not isinstance(items, list):
            items = [items] if items else []
        
        daily_data = []
        station_info = ASOS_STATIONS.get(station_id, {'name': station_id, 'lat': 0, 'lon': 0})
        
        for item in items:
            try:
                daily_data.append({
                    'date': item.get('tm', ''),
                    'station_id': station_id,
                    'station_name': station_info['name'],
                    'avg_temp': float(item.get('avgTa', 0) or 0),      # 평균기온
                    'min_temp': float(item.get('minTa', 0) or 0),      # 최저기온
                    'max_temp': float(item.get('maxTa', 0) or 0),      # 최고기온
                    'avg_humidity': float(item.get('avgRhm', 0) or 0), # 평균습도
                    'avg_wind_speed': float(item.get('avgWs', 0) or 0),# 평균풍속
                    'max_wind_speed': float(item.get('maxWs', 0) or 0),# 최대풍속
                    'precipitation': float(item.get('sumRn', 0) or 0), # 일강수량
                    'sunshine_hours': float(item.get('sumSsHr', 0) or 0), # 일조시간
                    'solar_radiation': float(item.get('sumGsr', 0) or 0), # 일사량 MJ/m²
                    'avg_cloud_cover': float(item.get('avgTca', 0) or 0), # 평균운량 (1/10)
                    'lat': station_info['lat'],
                    'lon': station_info['lon']
                })
            except (KeyError, ValueError):
                continue
        
        return daily_data
    
    def get_aws_hourly(
        self,
        station_id: str,
        date: datetime,
        hour: int = None
    ) -> List[WeatherObservation]:
        """
        AWS(자동기상관측) 시간자료 조회.
        
        ⚠️ 주의: AWS API는 공공기관에만 제공됩니다 (심의승인 필요).
        일반 사용자는 ASOS API를 사용하세요.
        
        Returns
        -------
        List[WeatherObservation]
            빈 목록 (API 사용 불가)
        """
        self._last_error = (
            "AWS API는 공공기관에만 제공됩니다.\n"
            "일반 사용자는 ASOS 시간/일자료를 사용하세요.\n"
            "AWS API 신청: https://www.data.go.kr/data/15057084/openapi.do"
        )
        return []
        
        return observations
    
    def get_sunrise_sunset(
        self,
        date: datetime,
        lat: float,
        lon: float
    ) -> Dict[str, str]:
        """
        일출/일몰 시간 조회.
        
        Parameters
        ----------
        date : datetime
            조회 날짜
        lat, lon : float
            좌표
            
        Returns
        -------
        Dict
            {'sunrise': 'HH:MM', 'sunset': 'HH:MM', 'civil_twilight_start': ..., ...}
        """
        params = {
            'locdate': date.strftime('%Y%m%d'),
            'latitude': lat,
            'longitude': lon,
            'dnYn': 'N'  # 일출/일몰만
        }
        
        body = self._request(self.SUNRISE_URL, params)
        
        if not body:
            # 기본값 반환 (한국 기준 대략적인 시간)
            return {
                'sunrise': '06:30',
                'sunset': '18:30',
                'civil_twilight_start': '06:00',
                'civil_twilight_end': '19:00'
            }
        
        items = body.get('items', {}).get('item', {})
        if isinstance(items, list):
            items = items[0] if items else {}
        
        def format_time(t):
            if not t:
                return ''
            t = str(t).zfill(4)
            return f"{t[:2]}:{t[2:]}"
        
        return {
            'sunrise': format_time(items.get('sunrise', '')),
            'sunset': format_time(items.get('sunset', '')),
            'civil_twilight_start': format_time(items.get('civile', '')),
            'civil_twilight_end': format_time(items.get('civils', ''))
        }
    
    def get_klam21_weather_data(
        self,
        station_id: str,
        date: datetime,
        use_daily: bool = False
    ) -> Dict:
        """
        KLAM21 시뮬레이션용 기상 데이터 통합 조회.
        
        Parameters
        ----------
        station_id : str
            관측소 ID
        date : datetime
            조회 날짜
        use_daily : bool
            일자료 사용 여부 (오래된 데이터용)
            
        Returns
        -------
        Dict
            KLAM21 입력용 기상 데이터 + 파생 변수
        """
        result = {
            'date': date.strftime('%Y-%m-%d'),
            'station_id': station_id,
            'station_name': ASOS_STATIONS.get(station_id, {}).get('name', station_id),
            'T_air': 5.0,
            'T_min': 0.0,
            'T_max': 15.0,
            'RH': 80.0,
            'wind_speed': 1.0,
            'wind_direction': 0.0,
            'cloud_cover': 0.2,
            'precipitation': 0.0,
            'solar_radiation': 0.0,
            'sunshine_hours': 0.0,
            'pressure': 1013.25,
            'sunrise': '06:30',
            'sunset': '18:30',
            'data_source': 'default'
        }
        
        # 1. 시간자료 시도
        if not use_daily:
            hourly = self.get_asos_hourly(
                station_id=station_id,
                start_date=date,
                end_date=date,
                start_hour=0,
                end_hour=23
            )
            
            if hourly:
                temps = [o.temperature for o in hourly]
                result.update({
                    'T_air': sum(temps) / len(temps),
                    'T_min': min(temps),
                    'T_max': max(temps),
                    'RH': sum(o.humidity for o in hourly) / len(hourly),
                    'wind_speed': sum(o.wind_speed for o in hourly) / len(hourly),
                    'cloud_cover': sum(o.cloud_cover for o in hourly) / len(hourly) / 10,
                    'pressure': sum(o.pressure for o in hourly) / len(hourly),
                    'precipitation': sum(o.precipitation for o in hourly),
                    'data_source': 'hourly',
                    'hourly_count': len(hourly)
                })
        
        # 2. 일자료 사용 (시간자료 없거나 use_daily=True)
        if result['data_source'] == 'default' or use_daily:
            daily = self.get_asos_daily(
                station_id=station_id,
                start_date=date,
                end_date=date
            )
            
            if daily:
                d = daily[0]
                result.update({
                    'T_air': d['avg_temp'],
                    'T_min': d['min_temp'],
                    'T_max': d['max_temp'],
                    'RH': d['avg_humidity'],
                    'wind_speed': d['avg_wind_speed'],
                    'cloud_cover': d['avg_cloud_cover'] / 10,
                    'precipitation': d['precipitation'],
                    'solar_radiation': d['solar_radiation'],
                    'sunshine_hours': d['sunshine_hours'],
                    'data_source': 'daily'
                })
        
        # 3. 일출/일몰 (별도 API - 실패해도 기본값 사용)
        station_info = ASOS_STATIONS.get(station_id, {'lat': 37.5, 'lon': 127.0})
        try:
            sun_times = self.get_sunrise_sunset(date, station_info['lat'], station_info['lon'])
            result.update(sun_times)
        except:
            pass
        
        # 4. ★ 파생 변수 계산 (KLAM21 핵심)
        result.update(self._calculate_derived_variables(result))
        
        return result
    
    def _calculate_derived_variables(self, weather: Dict) -> Dict:
        """
        KLAM21에 필요한 파생 기상 변수 계산.
        
        Parameters
        ----------
        weather : Dict
            기본 기상 데이터
            
        Returns
        -------
        Dict
            파생 변수들
        """
        T = weather.get('T_air', 5.0)
        RH = weather.get('RH', 80.0)
        cloud = weather.get('cloud_cover', 0.2)
        wind = weather.get('wind_speed', 1.0)
        T_min = weather.get('T_min', 0.0)
        T_max = weather.get('T_max', 15.0)
        
        derived = {}
        
        # 1. 이슬점온도 (Magnus 공식)
        # Td = (243.04 * α) / (17.625 - α), α = ln(RH/100) + (17.625*T)/(243.04+T)
        if RH > 0:
            alpha = np.log(RH / 100.0) + (17.625 * T) / (243.04 + T)
            T_dew = (243.04 * alpha) / (17.625 - alpha)
        else:
            T_dew = T - 10  # 건조 시 근사값
        derived['T_dew'] = round(T_dew, 1)
        
        # 2. 이슬점 도달 시간 예측 (선형 냉각 가정)
        # 일변화폭과 현재 기온으로 야간 냉각 예측
        cooling_rate = (T_max - T_min) / 12.0  # 야간 12시간 냉각률
        if cooling_rate > 0:
            hours_to_dew = max(0, (T - T_dew) / cooling_rate)
        else:
            hours_to_dew = 0
        derived['hours_to_dew'] = round(hours_to_dew, 1)
        
        # 3. 복사냉각 계수 (운량 기반)
        # 맑은 밤: 약 -100 W/m² 복사 손실
        # 구름 있으면 복사냉각 감소
        L_net_clear = -100  # W/m² (맑은 밤 기준)
        cloud_factor = 1 - 0.8 * cloud  # 운량 효과 (0=완전흐림→0.2, 1=맑음→1.0)
        L_net = L_net_clear * cloud_factor
        derived['radiative_cooling'] = round(L_net, 1)  # W/m²
        
        # 4. 냉기류 형성 가능성 지표 (0-100)
        # 조건: 맑음, 약풍, 습함, 일변화폭 큼
        score = 0
        
        # 운량 (맑을수록 좋음)
        score += (1 - cloud) * 30  # 최대 30점
        
        # 풍속 (약할수록 좋음)
        if wind < 1.0:
            score += 25
        elif wind < 2.0:
            score += 20
        elif wind < 3.0:
            score += 10
        
        # 습도 (적당히 높을수록 안개 가능)
        if 70 <= RH <= 95:
            score += 20
        elif RH > 95:
            score += 15
        elif RH < 50:
            score += 5
        else:
            score += 10
        
        # 일변화폭 (클수록 강한 냉각)
        diurnal_range = T_max - T_min
        if diurnal_range > 15:
            score += 25
        elif diurnal_range > 10:
            score += 20
        elif diurnal_range > 5:
            score += 15
        else:
            score += 5
        
        derived['cold_pool_potential'] = min(100, int(score))
        
        # 5. 안개 형성 가능성
        fog_potential = 0
        if T - T_dew < 2:  # 이슬점 차이 2도 미만
            fog_potential += 40
        elif T - T_dew < 4:
            fog_potential += 25
        if RH > 90:
            fog_potential += 30
        elif RH > 80:
            fog_potential += 20
        if wind < 2:
            fog_potential += 20
        if cloud < 0.3:
            fog_potential += 10
        derived['fog_potential'] = min(100, fog_potential)
        
        # 6. 결빙 위험도
        icing_risk = 0
        if T_min < 0:
            icing_risk += 40
        elif T_min < 3:
            icing_risk += 20
        if T - T_dew < 2:
            icing_risk += 30
        if RH > 85:
            icing_risk += 20
        if weather.get('precipitation', 0) > 0 and T < 3:
            icing_risk += 30
        derived['icing_risk'] = min(100, icing_risk)
        
        # 7. 야간 시간 계산
        try:
            sunrise = weather.get('sunrise', '06:30')
            sunset = weather.get('sunset', '18:30')
            sr_h, sr_m = map(int, sunrise.split(':'))
            ss_h, ss_m = map(int, sunset.split(':'))
            daylight_hours = (ss_h + ss_m/60) - (sr_h + sr_m/60)
            night_hours = 24 - daylight_hours
        except:
            night_hours = 12
        derived['night_hours'] = round(night_hours, 1)
        
        return derived
    
    def get_nearby_stations(
        self,
        center_lat: float,
        center_lon: float,
        radius_km: float = 50.0,
        max_stations: int = 5
    ) -> List[Dict]:
        """
        지정 좌표 근처 관측소 검색.
        
        Parameters
        ----------
        center_lat, center_lon : float
            중심 좌표 (위도, 경도)
        radius_km : float
            검색 반경 [km]
        max_stations : int
            최대 반환 개수
            
        Returns
        -------
        List[Dict]
            관측소 정보 목록 (거리순 정렬)
        """
        stations = []
        
        for stn_id, info in ASOS_STATIONS.items():
            # 간단한 거리 계산 (유클리드)
            dlat = (info['lat'] - center_lat) * 111  # 위도 1도 ≈ 111km
            dlon = (info['lon'] - center_lon) * 88   # 경도 1도 ≈ 88km (한국 위도)
            dist = np.sqrt(dlat**2 + dlon**2)
            
            if dist <= radius_km:
                stations.append({
                    'id': stn_id,
                    'name': info['name'],
                    'lat': info['lat'],
                    'lon': info['lon'],
                    'distance_km': round(dist, 1)
                })
        
        # 거리순 정렬
        stations.sort(key=lambda x: x['distance_km'])
        
        return stations[:max_stations]
    
    def get_observations_for_region(
        self,
        center_lat: float,
        center_lon: float,
        date: datetime,
        start_hour: int = 18,
        end_hour: int = 6,
        radius_km: float = 50.0
    ) -> List[WeatherObservation]:
        """
        지역 주변 관측소의 야간 관측자료 조회.
        
        Parameters
        ----------
        center_lat, center_lon : float
            대상지 중심 좌표
        date : datetime
            날짜 (야간 시작일)
        start_hour : int
            시작 시간 (기본 18시)
        end_hour : int
            종료 시간 (기본 익일 6시)
        radius_km : float
            검색 반경
            
        Returns
        -------
        List[WeatherObservation]
            관측 자료 목록
        """
        # 근처 관측소 검색
        stations = self.get_nearby_stations(center_lat, center_lon, radius_km)
        
        if not stations:
            self._last_error = "근처에 관측소가 없습니다"
            return []
        
        all_observations = []
        
        # 야간 데이터 (18시 ~ 익일 6시)
        end_date = date + timedelta(days=1) if end_hour < start_hour else date
        
        for stn in stations:
            obs = self.get_asos_hourly(
                station_id=stn['id'],
                start_date=date,
                end_date=end_date,
                start_hour=start_hour,
                end_hour=end_hour
            )
            all_observations.extend(obs)
        
        return all_observations
    
    def get_forecast_grid(self, lat: float, lon: float) -> Tuple[int, int]:
        """
        위경도를 동네예보 격자 좌표로 변환.
        
        LCC (Lambert Conformal Conic) 투영 사용.
        """
        import math
        
        # 격자 파라미터
        RE = 6371.00877  # 지구 반경 [km]
        GRID = 5.0       # 격자 간격 [km]
        SLAT1 = 30.0     # 표준 위도 1
        SLAT2 = 60.0     # 표준 위도 2
        OLON = 126.0     # 기준점 경도
        OLAT = 38.0      # 기준점 위도
        XO = 43          # 기준점 X좌표
        YO = 136         # 기준점 Y좌표
        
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
    
    def get_village_forecast(
        self,
        lat: float,
        lon: float,
        base_date: Optional[datetime] = None
    ) -> List[WeatherForecast]:
        """
        동네예보 조회.
        
        Parameters
        ----------
        lat, lon : float
            좌표
        base_date : datetime, optional
            기준 날짜/시간 (기본: 현재)
            
        Returns
        -------
        List[WeatherForecast]
            예보 목록
        """
        if base_date is None:
            base_date = datetime.now()
        
        # 발표시각 결정 (02, 05, 08, 11, 14, 17, 20, 23시)
        base_times = [2, 5, 8, 11, 14, 17, 20, 23]
        current_hour = base_date.hour
        
        base_time = 23
        for bt in reversed(base_times):
            if current_hour >= bt + 1:  # 발표 후 1시간 여유
                base_time = bt
                break
        else:
            # 전날 23시 발표
            base_date = base_date - timedelta(days=1)
            base_time = 23
        
        nx, ny = self.get_forecast_grid(lat, lon)
        
        params = {
            'numOfRows': 1000,
            'pageNo': 1,
            'base_date': base_date.strftime('%Y%m%d'),
            'base_time': f'{base_time:02d}00',
            'nx': nx,
            'ny': ny
        }
        
        body = self._request(self.FORECAST_URL, params)
        
        if not body:
            return []
        
        items = body.get('items', {}).get('item', [])
        if not isinstance(items, list):
            items = [items] if items else []
        
        # 시간별로 그룹화
        forecasts_by_time = {}
        
        for item in items:
            fcst_date = item.get('fcstDate', '')
            fcst_time = item.get('fcstTime', '')
            category = item.get('category', '')
            value = item.get('fcstValue', '')
            
            key = f"{fcst_date}{fcst_time}"
            
            if key not in forecasts_by_time:
                forecasts_by_time[key] = {
                    'datetime': datetime.strptime(f"{fcst_date} {fcst_time}", '%Y%m%d %H%M'),
                    'TMP': None, 'REH': None, 'WSD': None, 'VEC': None,
                    'POP': None, 'SKY': None
                }
            
            forecasts_by_time[key][category] = value
        
        # WeatherForecast 객체로 변환
        forecasts = []
        
        for key, data in sorted(forecasts_by_time.items()):
            try:
                fc = WeatherForecast(
                    datetime=data['datetime'],
                    temperature=float(data['TMP']) if data['TMP'] else 0,
                    humidity=float(data['REH']) if data['REH'] else 50,
                    wind_speed=float(data['WSD']) if data['WSD'] else 0,
                    wind_direction=float(data['VEC']) if data['VEC'] else 0,
                    precipitation_prob=float(data['POP']) if data['POP'] else 0,
                    sky_condition=int(data['SKY']) if data['SKY'] else 1
                )
                forecasts.append(fc)
            except (ValueError, TypeError):
                continue
        
        return forecasts


class WeatherInterpolator:
    """기상 관측자료 공간 보간."""
    
    @staticmethod
    def idw_interpolate(
        observations: List[WeatherObservation],
        target_lat: np.ndarray,
        target_lon: np.ndarray,
        variable: str = 'temperature',
        power: float = 2.0
    ) -> np.ndarray:
        """
        역거리 가중법(IDW) 보간 - 벡터화 버전 (고속).
        
        Parameters
        ----------
        observations : List[WeatherObservation]
            관측 자료
        target_lat, target_lon : np.ndarray
            보간 대상 좌표 배열
        variable : str
            보간 변수 ('temperature', 'humidity', 'wind_speed')
        power : float
            거리 가중치 지수
            
        Returns
        -------
        np.ndarray
            보간된 값 배열
        """
        if not observations:
            return np.full_like(target_lat, np.nan)
        
        # 관측값 추출
        obs_lats = np.array([o.lat for o in observations])
        obs_lons = np.array([o.lon for o in observations])
        obs_values = np.array([getattr(o, variable) for o in observations])
        
        # NaN 값 제거
        valid_mask = ~np.isnan(obs_values)
        if not np.any(valid_mask):
            return np.full_like(target_lat, np.nan, dtype=float)
        
        obs_lats = obs_lats[valid_mask]
        obs_lons = obs_lons[valid_mask]
        obs_values = obs_values[valid_mask]
        
        n_obs = len(obs_values)
        shape = target_lat.shape
        
        # ═══ 벡터화된 IDW 계산 ═══
        # 격자를 1D로 펼침
        target_lat_flat = target_lat.flatten()
        target_lon_flat = target_lon.flatten()
        n_points = len(target_lat_flat)
        
        # 거리 계산 (broadcasting)
        # shape: (n_points, n_obs)
        dlat = (target_lat_flat[:, np.newaxis] - obs_lats[np.newaxis, :]) * 111  # km
        dlon = (target_lon_flat[:, np.newaxis] - obs_lons[np.newaxis, :]) * 88   # km
        distances = np.sqrt(dlat**2 + dlon**2)
        
        # 매우 가까운 점 처리 (0 거리 방지)
        distances = np.maximum(distances, 0.001)  # 최소 1m
        
        # IDW 가중치
        weights = 1.0 / (distances ** power)
        
        # 가중 평균
        weighted_sum = np.sum(weights * obs_values[np.newaxis, :], axis=1)
        weight_total = np.sum(weights, axis=1)
        
        result_flat = weighted_sum / weight_total
        
        # 원래 shape로 복원
        return result_flat.reshape(shape)
    
    @staticmethod
    def interpolate_to_grid(
        observations: List[WeatherObservation],
        dem_shape: Tuple[int, int],
        geotransform: Tuple,
        variables: List[str] = None,
        dem_crs_epsg: int = 5186
    ) -> Dict[str, np.ndarray]:
        """
        DEM 격자에 기상자료 보간.
        
        Parameters
        ----------
        observations : List[WeatherObservation]
            관측 자료
        dem_shape : Tuple[int, int]
            DEM 배열 크기 (ny, nx)
        geotransform : Tuple
            GDAL GeoTransform
        variables : List[str]
            보간할 변수 목록
        dem_crs_epsg : int
            DEM 좌표계 EPSG 코드 (기본: 5186)
            
        Returns
        -------
        Dict[str, np.ndarray]
            변수별 보간 결과
        """
        if variables is None:
            variables = ['temperature', 'humidity', 'wind_speed', 'wind_direction']
        
        ny, nx = dem_shape
        
        # DEM 좌표 격자 생성 (투영좌표)
        x_proj = np.arange(nx) * geotransform[1] + geotransform[0]
        y_proj = np.arange(ny) * geotransform[5] + geotransform[3]
        x_grid, y_grid = np.meshgrid(x_proj, y_proj)
        
        # ═══ 투영좌표 → 위경도 변환 ═══
        # DEM이 투영좌표계(미터)인 경우 위경도로 변환
        try:
            from pyproj import Transformer
            
            # 투영좌표인지 확인 (x좌표가 큰 숫자면 투영좌표)
            if abs(geotransform[0]) > 1000:  # 투영좌표 (미터 단위)
                # EPSG:5186 (Korea 2000) → EPSG:4326 (WGS84)
                transformer = Transformer.from_crs(
                    f"EPSG:{dem_crs_epsg}", "EPSG:4326", always_xy=True
                )
                lon_grid, lat_grid = transformer.transform(x_grid, y_grid)
            else:
                # 이미 위경도
                lon_grid, lat_grid = x_grid, y_grid
                
        except ImportError:
            # pyproj 없으면 QGIS 사용
            try:
                from qgis.core import QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsProject, QgsPointXY
                
                if abs(geotransform[0]) > 1000:  # 투영좌표
                    src_crs = QgsCoordinateReferenceSystem(f"EPSG:{dem_crs_epsg}")
                    dst_crs = QgsCoordinateReferenceSystem("EPSG:4326")
                    transform = QgsCoordinateTransform(src_crs, dst_crs, QgsProject.instance())
                    
                    lon_grid = np.zeros_like(x_grid)
                    lat_grid = np.zeros_like(y_grid)
                    
                    # 격자점 변환 (최적화: 모서리만 변환하고 보간)
                    corners_x = [x_proj[0], x_proj[-1], x_proj[0], x_proj[-1]]
                    corners_y = [y_proj[0], y_proj[0], y_proj[-1], y_proj[-1]]
                    corners_lon = []
                    corners_lat = []
                    
                    for cx, cy in zip(corners_x, corners_y):
                        pt = transform.transform(QgsPointXY(cx, cy))
                        corners_lon.append(pt.x())
                        corners_lat.append(pt.y())
                    
                    # 선형 보간으로 전체 격자 채우기
                    lon_min = min(corners_lon)
                    lon_max = max(corners_lon)
                    lat_min = min(corners_lat)
                    lat_max = max(corners_lat)
                    
                    lon_grid, lat_grid = np.meshgrid(
                        np.linspace(lon_min, lon_max, nx),
                        np.linspace(lat_max, lat_min, ny)  # y축 반전
                    )
                else:
                    lon_grid, lat_grid = x_grid, y_grid
            except:
                # 변환 실패 시 근사 변환 (한국 중부 기준)
                if abs(geotransform[0]) > 1000:
                    # EPSG:5186 근사 역변환
                    # 중심: 127°E, 38°N, 축척계수 1.0
                    lon_grid = (x_grid - 200000) / 88000 + 127.0
                    lat_grid = (y_grid - 500000) / 111000 + 38.0
                else:
                    lon_grid, lat_grid = x_grid, y_grid
        
        results = {}
        
        for var in variables:
            results[var] = WeatherInterpolator.idw_interpolate(
                observations, lat_grid, lon_grid, var
            )
        
        return results


def calculate_real_temperature(
    T_base: np.ndarray,
    T_deviation: np.ndarray,
    dem: np.ndarray = None,
    lapse_rate: float = 0.0065
) -> np.ndarray:
    """
    실제 기온 계산.
    
    T_real = T_base - ΔT_klam - (고도 보정)
    
    Parameters
    ----------
    T_base : np.ndarray
        기상청 관측 보간 기온 [°C]
    T_deviation : np.ndarray
        KLAM21 냉기류 냉각량 [K]
    dem : np.ndarray, optional
        고도 [m] (고도 보정용)
    lapse_rate : float
        기온감률 [K/m], 기본 0.0065
        
    Returns
    -------
    np.ndarray
        실제 예상 기온 [°C]
    """
    T_real = T_base - T_deviation
    
    # 고도 보정 (선택)
    if dem is not None:
        ref_elevation = np.mean(dem)
        elevation_diff = dem - ref_elevation
        T_real = T_real - lapse_rate * elevation_diff
    
    return T_real


# 편의 함수
def load_api_key(filepath: str = None) -> Optional[str]:
    """
    API 키 파일에서 로드.
    
    Parameters
    ----------
    filepath : str, optional
        키 파일 경로. 없으면 기본 위치 검색.
        
    Returns
    -------
    str or None
        API 키
    """
    search_paths = [
        filepath,
        'api_key.txt',
        os.path.expanduser('~/.klam21_api_key'),
        os.path.join(os.path.dirname(__file__), '..', 'api_key.txt')
    ]
    
    for path in search_paths:
        if path and os.path.exists(path):
            try:
                with open(path, 'r') as f:
                    return f.read().strip()
            except:
                continue
    
    return None


def save_api_key(api_key: str, filepath: str = None) -> bool:
    """
    API 키 파일에 저장.
    
    Parameters
    ----------
    api_key : str
        API 키
    filepath : str, optional
        저장 경로
        
    Returns
    -------
    bool
        성공 여부
    """
    if filepath is None:
        filepath = os.path.expanduser('~/.klam21_api_key')
    
    try:
        with open(filepath, 'w') as f:
            f.write(api_key)
        return True
    except:
        return False
