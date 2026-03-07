# KLAM21-K 기여 가이드

KLAM21-K에 관심을 가져 주셔서 감사합니다!

## 기여 방법

### 버그 리포트

[Issues](https://github.com/vomseok/KLAM21-K/issues)에 다음 정보와 함께 등록해 주세요:
- KLAM21-K 버전, QGIS 버전, OS
- 재현 절차
- 기대 동작 vs 실제 동작
- 스크린샷 (해당 시)

### 코드 기여

1. Fork → 브랜치 생성 (`git checkout -b feature/your-feature`)
2. 변경 후 테스트 통과 확인 (`python tests/test_v4_verification.py`)
3. 커밋 (`git commit -m "Add: 기능 설명"`)
4. Push → Pull Request 생성

### 커밋 메시지 규칙

- `Add:` 새 기능
- `Fix:` 버그 수정
- `Update:` 기존 기능 수정
- `Docs:` 문서 변경
- `Refactor:` 코드 구조 개선
- `Data:` 데이터/매개변수 변경

### 코드 스타일

- PEP 8 준수
- 타입 힌트 권장
- Docstring: Google 스타일
- 한글 주석 허용

### 매개변수 변경 시 필수사항

α, Pmax, 토지이용 a값 등 물리 매개변수를 변경할 경우:
1. 변경 근거를 Docstring에 명시 (데이터 출처, 계산 방법)
2. `tests/test_v4_verification.py` 테스트 갱신
3. `CHANGELOG.md` 기록
4. 관련 원고(논문) 참조 추가

### 검증 데이터 기여

관측 자료와의 비교 결과를 공유해 주시면 모델 개선에 도움이 됩니다:
- 테더존데 연직 기온 프로파일
- AWS 냉기류 풍속/풍향
- 드론 열화상 자료

## 라이선스

기여하신 코드는 [MIT License](LICENSE) 하에 배포됩니다.
