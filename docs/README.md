# 프로젝트 문서

WaferGuard는 전처리 에이전트, SECOM 머신러닝, WM-811K 딥러닝의 세 영역으로 구성한다. 전체 소개와 각 영역의 구현 상태는 루트 [README](../README.md)를 따른다.

| 영역 | 문서 | 상태 |
| --- | --- | --- |
| SECOM 머신러닝 | [SECOM 문서 목록](README.md#secom-문서), [실행 안내](secom/USAGE.md) | 개발 결과·후보 모델 계약·실행 방법 기록 |
| 범용 전처리 에이전트 | [사용 안내·현재 상태](agents/GUIDE.md), [단일 설계](agents/DESIGN.md) | 지원·검증·후속 범위는 사용 안내 한 곳에서 관리 |
| WM-811K 딥러닝 | [전처리·학습 설계](WM811K/PREPROCESSING_DESIGN.md), [실행 안내](WM811K/CACHE_DATASET.md), [결과 보고서](../reports/wm811k/report.md) | 학습 39회·Validation 기반 후보 동결·동결 후보 6개의 최종 Test 평가 완료 |

WM 전처리의 검증·분할·변환·캐시·Dataset, 3모델 학습·Validation 비교와 동결 후보의 최종 평가를 구현했습니다. 수치와 해석은 [결과 보고서](../reports/wm811k/report.md#22-최종-test-결과)에 있습니다. 과거 평가 분할과 현재 Test의 표본 겹침은 미확인입니다. 두 데이터셋의 학습·평가는 독립적으로 수행합니다.

전체 기한은 **2026-11-05**다. [프로젝트 마무리 일정](PROJECT_SCHEDULE.md)에 전처리(10/12~10/18), 에이전트(10/19~10/25), 테스트·보고서·발표자료 준비(10/26~11/05)의 완료 기준을 정리한다.

## 에이전트 문서

- [사용 안내·현재 상태](agents/GUIDE.md): 통합 작업·고급 도구 사용법, 검증 범위와 현재 제한
- [단일 설계 기준](agents/DESIGN.md): 구성도·공통/유형별 책임·입력/모듈 계약·동의/복구·LLM 전달·SEC-01~16
- [저장 facts 기반 화면 표 검증](agents/guides/UI_DISPLAY_ACCEPTANCE.md): 재사용 가능한 자동·실제 UI 검증 절차와 CSV 적용 확인 표의 기준 사례
- `agents/guides/`: 기능별 CLI 실행·승인·결과 확인 절차
- `agents/security/`: AppContainer·Job·파일 권한·네트워크 실측 절차

에이전트는 CSV v2 구현·실제 합성 사례 확인을 마치고 안정화하는 범위입니다. 추가 표형 형식(T2~T4)과 일반 복구·외부 API는 보류하며, 현재의 미검증 항목은 GUIDE에서 확인합니다.

구성도는 [프로젝트 전체](../README.md#전체-구성도), [에이전트 책임·내부 구조](agents/DESIGN.md#책임-구분), [격리 경계](agents/DESIGN.md#appcontainer-허용차단-구성도)에서 볼 수 있습니다. 정적 SVG와 HTML·편집 원본은 `docs/architecture/`에 함께 둡니다. 프로젝트 전체 구성도의 현재 기준은 README의 Mermaid 그림입니다. `docs/architecture/`의 그림은 커밋 `4fd209c` 시점의 구조 기록이므로 현재 지원·검증 상태는 영역별 안내를 따릅니다. 별도의 설계 기준 문서는 추가하지 않습니다.

현재 상태를 여러 문서에 복제하거나 날짜별 구현 기록을 추가하지 않습니다. SECOM·WM의 실험/도메인 문서는 아래에서 별도로 관리합니다.

## WM-811K 문서
- [입력 캐시·PyTorch Dataset](WM811K/CACHE_DATASET.md): 처리 흐름·분할 컬럼·학습 연결·실행 명령과 현재 실험 상태를 포함합니다.
- [입력 변환·패턴 보존 검사](WM811K/TRANSFORM_CHECK.md): 128 입력·2채널·Train/Validation 변환 검사와 시각 예시. Test 맵은 별도 캐시 단계에서 처리합니다.
- [충돌 제외·그룹 분할 실행](WM811K/GROUP_SPLIT.md): 그룹 분할 계약·승인·실행 방법. 현재 실험은 `group_v1` 분할을 사용했습니다.
- [EDA 해설 보고서](../reports/wm811k/report.md): analysis.ipynb의 분포·상관관계·패턴 예시 해석.
- [전처리·학습 설계](WM811K/PREPROCESSING_DESIGN.md): 데이터 계약, 분할·변환 방법, 학습·평가 범위와 한계.

원본·가공 데이터, 모델 가중치와 실행별 보고서는 저장소에 포함하지 않습니다. 코드·설정·테스트와 핵심 요약만 관리합니다.

## SECOM 문서

### 현재 결과와 사용 계약

- [GitHub 공개 결과 요약](../reports/README.md#secom-공개-결과-요약): 센서 축소 비교·90%/80% 개발 결과·저장 및 복원 검증 집계

- [로그 인덱스](secom/LOG_INDEX.md): 실험 로그 분류·이동 전후 경로·저장 모델의 고정 출처 경로

- [머신러닝 결과 요약](secom/SECOM_ML_SUMMARY.md): V2 비교 실험·고정 센서 후보·90%/80% 시나리오의 결과와 한계
- [V2 Model Card](secom/model_card_v2.md): 저장 모델의 센서 목록·학습 범위·성능·입력 계약·환경
- [실험 보고서](secom/report.md): 초기 탐색부터 V2까지의 이력. 고정 센서 개발 결과는 35.4절, 기존 Test 비교는 35.5절, 팀원 후보 대조는 36절

### 실행과 재현 조건

- [상세 실행 안내](secom/USAGE.md): 환경·데이터 생성·실험·V2 저장/복원·추론·분석 노트북과 남은 제출 확인
- [Dataset Profile 작성법](secom/DATASET_PROFILE.md): 공통 설정과 데이터셋별 JSON 입력 계약

- [통합 실험 노트](secom/EXPERIMENT_NOTES.md): V1 S/M 설정, V2 가중치·결측·센서 축소, 고정 센서 선택 시점과 OOF, 재현 명령

실행 명령은 USAGE, 비교 조건·근거 경로는 실험 노트, 상세 결과는 보고서, 현재 후보 계약은 버전별 Model Card를 기준으로 합니다. ML 요약은 독자용 결론이며 모델 계약을 대체하지 않습니다. 완료된 계획·회의·평가 준비 과정은 Git에서 확인하고 반복 갱신하지 않습니다.

### V1 보존 이력

- [V1 Model Card](secom/model_card.md)

V1의 성능·문턱을 V2 저장 모델의 값으로 사용하지 않는다. 구간별 센서 재선택 실험과 고정 센서 모델의 평가 범위도 구분한다.

실행 명령의 파일 경로는 **프로젝트 루트 기준**이다. 문서를 이 폴더로 이동해도 학습 코드·데이터·로그·모델 경로는 변경하지 않는다. 그림과 분석 노트북은 `reports/`, 로그는 `logs/`, 모델 객체는 `models/`에 유지한다. 폴더 이동 전 문서의 상대 링크는 새 위치 기준으로 수정했다.
