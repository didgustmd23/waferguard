# WaferGuard

> 전처리 에이전트·센서 기반 머신러닝·웨이퍼맵 딥러닝으로 구성하는 반도체 품질 분석 프로토타입

[![전처리 에이전트 통합 작업 화면 — 요청·동의·LLM 권장안·질문·계획 확인·적용·결과 보고서](docs/agents/media/agent_intro.gif)](docs/agents/media/agent_intro.mp4)

▶ 이미지를 누르면 자막이 있는 [전체 영상(MP4, 64초)](docs/agents/media/agent_intro.mp4)으로 이동합니다. 공개 Titanic 데이터와 로컬 모델 qwen3.5:9b로 전처리 에이전트의 통합 작업을 실제 실행한 화면입니다. 모델 의견은 앱이 "확인된 사실 아님"으로 구분해 표시합니다.

[실행 환경](#실행-환경) · [빠른 시작](#빠른-시작) · [구성도](#전체-구성도) · [폴더 구조](#폴더-구조) · [결과](#결과) · [출처](#참고-자료와-출처) · [프로젝트 문서](docs/README.md)

## 프로젝트 소개

공정 센서의 불량 위험 선별과 검사 결과 웨이퍼맵의 결함 패턴 진단을 함께 다룹니다. 전처리 에이전트가 데이터 준비 작업을 관리하고, 머신러닝과 딥러닝은 서로 다른 입력·정답·평가 기준으로 검증합니다.

| 영역 | 역할 | 담당 | 현재 상태 |
| --- | --- | --- | --- |
| 전처리 에이전트 | CSV·`.npz` 전처리의 진단·권장안·사용자 동의·격리 실행·결과 보고서 | 양현승 | CSV·`.npz` 통합 작업 구현. 검증 범위와 모델 한계는 [에이전트 안내](docs/agents/GUIDE.md#현재-구현-상태) 참조 |
| SECOM 머신러닝 | 공정 센서로 불량 위험 선별, 핵심 센서 20개 선택, 판정 문턱 비교·저장·추론 | ML: 양현승 / 데이터·EDA: 이종수 | V2 실험·저장·복원·기존 Test 비교 완료 |
| WM-811K 딥러닝 | 검사 결과 맵의 9종 패턴 분류, 3모델 비교와 클래스별 오류 분석 | 이종수 | 학습 39회, Validation 기반 후보 동결, 최종 Test 평가 완료 |

## 전체 구성도

세 영역은 로컬에서 각각 시작하는 **독립 실행 경로**이며, 영역 사이에 결과를 자동으로 전달하지 않습니다.

```mermaid
flowchart TB
    subgraph WM["WM-811K 딥러닝"]
        direction TB
        W1["웨이퍼 검사맵"] --> W2["격리 변환 · 검증 · EDA"]
        W2 --> W3["Lot 비중첩 분할<br/>캐시 · Dataset"]
        W3 --> W4["3모델 학습 · Validation 비교"]
        W4 --> W5["후보 동결 · 최종 Test 평가"]
    end
    subgraph SECOM["SECOM 머신러닝"]
        direction TB
        S1["센서 · 라벨"] --> S2["병합 · 점검 · 분할"]
        S2 --> S3["센서 선택 · 모델 비교<br/>학습 fold 안에서 fit"]
        S3 --> S4["XGBoost 학습"]
        S4 --> S5["평가 · 저장 · 추론"]
    end
    subgraph AGENT["전처리 에이전트"]
        direction TB
        A1["CSV · NPZ 입력"] --> A2["화면 · 진단 · 계획"]
        A2 -->|"사용자가 동의한 범위"| A3["격리 계산 · 결과 검증<br/>AppContainer + Job"]
        A3 --> A4["전처리 결과 · 보고서"]
        A2 -->|"제한된 요약"| L["로컬 LLM<br/>Ollama"]
        L -->|"검증할 권장안 · 질문"| A2
    end
```

- **LLM의 권한:** 실행안과 질문을 제안할 뿐, 직접 실행하거나 승인할 수 없습니다. 원본 행·이미지·배열·로컬 경로·승인 정보는 자동으로 첨부하지 않습니다.
- **에이전트와 실험의 관계:** SECOM·WM 실행은 에이전트 없이도 가능하며, 에이전트는 SECOM 모델이나 평가 결과를 사용하지 않습니다. 웨이퍼맵 전용 처리는 고급 도구에서 지원하고, 통합 작업에는 아직 연결하지 않았습니다.
- **두 데이터셋의 관계:** 같은 웨이퍼로 대응되지 않으므로 학습과 평가를 따로 수행합니다.

상세 구조는 [책임 구분](https://didgustmd23.github.io/waferguard/responsibilities.html) · [내부 구조](https://didgustmd23.github.io/waferguard/internal.html) · [격리 경계](https://didgustmd23.github.io/waferguard/isolation.html) 그림과 [에이전트 설계](docs/agents/DESIGN.md)에 있습니다. 세 그림은 커밋 `4fd209c` 시점의 구조 기록입니다.

## 실행 환경

| 항목 | 기준 |
| --- | --- |
| OS | Windows x64. 에이전트의 격리 실행은 Windows AppContainer·Job Object를 사용 |
| Python | 3.12 (Conda 환경 `wm-gpu312`) |
| GPU | WM-811K 학습: CUDA 13.0 빌드를 지원하는 NVIDIA GPU와 드라이버. SECOM과 에이전트의 전처리 계산은 CPU 사용 |
| 딥러닝 | PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130 |
| 로컬 LLM | [Ollama](https://ollama.com/download) + `qwen3.5:9b`. 연결에 실패하면 기본 계획으로 진행 |
| ROS | 사용하지 않음 |

전체 패키지와 버전 범위는 [requirements.txt](requirements.txt)에 있습니다. PyTorch는 Windows·Python 3.12용 설치 파일로 고정했으므로 다른 OS나 Python 버전에서는 이 파일로 설치할 수 없습니다.

## 빠른 시작

[Git](https://git-scm.com/downloads)과 [Miniconda](https://docs.conda.io/projects/miniconda/en/latest/)를 설치한 뒤 Anaconda PowerShell Prompt에서 실행합니다.

### 1. 설치

```powershell
git clone https://github.com/didgustmd23/waferguard.git
cd waferguard
conda create -y -n wm-gpu312 python=3.12
conda activate wm-gpu312
python -m pip install -r requirements.txt
python -m pip check
```

### 2. 전처리 에이전트 실행

LLM 권장안을 사용하려면 Ollama를 설치하고 실행한 상태에서 모델을 한 번 내려받습니다.

```powershell
ollama pull qwen3.5:9b
```

화면을 시작하고 브라우저에서 <http://127.0.0.1:8501>을 엽니다.

```powershell
python -m streamlit run src/ui/app.py --server.address 127.0.0.1
```

CSV 또는 `.npz` 파일과 목표를 입력하면 진단 → 권장안·질문 → 계획 확인 → 전처리 → 결과 보고서 순서로 진행합니다. 화면에서 관리자 권한이 필요하다고 안내하면 서버를 종료하고 관리자 권한 PowerShell에서 다시 시작하세요. 자세한 순서는 [통합 작업 안내](docs/agents/GUIDE.md#통합-작업)에 있습니다.

### 3. SECOM 데이터 준비와 모델 비교

새로 복제한 폴더를 기준으로 한 명령입니다. 데이터 준비 명령은 `data/processed/`, `data/splits/integrated/`, `reports/secom/figures/eda/step3/`에 결과를 쓰므로, 기존 결과를 보존하려면 먼저 [출력 경로](docs/secom/USAGE.md#데이터-분할--모델링의-선행-단계)를 바꾸세요.

```powershell
Invoke-WebRequest https://archive.ics.uci.edu/static/public/179/secom.zip -OutFile data/raw/secom.zip
Expand-Archive data/raw/secom.zip -DestinationPath data/raw
python -m src.sensor_ml.data_pipeline.step1_merge_data
python -m src.sensor_ml.data_pipeline.step2_data_check
python -m src.sensor_ml.data_pipeline.step3_split
```

전체 센서와 Top-20 XGBoost를 비교합니다.

```powershell
python -m src.sensor_ml.experiments.step6_feature_compare --train data/splits/integrated/time_train.csv --experiments xgboost_all xgboost_top_20 --output logs/xgboost_top20_run/feature_compare.csv --details-dir logs/xgboost_top20_run/details --n-jobs 2
```

이 명령은 실행 예시이며 아래 V2 결과를 그대로 재현하지는 않습니다. V2의 조건은 [실험 노트](docs/secom/EXPERIMENT_NOTES.md), 저장 모델의 추론은 [실행 안내](docs/secom/USAGE.md#v2-시나리오-저장복원)를 참고하세요.

### 4. WM-811K 학습 준비

먼저 PyTorch가 GPU를 인식하는지 확인합니다.

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

[Kaggle 배포본](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)의 `LSWMD.pkl`은 pickle 파일이라 바로 열지 않고 [격리 환경에서 검사·변환](docs/WM811K/SANDBOX_SETUP.md)합니다. 이후 분할·캐시·학습·평가 명령은 [WM-811K 실행 안내](docs/WM811K/CACHE_DATASET.md)에 순서대로 있습니다.

### 5. 자동 테스트

```powershell
python -m unittest discover -s tests -v
```

원본·가공 데이터, 모델 파일, 전체 실행 로그는 저장소에 포함하지 않습니다.

## 폴더 구조

```text
waferguard/
├─ configs/          데이터셋 Profile·에이전트·실험 설정
├─ src/
│  ├─ agents/        전처리 작업 조정·승인·격리·결과 검증
│  ├─ preprocessing/ 공통 전처리 계산(품질·EDA·분할·변환·배열)
│  ├─ sensor_ml/     센서 ML 데이터·실험·진단·평가·추론
│  ├─ wafer_dl/      웨이퍼맵 변환·캐시·Dataset·학습·평가
│  └─ ui/            Streamlit 화면
├─ scripts/          회귀 실행·RAG 점검·WM 원본 격리 변환
├─ tests/            자동 테스트
├─ docs/             에이전트·SECOM·WM-811K 문서와 구성도
├─ reports/          공개 결과 요약·그림·분석 노트북
├─ data/             로컬 원본·가공 데이터·분할 (내용은 Git 제외)
├─ logs/             로컬 실행 기록 (내용은 Git 제외)
├─ models/           로컬 모델 파일 (내용은 Git 제외)
├─ config.json       SECOM 공통 실험 조건
└─ requirements.txt  통합 의존성
```

소스별 역할은 [src/README.md](src/README.md)에 있습니다.

## 결과

### WM-811K 웨이퍼맵 패턴 분류

Lot이 겹치지 않게 나눈 Train 121,261건·Validation 25,827건으로 학습했습니다. Validation으로 고른 두 구성을 동결한 뒤 같은 Test 25,834건에서 평가했습니다. 값은 seed 3개의 평균 ± 표본표준편차입니다.

| Test 지표 (%) | ResNet18 — 종합후보 | SmallWaferCNN — 비교후보 |
| --- | ---: | ---: |
| Macro-F1 | **84.77 ± 0.57** | 82.71 ± 0.15 |
| Accuracy | **97.55 ± 0.20** | 97.13 ± 0.10 |
| Macro-Recall | **92.51 ± 0.16** | 87.66 ± 1.11 |
| Macro-Precision | **80.54 ± 1.62** | 79.39 ± 1.07 |
| Scratch Precision | 43.51 ± 11.63 | **61.19 ± 5.47** |

![WM-811K Test 클래스별 Precision·Recall·F1](reports/wm811k/figures/final_test_v1/test_class_metrics.png)

- ResNet18은 평균 성능이 높지만 Scratch 오탐이 많습니다. 모든 클래스에서 앞서는 모델은 없습니다.
- 두 모델은 학습률 스케줄이 달라 구조만의 비교가 아닙니다. 통계적 유의성은 검정하지 않았습니다.
- 과거 평가 분할과 현재 Test의 표본 겹침은 확인되지 않아, 완전히 미사용한 Test라고 보증하지 않습니다.

클래스별 수치와 학습 조건은 [WM-811K 보고서](reports/wm811k/report.md#22-최종-test-결과)에 있습니다.

### SECOM 불량 위험 선별

UCI SECOM의 1,567개 표본·590개 센서·불량 104건을 사용했습니다. 연구용 주후보 V2는 고정 센서 20개와 XGBoost를 사용합니다. 아래는 V1과 **같은 Test 236행·불량 9건**에서 재학습과 문턱 조절 없이 비교한 결과입니다.

| 후보 | Recall | 위험 대상 선별 비율 | TP / FP / FN / TN | AP | ROC-AUC |
| --- | ---: | ---: | --- | ---: | ---: |
| V1 | 11.11% | 13.14% | 1 / 30 / 8 / 197 | 0.0405 | 0.4880 |
| V2 — OOF Recall 목표 90% | 100.00% | 94.92% | 9 / 215 / 0 / 12 | 0.0751 | 0.6823 |
| V2 — OOF Recall 목표 80% | 66.67% | 46.19% | 6 / 103 / 3 / 124 | 0.0751 | 0.6823 |

- 목표 90% 설정은 불량을 모두 찾았지만 거의 전부를 위험 대상으로 선별합니다. 목표 80% 설정은 Test에서 목표 Recall에 미달했습니다.
- V1의 평가 결과를 참고해 개발했으므로 완전히 독립된 Test 결과가 아닙니다.
- 위험 대상 선별 비율은 `(TP + FP) / N`이며 실제 불량 비율이 아닙니다.

센서를 줄인 영향은 시간순 3구간 개발 비교에서 확인했습니다.

| 후보 | 평균 AP | 표준편차 | 평균 ROC-AUC |
| --- | ---: | ---: | ---: |
| 품질 필터 후 전체 센서 | 0.1749 | 0.1332 | 0.6010 |
| 구간별 재선택 Top-20 | 0.1714 | 0.0507 | 0.6204 |

AP의 상대 하락은 1.96%입니다. 두 후보는 모델 깊이도 달라 센서 수만 줄인 효과는 아닙니다. 개발 구간 평가와 전체 센서의 Test 비교 등 나머지 수치는 [공개 결과 요약](reports/README.md#secom-공개-결과-요약), 모델의 용도와 제한은 [Model Card](docs/secom/model_card_v2.md), 실험 과정은 [SECOM 보고서](docs/secom/report.md)에 있습니다.

### 한계

- SECOM은 불량 표본이 적습니다. 불량 9건에서 얻은 Recall 100%를 일반화 성능으로 해석할 수 없습니다.
- 익명 센서의 중요도는 인과관계를 뜻하지 않습니다.
- WM-811K는 광학 사진이 아닌 다이별 검사 결과 맵입니다. `None` 패턴은 최종 양품 판정이 아니며, 분류 성능은 현장 불량 검출률이 아닙니다.
- 에이전트의 형식 검사를 통과한 LLM 권장안도 내용이 틀릴 수 있어 사용자가 확인해야 합니다. 전처리 완료는 모델 성능 검증을 뜻하지 않습니다.

## 참고 자료와 출처

### 데이터와 논문

| 자료 | 사용한 곳 | 이용 조건 |
| --- | --- | --- |
| [UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom) | 센서 기반 불량 위험 선별 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), 출처 표기 |
| [WM-811K Wafer Map (Kaggle, QINGYI)](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) | 웨이퍼맵 패턴 분류 | 내려받을 때 배포 페이지에서 확인 |
| Wu·Jang·Chen, [Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets](https://doi.org/10.1109/TSM.2014.2364237) | WM-811K 원 연구 | — |

### 오픈소스와 모델

| 구분 | 프로젝트 |
| --- | --- |
| 머신러닝 | [scikit-learn](https://github.com/scikit-learn/scikit-learn), [XGBoost](https://github.com/dmlc/xgboost), [LightGBM](https://github.com/microsoft/LightGBM) |
| 딥러닝 | [PyTorch](https://github.com/pytorch/pytorch), [torchvision](https://github.com/pytorch/vision)의 [ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)·[MobileNetV3-Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) (2채널 입력으로 변경, 사전학습 가중치 미사용) |
| 에이전트·화면 | [LangGraph](https://github.com/langchain-ai/langgraph), [LangChain](https://github.com/langchain-ai/langchain), [Ollama](https://github.com/ollama/ollama), [Streamlit](https://github.com/streamlit/streamlit) |
| 언어·임베딩 모델 | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), [BGE-M3](https://huggingface.co/BAAI/bge-m3) (실험적 검색 근거 기능, 기본 꺼짐) |

### 튜토리얼과 공식 문서

- [AWS WM-811K 예제](https://github.com/aws-samples/amazon-ec2-nice-dcv-semiconductor-wafer-data): 웨이퍼맵 원본 필드의 의미와 활용
- [scikit-learn — Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html): 데이터 누수 방지
- [Microsoft — AppContainer](https://learn.microsoft.com/en-us/windows/win32/secauthz/implementing-an-appcontainer), [Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects): 에이전트의 격리 실행과 자원 제한
