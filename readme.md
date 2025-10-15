# Informative Drawings

딥러닝을 사용하여 이미지를 정보가 담긴 드로잉으로 변환하는 PyTorch 프로젝트입니다.

## 개요

이 프로젝트는 ResNet 기반의 Generator 네트워크를 사용하여 입력 이미지를 정보가 담긴 드로잉으로 변환합니다. CycleGAN 스타일의 아키텍처를 기반으로 하며, 선택적으로 깊이 정보 예측 기능을 제공합니다.

## 주요 기능

- Generator 네트워크를 사용한 이미지-드로잉 변환
- InceptionV3를 활용한 깊이 예측 (선택 사항)
- 재구성 및 기하학 정보 생성
- 배치 처리 지원

## 설치

```bash
# 저장소 클론
git clone https://github.com/yourusername/informative-drawings.git
cd informative-drawings

# 의존성 패키지 설치
pip install torch==2.1.2 torchvision==0.16.2
pip install numpy Pillow opencv-python
```

## 사용 방법

### 기본 실행

1. `examples/` 폴더에 변환하고 싶은 이미지를 넣습니다
2. 다음 명령어를 실행합니다:

```bash
python3 test.py
```

3. 결과는 `results/model/` 폴더에 저장됩니다

### 출력 파일

- `{filename}_out.png` - 생성된 드로잉
- `{filename}_geom.png` - 기하학/깊이 예측 결과 (활성화 시)
- `{filename}_rec.png` - 재구성 이미지 (활성화 시)

### 주요 설정 옵션

`test.py` 파일의 `argparse.Namespace`에서 설정을 변경할 수 있습니다:

```python
size = 1024              # 입력 이미지 크기
batchSize = 1            # 배치 크기
n_blocks = 3             # Residual 블록 수
predict_depth = 0        # 깊이 예측 (0: 비활성화, 1: 활성화)
reconstruct = 0          # 재구성 (0: 비활성화, 1: 활성화)
how_many = 100           # 처리할 최대 이미지 수
```

## 프로젝트 구조

```
.
├── test.py                 # 메인 추론 스크립트
├── model.py               # 네트워크 구조 (Generator, InceptionV3)
├── dataset.py             # 데이터셋 클래스
├── base_dataset.py        # 기본 데이터셋 클래스
├── utils.py               # 유틸리티 함수들
├── ko_to_en.py            # 한영 번역 API
├── checkpoints/
│   └── model/
│       └── netG_A_latest.pth  # 학습된 모델 가중치
├── examples/              # 입력 이미지 폴더
└── results/
    └── model/             # 출력 결과 폴더
```

## 모델 구조

### Generator
- Encoder-Decoder 구조의 생성 네트워크
- 2개의 다운샘플링 레이어
- 3-9개의 Residual 블록 (설정 가능)
- 2개의 업샘플링 레이어
- Instance Normalization 사용

### InceptionV3 (선택 사항)
- 깊이 예측을 위한 특징 추출
- ImageNet 사전 학습 모델
- 768차원 특징 벡터 출력

## Google Colab 사용

`Running.ipynb` 노트북을 사용하여 Colab에서 실행할 수 있습니다:

```python
# Google Drive 마운트
from google.colab import drive
drive.mount('/content/drive')

# 프로젝트 폴더로 이동
import os
os.chdir('/content/drive/MyDrive/your-project-path')

# 실행
!python3 test.py
```