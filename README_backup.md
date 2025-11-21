## MIntRec Modified - 실행 가이드

멀티모달 의도 인식(Multimodal Intent Analysis)을 위한 코드입니다. `run.py`를 통해 텍스트/멀티모달 방법들을 학습/평가할 수 있으며, 예제 스크립트는 `examples/`에 포함되어 있습니다.

### 요구 사항
- Python 3.8+
- PyTorch 1.9+ (CUDA 버전에 맞춰 설치)
  - CUDA 사용 시: PyTorch 공식 설치 가이드에 따라 설치
  - CPU만: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu`
- 필수 패키지

```bash
pip install -r requirements.txt
```

참고: 전처리(옵션)에서 `mmcv`, `mmdet`, `librosa` 등을 사용할 수 있습니다. 학습/평가만 한다면 대부분의 경우 `torch` + `transformers` 중심으로 동작합니다.

### 데이터 준비
기본 데이터 루트는 `--data_path`이며, 데이터셋 이름(`--dataset`)을 하위 폴더로 사용합니다. 기본값은:
- `--data_path`: `MIA-datasets`
- `--dataset`: `MIntRec`
- `--video_data_path`: `video_data`
- `--audio_data_path`: `audio_data`
- `--video_feats_path`: `video_feats.pkl`
- `--audio_feats_path`: `audio_feats.pkl`

즉, 기본 폴더 구조 예시는 다음과 같습니다.

```text
MIA-datasets/
  MIntRec/
    train.tsv
    dev.tsv
    test.tsv
    video_data/
      video_feats.pkl
    audio_data/
      audio_feats.pkl
```

- `train.tsv / dev.tsv / test.tsv`는 탭 구분 형식이며, 코드에서 텍스트/레이블 컬럼을 사용합니다.
- `video_feats.pkl / audio_feats.pkl`은 각 샘플 ID를 키로, 시계열 특징 배열을 값으로 가지는 피클입니다.

전처리가 필요하다면 `tools/` 내 스크립트를 참고하세요(예: 텍스트 TSV 생성 `tools/text_preprocess.py`, 비디오 특징 생성 보조 스크립트 등). 활성 화자 검출(옵션)은 `TalkNet_ASD/` 참고.

### 빠른 시작
아래 예시는 GPU 0번 사용, 한국어/다국어를 고려해 `bert-base-multilingual-cased`를 기본으로 둡니다.


1) 멀티모달 트랜스포머(MULT) 기반 학습 + 평가
```bash
python run.py \
    --dataset MIntRec \
    --logger_name mult \
    --method mult \
    --data_mode multi-class \
    --seed 0 \
    --text_backbone bert-base-multilingual-cased \
    --config_file_name mult_bert \
    --results_file_name mult_bert.csv \
    --num_workers 1 \
    --gpu_id 0 \
    --data_path /MIntRec/dataset \
    --video_data_path . \
    --audio_data_path . \
    --video_feats_path video_feats.pkl \
    --audio_feats_path audio_feats.pkl \
    --train \
    --save_model \
    --save_results \
    --log_path /MIntRec/logs \
    --cache_path /MIntRec/cache \
    --results_path /MIntRec/results \
    --output_path /MIntRec/outputs \
    --model_path /MIntRec/models
```

3) 평가만 수행(사전학습 가중치 사용)
```bash
python run.py \
    --dataset MIntRec \
    --logger_name mult \
    --method mult \
    --data_mode multi-class \
    --seed 0 \
    --text_backbone bert-base-multilingual-cased \
    --config_file_name mult_bert \
    --results_file_name mult_bert.csv \
    --num_workers 1 \
    --gpu_id 0 \
    --data_path /MIntRec/dataset \
    --video_data_path . \
    --audio_data_path . \
    --video_feats_path video_feats.pkl \
    --audio_feats_path audio_feats.pkl \
    --save_results \
    --log_path /MIntRec/logs \
    --cache_path /MIntRec/cache \
    --results_path /MIntRec/results \
    --output_path /MIntRec/outputs \
    --model_path /MIntRec/models \
    --load_model_from models/pytorch_model.bin
```

### 예제 스크립트
반복 실험 및 옵션 세트가 준비된 쉘 스크립트가 `examples/`에 있습니다.
- `examples/run_mult_bert.sh` (멀티모달 트랜스포머)
- `examples/run_mult_bert_test.sh` (멀티모달 트랜스포머 테스트만)

실행 전 경로(`--data_path`, 결과/로그 경로 등)를 환경에 맞게 수정하세요.

### 주요 인자 요약
- **--dataset**: 데이터셋 이름 (기본 `MIntRec`)
- **--method**: 사용 방법 (`mult`)
- **--data_mode**: `multi-class`
- **--text_backbone**: 허깅페이스 백본 (`bert-base-multilingual-cased`)
- **--gpu_id**: 사용 GPU 인덱스 (`0`, `1`, …)
- **--data_path**: 데이터 루트 폴더 (기본 `MIA-datasets`)
- **--video_data_path / --audio_data_path**: 특징 파일이 위치한 하위 폴더
- **--video_feats_path / --audio_feats_path**: 특징 파일명 (피클)
- **--train**: 지정 시 학습 수행(미지정 시 바로 테스트 단계)
- **--save_model / --save_results**: 모델과 결과 저장 여부
- **--config_file_name**: 설정 프리셋 이름(예: `mult_bert`)

추가로 `configs/mult_bert.py`에 배치사이즈, 러닝레이트, 에폭 등 공통/하이퍼 파라미터가 정의되어 있습니다.

### 출력/결과
- `--output_path`(기본 `outputs/`): 예측 및 체크포인트 디렉토리 루트
  - `outputs/{logger_name}/models/`에 `pytorch_model.bin`, `config.json` 저장
  - `outputs/{logger_name}/y_pred.npy`, `y_true.npy` 등 저장
- `--results_path`(기본 `results/`): 누적 결과 CSV (`--results_file_name`) 저장
- 로깅: `--log_path`(기본 `logs/`)

### 재현성과 하드웨어
- **시드**: `--seed`로 고정 가능
- **워커 수**: `--num_workers`로 데이터로더 병렬도 조절
- 메모리 제약이 있는 환경에서는 `examples/`의 `systemd-run` 메모리 한도 예시를 참고하세요.
