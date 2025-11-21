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


### 전처리 가이드 (TSV, PKL 생성)
아래는 원천 JSON → TSV 생성, TSV → 오디오/비디오 PKL 생성까지의 전처리 예시입니다.

1) 텍스트 TSV 생성 (`tools/text_preprocess.py`)

```bash
python tools/text_preprocess.py \
  --input_json /path/to/dialogs.json \
  --out_dir /path/to/tsv_out
```

- 생성되는 TSV의 최소 사용 컬럼은 `season, episode, clip, text, label, image_id` 입니다.  
- `text_b` 컬럼은 2-발화 윈도우 구성 시 함께 생성될 수 있으며, 모델 학습 시 텍스트 인풋으로 `text` 컬럼을 기본 사용합니다.

2) 이미지가 없는 샘플용 더미 이미지 생성 (`tools/filtering.py`)

```bash
python tools/filtering.py \
  --tsv /path/to/MIA-datasets/MIntRec/train.tsv \
  --out_dir /path/to/MIA-datasets/MIntRec/video_data
```

- `image_id == 0` 인 에피소드별로 흰색 더미 이미지(JPEG)를 한 장씩 생성합니다.  
- 이후 비디오 피처화를 할 때 이미지가 필요하다면 활용할 수 있습니다.

3) 학습/검증/테스트 분할 (`tools/split.py`)

```bash
python tools/split.py \
  --tsv /path/to/tsv_out/train_f.tsv \
  --out_dir /path/to/MIA-datasets/MIntRec \
  --train_ratio 0.8 --dev_ratio 0.1 --test_ratio 0.1 --seed 42
```

- 출력: `train.tsv`, `dev.tsv`, `test.tsv` (기본 헤더 유지: season, episode, clip, text, label, image_id[, text_b])

4) 오디오 피처 PKL 생성 (`tools/audio_preprocess_m.py`)

```bash
python tools/audio_preprocess_m.py \
  --tsv /path/to/MIA-datasets/MIntRec/train.tsv \
  --out_pkl /path/to/MIA-datasets/MIntRec/audio_data/audio_feats.pkl \
  --frames 1 \
  --dim 768
```

- 출력 `audio_feats.pkl` 형식: `{ "<season>_<episode>_<clip>": [np.ndarray(1, dim)] * frames, ... }`  
- 실제 오디오 임베딩이 없는 경우에도 학습 파이프라인 테스트를 위해 zero-벡터로 된 시퀀스를 생성합니다.  
- 필요시 `--frames`(최대 180), `--dim` 을 데이터에 맞게 조절하세요. `--no_share` 지정 시 프레임별 다른 zero-프레임을 생성합니다.

5) 비디오 피처 PKL 생성 (`tools/video_preprocess_m.py`)

```bash
python tools/video_preprocess_m.py \
  --tsv /path/to/MIA-datasets/MIntRec/train.tsv \
  --speaker_json /path/to/speaker_annotation.json \
  --img_root /path/to/MIA-datasets/MIntRec/video_data \
  --out_pkl /path/to/MIA-datasets/MIntRec/video_data/video_feats.pkl \
  --frames 3 \
  --clip_model ViT-B-32 \
  --clip_pretrained openai \
  --device cuda
```

- 내부적으로 CLIP 이미징 인코더를 사용하여 1x256 임베딩을 산출하고, `--frames` 길이만큼 반복하여 시퀀스로 만듭니다(최대 180).  
- bbox가 없거나 이미지가 없으면 해당 샘플은 건너뜁니다.  
- 출력 `video_feats.pkl` 형식: `{ "<season>_<episode>_<clip>": [np.ndarray(1, 256)] * frames, ... }`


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