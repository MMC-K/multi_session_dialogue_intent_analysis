set -euo pipefail

# 실메모리 한도 (RSS 기준)
MEM_LIMIT_G=23

for dataset in 'MIntRec'; do
    for seed in 0; do
        echo "실메모리 ${MEM_LIMIT_G}GB 초과 시 즉시 종료합니다."

        systemd-run --scope -p "MemoryMax=${MEM_LIMIT_G}G" bash -lc "
        python run.py \
            --dataset ${dataset} \
            --logger_name mult \
            --method mult \
            --data_mode multi-class \
            --seed ${seed} \
            --text_backbone bert-base-multilingual-cased \
            --config_file_name mult_bert \
            --results_file_name mult_bert.csv \
            --num_workers 1 \
            --gpu_id 0 \
            --data_path //MIntRec/dataset \
            --video_data_path . \
            --audio_data_path . \
            --video_feats_path video_feats.pkl \
            --audio_feats_path audio_feats.pkl \
            --train \
            --save_model \
            --save_results \
            --log_path //MIntRec/logs \
            --cache_path //MIntRec/cache \
            --results_path //MIntRec/results \
            --output_path //MIntRec/outputs \
            --model_path //MIntRec/models
        "
    done
done
