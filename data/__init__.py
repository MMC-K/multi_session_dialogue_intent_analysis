benchmarks = {
    'MIntRec':{
        'intent_labels': [
                    'CHAT', 'REFINED REQUEST', 'EVALUATION', 'KNOWLEDGE', 'REQUEST', 'DETAIL'
        ],
        'binary_maps': {
                    'CHAT': 'Emotion', 'REFINED REQUEST': 'Goal', 'EVALUATION': 'Goal', 'KNOWLEDGE': 'Goal', 'REQUEST': 'Goal', 'DETAILZ': 'Goal'
        },
        'binary_intent_labels': ['Emotion', 'Goal'],
        'max_seq_lengths':{
            'text': 30, # truth: 99% 범위 4개 기준 85 / 2개 기준 46 / 1개 기준 30이면 충분 
            'video': 3, #230, # truth: 225
            'audio': 1, #480, # truth: 477
        },
        'feat_dims':{
            'text': 768,
            'video': 256,
            'audio': 768
        }
    }
}
