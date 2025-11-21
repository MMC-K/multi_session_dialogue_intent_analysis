# 비디오/오디오 maxlen 확인 및 shape 확인
import os, pickle, numpy as np, sys

DATA_PATH = "/home/ujeong/KETI/MIntRec/dataset/MIntRec"
VIDEO_FEATS_PATH = os.path.join(DATA_PATH, ".", "video_feats.pkl")  
AUDIO_FEATS_PATH = os.path.join(DATA_PATH, ".", "audio_feats.pkl")   

def scan_pkl_lengths(pkl_path, key_name="video"):
    with open(pkl_path, "rb") as f:
        feats = pickle.load(f)
    lengths = []
    dims = []
    # feats: {id -> array/list}, array shape 예상: (T, D) 혹은 (T,1,D)
    for k, v in feats.items():
        arr = np.asarray(v)
        if arr.ndim == 3 and arr.shape[1] == 1:  
            arr = arr.squeeze(1)
        elif arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim > 2:
            arr = arr.squeeze()
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
        T, D = arr.shape
        lengths.append(T)
        dims.append(D)
    lengths = np.array(lengths)
    dims = np.array(dims)

    def fmt(p):
        return int(np.percentile(lengths, p))

    print(f"\n=== {key_name.upper()} FEATS: {os.path.basename(pkl_path)} ===")
    print(f"num_items = {len(lengths)}")
    print(f"T(min/50%/95%/99%/max) = {lengths.min()} / {fmt(50)} / {fmt(95)} / {fmt(99)} / {lengths.max()}")
    print(f"D(unique) = {sorted(set(dims.tolist()))[:5]}{' ...' if len(set(dims.tolist()))>5 else ''}")

    rec_95 = fmt(95)
    rec_99 = fmt(99)
    print(f"→ 추천 max_len(보수적): {rec_99}   /   실용적: {rec_95}")
    return rec_95, rec_99

if __name__ == "__main__":
    if os.path.exists(VIDEO_FEATS_PATH):
        scan_pkl_lengths(VIDEO_FEATS_PATH, "video")
    else:
        print("VIDEO FEATS not found:", VIDEO_FEATS_PATH)

    if os.path.exists(AUDIO_FEATS_PATH):
        scan_pkl_lengths(AUDIO_FEATS_PATH, "audio")
    else:
        print("AUDIO FEATS not found (skip):", AUDIO_FEATS_PATH)
