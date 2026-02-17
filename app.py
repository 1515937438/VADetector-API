from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, FileResponse
import shutil
import os
import uuid
import time
from utils.infer import infer_video

from visual_detector import (
    visualize_detection,
    load_model,
    extract_features,
    create_i3d_extractor
)

app = FastAPI()

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

i3d_extractor = create_i3d_extractor()
print("I3D模型已提前加载到GPU。")
with timer("异常检测模型加载"):
    model, cfg = load_model(dataset='sh', ckpt_path='/home/VAD/ckpt/SH__98.pkl')
print("异常检测模型已提前加载到GPU。")

@app.post("/api/detect")
async def detect_api(file: UploadFile = File(...), save_video: bool = True):
    file_id = str(uuid.uuid4())
    input_path = os.path.join(UPLOAD_DIR, f"{file_id}_{file.filename}")
    output_path = os.path.join(OUTPUT_DIR, f"{file_id}_result.mp4")

    with open(input_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    t0 = time.time()

    #I3D 特征提取
    t1 = time.time()
    features = extract_features(input_path, "/home/VAD",i3d_extractor)
    t2 = time.time()

    #异常检测推理
    scores = infer_video(model, features, cfg)
    t3 = time.time()

    # 可视化视频
    if save_video:
        visualize_detection(
            video_path=input_path,
            model=model,
            cfg=cfg,
            i3d_extractor=i3d_extractor,
            output_video_path=output_path,
            threshold=0.5,
            segment_frames=16
        )

    return JSONResponse({
        "video_id": file_id,
        "num_segments": int(len(scores)),
        "scores": scores.tolist(),
        "max_score": float(scores.max()),
        "mean_score": float(scores.mean()),
        "is_abnormal": bool(scores.max() > 0.5),
        "time_cost": {
            "feature_extract_s": round(t2 - t1, 3),
            "infer_s": round(t3 - t2, 3),
        },
        "result_video": output_path if save_video else None
    })


@app.get("/api/video/{video_id}")
def get_result(video_id: str):
    path = os.path.join(OUTPUT_DIR, f"{video_id}_result.mp4")
    if not os.path.exists(path):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path, media_type="video/mp4")


