import subprocess
import os
import torch
from model.model import XModel
from utils.configs import build_config
import cv2
import numpy as np
from utils.infer import infer_video
from video_features.models.i3d.extract_i3d import ExtractI3D
from PIL import Image, ImageDraw, ImageFont
import argparse

import time
from contextlib import contextmanager

@contextmanager
def timer(name: str):
    start = time.time()
    yield
    end = time.time()
    print(f"[TIME] {name}: {(end - start):.3f} s")


def create_i3d_extractor():
    with timer("I3D模型加载到GPU"):
        class Args:
            def __init__(self):
                self.feature_type = 'i3d'
                self.streams = 'rgb'
                self.flow_type = None
                self.device = 'cuda:0'
                self.on_extraction = 'save_numpy'
                self.output_path = '/home/VAD'
                self.tmp_path = '/home/VAD/tmp'
                self.keep_tmp_files = False
                self.extraction_fps = None
                self.stack_size = 16
                self.step_size = 16
                self.show_pred = False

        args = Args()
        extractor = ExtractI3D(args)

    return extractor



def put_chinese_text(frame, text, position=(50, 50), font_size=32, color=(0, 0, 255)):
    """
    在帧上绘制中文文字
    """
    cv2_im_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_im = Image.fromarray(cv2_im_rgb)

    draw = ImageDraw.Draw(pil_im)
    font_path = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
    font = ImageFont.truetype(font_path, font_size)

    draw.text(position, text, font=font, fill=color[::-1])
    cv2_im_processed = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
    return cv2_im_processed


def load_model(dataset='ucf-crime', ckpt_path='./ckpt/ucf__8636.pkl'):
    """
    加载预训练模型。
    """
    cfg = build_config(dataset)
    model = XModel(cfg).cuda()
    model.load_state_dict(torch.load(ckpt_path))
    print("模型加载成功：", ckpt_path)
    return model, cfg


def extract_features(video_path, output_dir,i3d_extractor, feature_type='i3d', streams='rgb', device='cuda:0'):
    os.makedirs(output_dir, exist_ok=True)

    with timer("I3D特征提取"):
        feats_dict = i3d_extractor.extract(video_path)

    features = feats_dict[streams]

    video_name = os.path.basename(video_path).split('.')[0]
    feature_path = os.path.join(output_dir, 'i3d', video_name + f'_{streams}.npy')
    os.makedirs(os.path.dirname(feature_path), exist_ok=True)
    np.save(feature_path, features)

    print(f"特征提取完成，形状: {features.shape}")
    return features


def visualize_detection(video_path, model, cfg,i3d_extractor, output_video_path=None, threshold=0.5, segment_frames=16):
    """
    视频异常检测可视化
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("无法打开视频：" + video_path)
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    i3d_extractor
    features = extract_features(video_path, "/home/VAD",i3d_extractor)
    with timer("异常模型推理 infer_video"):
        anomaly_scores = infer_video(model, features, cfg)
    print("全视频异常分数：", anomaly_scores, "形状", anomaly_scores.shape)
    
    writer = None
    if output_video_path:
        writer = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    frame_count = 0
    segment_idx = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        segment_idx = frame_count // segment_frames
        if segment_idx >= len(anomaly_scores):
            segment_idx = len(anomaly_scores) - 1
        anomaly_score = anomaly_scores[segment_idx]
        
        color = (0, 0, 255) if anomaly_score > threshold else (0, 255, 0)
        text = f"异常分数: {anomaly_score:.2f} - {'异常' if anomaly_score > threshold else '正常'}"
        frame = put_chinese_text(frame, text, position=(0, 0), font_size=32, color=color)
        
        if writer:
            writer.write(frame)
        
        frame_count += 1
    
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    video_path = "/home/VAD/01_0014.mp4"
    output_video = "/home/VAD/results/detected_video.mp4"
    i3d_extractor = create_i3d_extractor()
    print("I3D模型已提前加载到GPU。")

    with timer("异常检测模型加载"):
        model, cfg = load_model(dataset='sh', ckpt_path='/home/VAD/ckpt/SH__98.pkl')
    visualize_detection(video_path ,model, cfg,i3d_extractor,output_video_path=output_video)
