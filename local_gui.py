# # local_gui.py
# import tkinter as tk
# from tkinter import filedialog
# import requests

# API_URL = "http://127.0.0.1:8000/api/detect"

# def upload_video():
#     file_path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4")])
#     if not file_path:
#         return

#     with open(file_path, "rb") as f:
#         r = requests.post(API_URL, files={"file": f})

#     result = r.json()
#     print("推理结果：", result)

# root = tk.Tk()
# root.title("视频异常检测 Demo")

# btn = tk.Button(root, text="选择视频并检测", command=upload_video)
# btn.pack(padx=50, pady=50)

# root.mainloop()



import requests
import os

API_URL = "http://127.0.0.1:8000/api/detect"

def detect_video(video_path):
    if not os.path.exists(video_path):
        print(f"文件不存在: {video_path}")
        return

    print(f"上传视频到 API: {video_path}")
    with open(video_path, "rb") as f:
        r = requests.post(API_URL, files={"file": f})

    if r.status_code != 200:
        print(f"请求失败: {r.status_code}, {r.text}")
        return

    result = r.json()
    print("\n=== 推理结果 ===")
    print(f"视频ID: {result['video_id']}")
    print(f"段数: {result['num_segments']}")
    print(f"异常分数: {result['scores']}")
    print(f"最大分数: {result['max_score']:.3f}")
    print(f"平均分数: {result['mean_score']:.3f}")
    print(f"是否异常: {result['is_abnormal']}")
    print(f"耗时 (s): {result['time_cost']}")
    print(f"结果视频路径: {result['result_video']}")

if __name__ == "__main__":
    video_path = "/home/VAD/01_0014.mp4"
    detect_video(video_path)