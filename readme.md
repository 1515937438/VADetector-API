# VADetector-API

**VADetector-API** is a multi-modal deep learning video anomaly detection and visualization platform. It provides a streamlined interface where users can upload videos, and the backend automatically extracts I3D features, runs an anomaly detection model, and returns a result video annotated with anomaly scores along with detailed processing time metrics.

---

## ✨ Features

- **Video Upload**: Upload your video for anomaly detection via a simple interface or API request.  
- **Automatic Feature Extraction**: Pre-trained I3D model extracts RGB features from the video (one snippet per 16 frames).  
- **Anomaly Detection Inference**: Deep learning model trained on the ShanghaiTech dataset computes anomaly scores for each snippet.  
- **Detailed Metrics**: Returns time spent on feature extraction, model inference, and video rendering, as well as all snippet-level anomaly scores.  
- **Result Video Visualization**: Generates a video with frame-level anomaly score labels.

---

## 🚀 Quick Start

### Environment Requirements

- Python 3.10
- CUDA-enabled GPU recommended for inference and training

### Installation

1. **Clone the Repository**

```
git clone https://github.com/1515937438/VADetector-API.git
cd VADetector-API
```

2. **Create and Activate a Virtual Environment**

```
conda create -n VADetector python=3.10 -y
conda activate VADetector
pip install -r requirements.txt
```

3. **Prepare Dataset**
| Dataset     | Origin Video   | I3D Features  |
| -------- | -------- | -------- |
| ShanghaiTech | &nbsp;&nbsp;[homepage](https://svip-lab.github.io/dataset/campus_dataset.html) | [download link](https://drive.google.com/file/d/1kIv502RxQnMer-8HB7zrU_GU7CNPNNDv/view?usp=drive_link) |

4. **Usage**
    ## Batch Training / Inference
    ```
    cd /VADetector-API
    CUDA_VISIBLE_DEVICES=0 python model_main.py --dataset 'sh' --mode 'train' /infer
    ```

    ## Real-time Video Detection via API
    ```
    uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
    ```
    ## Then use the CLI tool to upload videos and get anomaly scores:
    ```
    python ./local_gui.py
    ```

5. **Results**
Below are the results with score smoothing in the testing phase. Note that our experiments are conducted on a single Tesla A40 GPU, and different torch or cuda versions can lead to slightly different results.
| Dataset     | AUC (%)   | AP (%)  | FAR (%)  |
| --------     | -------- | -------- | -------- |
| ShanghaiTech |   &nbsp;&nbsp;**98.25**  |  &nbsp;72.77   |  &nbsp;&nbsp;&nbsp;0.00    |
