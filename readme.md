<div align="center">

# VADetector-API

基于多模态深度学习的视频异常检测与可视化平台

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API%20Service-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-GPU%20Recommended-76B900?style=for-the-badge&logo=nvidia&logoColor=white)

</div>

---

## 项目简介

`VADetector-API` 是一个面向视频异常检测任务的端到端平台。用户可以上传视频，系统会自动完成 I3D 特征提取、异常检测模型推理，并生成带有异常分数标注的结果视频，同时返回特征提取、模型推理、视频渲染等阶段的耗时信息。

项目适用于视频异常检测实验、模型推理演示、API 服务部署以及本地可视化测试。

---

## 核心功能

<table>
  <thead>
    <tr>
      <th align="center">模块</th>
      <th align="center">功能说明</th>
      <th align="center">输出结果</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>视频上传</b></td>
      <td>通过本地界面或 API 请求上传待检测视频</td>
      <td>待处理视频文件</td>
    </tr>
    <tr>
      <td align="center"><b>特征提取</b></td>
      <td>使用预训练 I3D 模型提取 RGB 视频特征，每 16 帧生成一个片段特征</td>
      <td>I3D 片段级特征</td>
    </tr>
    <tr>
      <td align="center"><b>异常检测</b></td>
      <td>使用在 ShanghaiTech 数据集上训练的深度学习模型计算异常分数</td>
      <td>片段级异常分数</td>
    </tr>
    <tr>
      <td align="center"><b>耗时统计</b></td>
      <td>统计特征提取、模型推理、视频渲染等阶段耗时</td>
      <td>详细处理时间指标</td>
    </tr>
    <tr>
      <td align="center"><b>结果可视化</b></td>
      <td>生成带有逐帧异常分数标注的结果视频</td>
      <td>可视化检测视频</td>
    </tr>
  </tbody>
</table>

---

## 工作流程

```mermaid
flowchart LR
    A[输入视频] --> B[视频预处理]
    B --> C[I3D 特征提取]
    C --> D[异常检测模型推理]
    D --> E[异常分数平滑]
    E --> F[结果视频渲染]
    F --> G[输出检测视频与指标]

    style A fill:#E8F3FF,stroke:#1677FF,stroke-width:1px,color:#111
    style B fill:#F6FFED,stroke:#52C41A,stroke-width:1px,color:#111
    style C fill:#FFF7E6,stroke:#FA8C16,stroke-width:1px,color:#111
    style D fill:#FFF1F0,stroke:#F5222D,stroke-width:1px,color:#111
    style E fill:#F9F0FF,stroke:#722ED1,stroke-width:1px,color:#111
    style F fill:#E6FFFB,stroke:#13C2C2,stroke-width:1px,color:#111
    style G fill:#F0F5FF,stroke:#2F54EB,stroke-width:1px,color:#111
```

---

## 环境要求

<table>
  <thead>
    <tr>
      <th align="center">环境</th>
      <th align="center">推荐配置</th>
      <th align="center">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">Python</td>
      <td align="center"><code>3.10</code></td>
      <td>建议使用 Conda 创建独立环境</td>
    </tr>
    <tr>
      <td align="center">GPU</td>
      <td align="center">支持 CUDA 的 NVIDIA GPU</td>
      <td>推荐用于模型训练和加速推理</td>
    </tr>
    <tr>
      <td align="center">依赖</td>
      <td align="center"><code>requirements.txt</code></td>
      <td>项目所需 Python 依赖</td>
    </tr>
  </tbody>
</table>

---

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/1515937438/VADetector-API.git
cd VADetector-API
```

### 2. 创建并激活环境

```bash
conda create -n VADetector python=3.10 -y
conda activate VADetector
pip install -r requirements.txt
```

### 3. 准备数据集

<table>
  <thead>
    <tr>
      <th align="center">数据集</th>
      <th align="center">原始视频</th>
      <th align="center">I3D 特征</th>
      <th align="center">用途</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>ShanghaiTech</b></td>
      <td align="center"><a href="https://svip-lab.github.io/dataset/campus_dataset.html">数据集主页</a></td>
      <td align="center"><a href="https://drive.google.com/">下载链接</a></td>
      <td align="center">训练 / 测试 / 推理评估</td>
    </tr>
  </tbody>
</table>

> 请根据项目中的路径配置，将数据集、特征文件和模型权重放置到对应目录。

---

## 使用方法

### 批量训练或推理

```bash
cd /VADetector-API

# 训练
CUDA_VISIBLE_DEVICES=0 python model_main.py --dataset sh --mode train

# 推理
CUDA_VISIBLE_DEVICES=0 python model_main.py --dataset sh --mode infer
```

### 启动 API 服务

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
```

### 使用本地界面上传视频

```bash
python ./local_gui.py
```

---

## 结果展示

以下结果为测试阶段进行分数平滑后的实验结果。实验使用单张 Tesla A40 GPU 完成，不同的 PyTorch、CUDA 或硬件环境可能导致结果存在轻微差异。

<div align="center">

| 数据集 | AUC (%) | AP (%) | FAR (%) |
| :---: | ---: | ---: | ---: |
| ShanghaiTech | **98.25** | **72.77** | **0.00** |

</div>

```mermaid
xychart-beta
    title "ShanghaiTech 测试结果"
    x-axis ["AUC", "AP", "FAR"]
    y-axis "百分比 (%)" 0 --> 100
    bar [98.25, 72.77, 0.00]
```

---

## 项目结构

```text
VADetector-API/
├── app.py                 # API 服务入口
├── local_gui.py           # 本地视频上传与检测界面
├── model_main.py          # 模型训练与推理入口
├── visual_detector.py     # 视频异常检测与可视化逻辑
├── requirements.txt       # Python 依赖
├── ckpt/                  # 模型权重目录
├── list/                  # 数据列表与配置文件
├── model/                 # 模型结构
├── prompt_extract/        # 提示词或特征相关模块
├── utils/                 # 工具函数
└── video_features/        # 视频特征文件
```

---

## 输出内容

检测完成后，系统通常会返回以下信息：

<table>
  <thead>
    <tr>
      <th align="center">输出项</th>
      <th align="center">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">异常分数</td>
      <td>每个视频片段对应的异常概率或异常程度评分</td>
    </tr>
    <tr>
      <td align="center">处理耗时</td>
      <td>包括特征提取、模型推理、结果渲染等阶段的时间统计</td>
    </tr>
    <tr>
      <td align="center">结果视频</td>
      <td>带有异常分数标注的可视化视频文件</td>
    </tr>
  </tbody>
</table>

---

## 注意事项

- 建议使用支持 CUDA 的 GPU 运行训练和推理任务。
- 如果只进行轻量级测试，可以先使用较短的视频验证流程是否正常。
- 数据集路径、模型权重路径和输出路径请以项目中的实际配置为准。
- 不同版本的 PyTorch、CUDA 和显卡驱动可能会造成推理速度或指标结果差异。

---

## 许可证

如需开源发布或二次分发，请根据项目实际情况补充许可证信息。

