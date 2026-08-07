<div align="center">
  <img src="docs/assets/readme-hero.svg" alt="VADetector Platform" width="100%" />
  <br /><br />
  <a href="https://github.com/1515937438/VADetector-API/actions"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/1515937438/VADetector-API/ci.yml?style=flat-square&label=ci&color=8ddd56" /></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-async_API-009688?style=flat-square&logo=fastapi&logoColor=white" />
  <img alt="CUDA" src="https://img.shields.io/badge/CUDA-optional-76B900?style=flat-square&logo=nvidia&logoColor=white" />
  <p><b>从视频像素到可解释的时序风险曲线。</b></p>
</div>

VADetector Platform 是一个面向视频异常检测实验与演示的完整工具链：上传视频后，系统会完成
I3D 特征提取、双路径时序上下文建模、异常分数平滑、结果统计和视频 HUD 渲染。它同时提供
浏览器控制台、异步任务 API、兼容接口、特征直推接口、命令行工具与训练入口。

> 当前预训练权重面向 **ShanghaiTech**。检测分数是模型风险信号，不应作为安防或人身决策的唯一依据。

## 平台效果预览

下面的素材由仓库当前 Web 控制台生成，已放在 `docs/assets/showcase/`，可以直接用于 GitHub README、项目介绍或答辩展示。示例数据用于说明界面和输出结构，实际分数以本地模型推理结果为准。

<div align="center">
  <img src="docs/assets/showcase/platform-demo.gif" alt="VADetector 平台使用流程演示" width="92%" />
  <br />
  <sub>从上传任务、处理进度到异常风险曲线的完整交互流程。</sub>
</div>

### 标注结果样式

这段素材来自仓库示例视频 `01_0014.mp4` 的真实推理输出。渲染器会把模型的时间片分数按视频总帧数对齐到原始画面，再叠加 HUD：当前片段风险分数、`NORMAL / ANOMALY` 状态、阈值标记、风险条和播放进度条。

<div align="center">
  <img src="docs/assets/showcase/annotated-result.gif" alt="标注结果视频片段演示" width="92%" />
  <br />
  <sub>标注结果 GIF：由真实输出 MP4 抽帧生成，分数和状态来自同一次模型推理。</sub>
</div>

<div align="center">
  <img src="docs/assets/showcase/annotated-result-frame.png" alt="标注结果峰值帧" width="92%" />
  <br />
  <sub>峰值帧截图：底部 HUD 展示峰值风险、异常标签、阈值位置和视频进度。</sub>
</div>

完整标注视频也保存在仓库中：[annotated-result.mp4](docs/assets/showcase/annotated-result.mp4)。

### 检测结果数据示例

| 输出项 | 示例值 | 说明 |
| --- | ---: | --- |
| 峰值风险 | `0.999` | 示例视频中的最高异常分数 |
| 平均风险 | `0.397` | 全部时间片风险均值 |
| 高风险占比 | `25.0%` | 超过阈值 `0.50` 的时间片比例 |
| 峰值片段 | `11 / 16` | 风险最高的时间片位置 |
| 输出素材 | `MP4 + GIF + PNG` | MP4 为真实标注输出，GIF/PNG 从该 MP4 抽取 |

<div align="center">
  <img src="docs/assets/showcase/detection-result.png" alt="检测结果面板和异常时间线" width="92%" />
  <br />
  <sub>结果页展示峰值风险、平均风险、高风险占比、处理耗时和异常时间线。</sub>
</div>

### 平台界面展示

<div align="center">
  <img src="docs/assets/showcase/platform-console.png" alt="VADetector Web 控制台界面" width="92%" />
  <br />
  <sub>响应式 Web 控制台支持拖拽上传、阈值调节、渲染开关、进度追踪、结果下载和曲线展示。</sub>
</div>

## 为什么是 v2

这个版本不是对研究代码换皮，而是一次完整的产品化重构。

| 维度 | v2 的变化 |
| --- | --- |
| 架构 | 从同名脚本堆叠改为 `modeling / inference / pipeline / service / web` 分层包 |
| 兼容 | 27 个历史 checkpoint 参数通过显式映射加载；固定输入回归误差为 **0.0** |
| 性能 | 每个任务只提取一次 I3D 特征、只推理一次；GPU 模型按需加载并在进程内复用 |
| 可靠性 | 去除硬编码 `/home/VAD`、全局 `.cuda()`、启动即占用 GPU、乱码日志与重复视频处理 |
| API | 异步任务、进度查询、健康检查、配置查看、视频/`.npy` 两种输入和原接口兼容 |
| 体验 | 全新的响应式 Web 控制台、拖拽上传、阈值控制、风险曲线与标注视频播放/下载 |
| 工程 | 类型化配置、安全权重加载、CLI、自检、训练入口、测试、CI 与第三方声明 |

## 工作流

```mermaid
flowchart LR
    A["视频 / I3D 特征"] --> B["输入校验"]
    B --> C["I3D RGB 特征提取"]
    C --> D["局部上下文路径"]
    C --> E["全局记忆路径"]
    D --> F["门控时序融合"]
    E --> F
    F --> G["片段风险评分 + 平滑"]
    G --> H["统计 / 时间线 / 标注视频"]
```

模型实现位于 `vadetector/modeling/`。局部路径关注短时邻域，全局路径用分段记忆表示长程语义，
再通过可学习门控融合；对外使用新模块命名，加载器会自动翻译仓库自带旧权重的键名。

## 快速开始

### 1. 创建环境

```bash
git clone https://github.com/1515937438/VADetector-API.git
cd VADetector-API

conda create -n vadetector python=3.10 -y
conda activate vadetector
```

建议先按 [PyTorch 官方安装器](https://pytorch.org/get-started/locally/)安装与你的 CUDA 匹配的
`torch` 和 `torchvision`，再安装其余依赖：

```bash
pip install -r requirements.txt
```

### 2. 环境自检

```bash
python -m vadetector.cli doctor
```

你应该能看到 checkpoint、I3D 权重、PyTorch、CUDA 和显卡名称的 JSON 报告。默认 checkpoint 为
`ckpt/SH__9774.pkl`。

### 3. 启动控制台

```bash
python -m vadetector.cli serve --host 0.0.0.0 --port 8000
```

打开 <http://127.0.0.1:8000>。首次提交任务时才会加载异常模型和 I3D；后续任务会复用已加载模型。

也可以让命令自动打开浏览器：

```bash
python -m vadetector.cli serve --open-browser
```

## 使用方式

### 浏览器控制台

控制台支持拖放视频、动态阈值、是否生成标注视频、五阶段处理进度、风险概览、时间片曲线和结果下载。
视频默认写入 `.runtime/outputs/`，特征缓存写入 `.runtime/features/`。

### 单视频 CLI

```bash
python -m vadetector.cli detect ./01_0014.mp4 --threshold 0.50

# 只计算分数，不生成视频
python -m vadetector.cli detect ./01_0014.mp4 --no-render
```

### 直接推理 I3D 特征

输入必须是形状为 `(segments, 1024)` 的非 pickle `.npy`：

```bash
python -m vadetector.cli features ./sample_rgb.npy --threshold 0.50
```

### API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/health` | checkpoint、设备和懒加载状态 |
| `GET` | `/api/config` | 可公开的模型与运行配置 |
| `POST` | `/api/jobs` | 创建异步视频检测任务，立即返回任务 ID |
| `GET` | `/api/jobs/{id}` | 查询阶段、进度、结果或错误 |
| `POST` | `/api/detect` | 同步兼容接口，保留原有核心返回字段 |
| `POST` | `/api/features` | 上传 I3D `.npy` 并直接评分 |
| `GET` | `/api/video/{id}` | 播放或下载生成的标注视频 |

异步任务示例：

```bash
curl -X POST "http://127.0.0.1:8000/api/jobs?threshold=0.5&render_video=true" \
  -F "file=@01_0014.mp4"
```

响应：

```json
{
  "job_id": "7f80...",
  "status": "queued",
  "status_url": "/api/jobs/7f80..."
}
```

兼容旧调用：

```bash
curl -X POST "http://127.0.0.1:8000/api/detect?save_video=true" \
  -F "file=@01_0014.mp4"
```

## 配置

所有运行路径都相对于仓库解析，不再依赖服务器上的固定目录。常用环境变量见 `.env.example`：

| 环境变量 | 默认值 | 用途 |
| --- | --- | --- |
| `VADETECTOR_DEVICE` | `auto` | 自动选 CUDA，或显式指定 `cpu` / `cuda:0` |
| `VADETECTOR_CHECKPOINT` | `./ckpt/SH__9774.pkl` | 模型权重路径 |
| `VADETECTOR_WORKSPACE` | `./.runtime` | 上传、缓存、输出和临时文件根目录 |
| `VADETECTOR_MAX_UPLOAD_MB` | `512` | 单次上传大小上限 |
| `VADETECTOR_KEEP_UPLOADS` | `false` | 完成任务后是否保留原始上传 |

Windows PowerShell 示例：

```powershell
$env:VADETECTOR_DEVICE = "cuda:0"
$env:VADETECTOR_WORKSPACE = "D:\vadetector-runtime"
python -m vadetector.cli serve
```

## 训练与评估

将 ShanghaiTech I3D 特征放在 `SHTech-i3d/`，并确认 `list/sh/*.list` 中的相对路径可用，然后执行：

```bash
python -m vadetector.cli train --epochs 50 --output-dir ./ckpt
```

训练使用设备无关张量、原生 checkpoint 命名和逐轮 AUC/AP/FAR 输出。新 checkpoint 可由 API 直接加载；
历史权重则由 `vadetector/modeling/checkpoints.py` 自动转换。

## 测试

```bash
pip install -r requirements-dev.txt
pytest
```

测试覆盖：历史 checkpoint 的逐值回归、参数映射、平滑语义、健康接口和静态控制台。核心回归使用固定
`2 × 19 × 1024` 输入，确保架构重命名后输出不漂移。

## 项目结构

```text
VADetector-API/
├── app.py                         # 最小 ASGI 入口
├── vadetector/
│   ├── modeling/                 # 新模型架构与历史 checkpoint 映射
│   ├── static/                   # Web 控制台 HTML / CSS / JS
│   ├── config.py                 # 类型化配置和环境变量
│   ├── features.py               # I3D 懒加载与校验
│   ├── inference.py              # 特征推理
│   ├── pipeline.py               # 单次提取/推理/渲染编排
│   ├── rendering.py              # 视频 HUD
│   ├── service.py                # GPU 生命周期与并发边界
│   ├── training.py               # 数据、损失、训练和评估
│   ├── web.py                    # FastAPI 工厂与路由
│   └── cli.py                    # serve / detect / features / train / doctor
├── video_features/               # I3D / RAFT 特征提取组件
├── list/sh/                      # ShanghaiTech 划分、标签和 prompt 特征
├── ckpt/                         # 预训练 checkpoint
├── tests/                        # 回归与 API 测试
└── THIRD_PARTY_NOTICES.md        # 研究与第三方来源说明
```

## 已知边界

- RGB I3D 当前以 16 帧为一个时间片；少于 17 帧的视频无法产生完整特征。
- CPU 可以运行，但 I3D 视频提取速度较慢，交互式使用建议 NVIDIA GPU。
- 当前进程会串行化 GPU 任务以避免显存竞争；横向扩展时建议一张 GPU 对应一个 worker。
- 异步任务状态保存在进程内，服务重启后不会恢复历史任务；生成的视频文件仍保留在运行目录。

## 结果与兼容性

仓库原实验记录的 ShanghaiTech 指标为 AUC **98.25%**、AP **72.77%**、FAR **0.00%**。
硬件、CUDA、PyTorch、数据预处理和评估脚本都会造成轻微差异。v2 对自带 checkpoint 做了固定输入逐值回归，
模型前向输出与重构前完全一致；服务层减少重复计算，但不重新解释或校准模型分数。

## 致谢与来源

模型目标与预训练权重建立在
[PEL4VAD](https://github.com/yujiangpu20/PEL4VAD) 的研究基础上；视频特征抽取使用
[video_features](https://github.com/v-iashin/video_features) 体系。v2 对工程架构、模型组织、服务接口、
设备处理、渲染、前端和测试做了独立重写。详细说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

若在论文中使用相应方法或权重，请引用上游论文，并在发布或商用前核对第三方代码与权重条款。
