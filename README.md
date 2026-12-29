# AI Pokédex (`ai-pokedex`)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-MPS%20%7C%20CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![National Dex](https://img.shields.io/badge/Pok%C3%A9dex-Gen%201--9%20%C2%B7%201%2C025-E3350D)](https://pokeapi.co/)
[![Tests](https://github.com/mmmlikestomato/ai-pokedex/actions/workflows/ci.yml/badge.svg)](https://github.com/mmmlikestomato/ai-pokedex/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981)](LICENSE)

一个基于 **Google SigLIP-2 (`ViT-B-16-SigLIP2`) + 多策略主体分割 + 可选 RMBG-1.4 前景抠图** 的个人兴趣开源 Demo：**摄像头拍到什么就识别什么**，完整覆盖 **全九世代 1,025 只全国图鉴（#001–#1025）**，并提供极简宝可梦红白风 **Apple 液态玻璃** 交互界面与 **60-FPS 四角追踪框**。

A local-first, interactive **AI Pokédex** hobby demo powered by **Google SigLIP-2**, multi-cue subject detection/splitting, optional confidence-gated **RMBG-1.4** matting, and a minimalist red-and-white glassmorphic web UI covering all **1,025 Pokémon (Gen 1–9)**.

---

## Visual Showcase / 效果预览

![Complex Scenes Gallery 1](docs/assets/complex_gallery_1.png)

![Complex Scenes Gallery 2](docs/assets/complex_gallery_2.png)

| 单只公仔（唯一精框去重） | 暗黑模式 9 贴纸手机屏 |
| :---: | :---: |
| ![Snorlax Single Demo](docs/assets/snorlax_single_demo.jpg) | ![Dark Mode 9-Sticker Phone](docs/assets/dark_mode_phone_demo.jpg) |

---

## Core Highlights / 核心亮点

- **全九世代 1,025 只全国图鉴**：#001–#1025 扰动遍历实测 **Top-1 `99.41%`（1,019/1,025）**、**Top-3 `100.00%`（1,025/1,025）**、门限精准接受 **`99.32%`（1,018/1,025）**。
- **高对抗 OOD 拒识**：22 项真实物品/人物（自拍、眼镜、泰迪熊、橡皮鸭、键盘、手机纯文字等）+ 17 项卡通/游戏形象（卡比、哆啦A梦、海绵宝宝、史迪奇、龙猫、加菲猫等）= **39 / 39（100.0%，零误报）**。
- **复杂多主体与倾斜屏幕切分**：
  - 亮屏、暗黑模式、粉彩/条纹渐变、摩尔纹反光、梯形透视畸变及**双拇指压断黑边**的手机/平板屏均可自动识别并做 PCA 对齐切分；
  - 紧贴的多公仔与混杂泰迪熊/黄鸭人群可通过双通道色彩弹出 + Weber-Fechner 暗区相对对比 + 残差显著性独立拆出；
  - 无边框 TCG 卡牌与白底单角色画作自动禁用盲切九宫格。
- **少样本「教我公仔 / Teach My Toy」**：针对自己手头的实体玩偶，拍照即可一键录入校准后的 SigLIP-2 原型并支持实时增删管理（`/api/prototypes`）。
- **单只唯一最准框 + 多只防重叠排版**：红白液态玻璃极简 UI，60-FPS `requestAnimationFrame` 四角追踪角标、EMA 防抖死区、自适应紧凑标签与 2D 多锚点避让排版。
- **按需兜底抠图 & 摄像头流畅模式**：集成 `RMBG-1.4` ONNX（CoreML / CPU），仅在低置信非背景主体上触发；清晰摄像头帧自动跳过抠图并采用 `180px` 快速缩略图与 Stage-2 TTA 提前退出。

---

## Architecture / 技术架构

```mermaid
flowchart LR
    A["Webcam / Image Upload"] --> B["EXIF Transpose & Input Guard"]
    B --> C["SSD-Lite + 3-Mode Screen<br/>(Bright / Dark / Bridged Bezel)"]
    B --> D["3-Cue Saliency<br/>(Edge / Color / Weber Dark)"]
    C --> E["PCA Screen & Valley Split"]
    D --> F["Residual Uncovered-Toy Split"]
    E --> G["Batched SigLIP-2 ViT-B-16<br/>(1,025 Species + 28 OOD Prompts)"]
    F --> G
    G --> H{"Uncertain?<br/>(non-fast)"}
    H -- Yes --> I["Gated Dehaze / Rotation<br/>& RMBG-1.4 Matting"]
    H -- No --> J["Dedup & Single-Box Collapse"]
    I --> J
    J --> K["60-FPS Corner-Bracket UI<br/>& SQLite Pokédex"]
```

---

## Quick Start / 快速开始

### 1. 安装依赖（建议 Python 3.10+）

```bash
git clone https://github.com/mmmlikestomato/ai-pokedex.git
cd ai-pokedex

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 拉取图鉴元数据与官方立绘（不随仓库分发）

```bash
# 方式 A：全九世代 1,025 只全国图鉴（推荐，约 270 MB 立绘）
python -m src.pokedex_db fetch --start-id 1 --end-id 1025 --max-workers 12

# 方式 B：仅关都第一世代 151 只（快速体验）
python -m src.pokedex_db fetch --start-id 1 --end-id 151 --max-workers 8
```

### 3. （可选）配置 `RMBG-1.4` 前景抠图模型

如需要低光/复杂背景下的实体玩偶前景抠图救场，请将 `RMBG-1.4` ONNX 文件放置到：

```text
data/models/rmbg_1_4.onnx
```

> 若该文件不存在，程序会自动优雅降级为纯检测 + SigLIP-2 模式，不影响启动和识别。也可通过 `--no-matting` 显式关闭。

### 4. 启动 AI Pokédex Web 应用

```bash
python -m src.pokedex_app --host 127.0.0.1 --port 8001
```

首次启动会自动下载 `ViT-B-16-SigLIP2` 权重并构建 `data/clip_pokedex_prototypes.pt`（约 9.1 MB），随后打开浏览器访问 **`http://127.0.0.1:8001`** 即可开始实时识别与图鉴收录。

> 设备选择支持 `--device auto`（默认顺序：`MPS → CUDA → CPU`），也可手动指定 `--device cpu`、`--device mps` 或 `--device cuda`。

### 5. 运行离线单元测试（无需下载 `data/` 与大模型）

```bash
pytest -q
```

---

## Benchmarks & Performance / 基准与性能

![Full 1,025 & Efficiency Report](docs/assets/full_1025_and_efficiency.png)

![Performance Redline Dashboard](docs/assets/performance_redline.png)

在 **Apple Silicon M3（16 GB）** 上的实测摘要：

- **单只公仔摄像头 `fast_mode`**：`416.5 ms`（`mat=0`，JSON 载荷 `252 KB`）
- **9 伊布粉彩手机屏 `fast_mode`**：`1,151.8–1,174.9 ms`（`9/9`，`0 FP`）
- **双拇指断边 9 伊布 `fast_mode`**：`1,117.8 ms`（`9/9`，`0 FP`）
- **4 线程并发 HTTP `/api/detect_predict`**：`4 / 4 HTTP 200`（总壁钟 `2,809.8 ms`，中位 `1,998.2 ms`）
- **内存与磁盘**：进程峰值 RSS `2.05 GB`、MPS 驱动显存 `3.24 GB`、本地资产合计 `445.5 MB`

完整测试数据与迭代消融见 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)。

---

## Project Structure / 项目结构

```text
ai-pokedex/
├── src/
│   ├── pokedex_app.py       # 本地 HTTP 服务、API 与启动预热入口
│   ├── pokedex_ui.html      # 宝可梦红白液态玻璃 UI + 60-FPS 角标排版引擎
│   ├── pokedex_db.py        # SQLite 图鉴数据库与 PokéAPI 并发拉取工具
│   ├── clip_engine.py       # SigLIP-2 零样本 + 少样本原型管理与批量推理
│   ├── detector.py          # SSD-Lite + 三模屏幕 + 三通道显著性 + 去重与排版
│   ├── matting.py           # 可选 RMBG-1.4 ONNX (CoreML / CPU) 前景抠图
│   └── train.py / model.py / benchmark.py / compress.py / explain.py / webapp.py
│                            # 附带：早期轻量级 CNN 训练、剪枝量化与 Grad-CAM 实验脚本
├── tests/                   # 84 项纯离线单元测试（CI 自动运行）
├── configs/                 # 早期 CNN 实验配置
├── scripts/                 # 盲测辅助脚本
├── docs/assets/             # 无隐私演示图与性能看板
├── .github/workflows/ci.yml # GitHub Actions 自动化离线单测
├── BENCHMARK_REPORT.md      # 完整基准报告与演进记录
├── requirements.txt
└── LICENSE                  # MIT License
```

---

## Disclaimer & License / 免责声明与开源协议

- **非官方个人兴趣项目 / Unofficial Fan Project**：本项目为独立、非商业的个人学习与技术演示项目，与 **Nintendo**、**Creatures Inc.**、**GAME FREAK inc.** 或 **The Pokémon Company** **无任何隶属、授权、背书或赞助关系**。`Pokémon`（宝可梦）及 `Pokédex` 等名称与标识为相关权利人的注册商标。
  This is an independent, unofficial, non-commercial hobby project and is not affiliated with, endorsed, sponsored, or approved by Nintendo, Creatures Inc., GAME FREAK inc., or The Pokémon Company. `Pokémon` and `Pokédex` are registered trademarks of their respective owners.
- **资产与演示图范围 / Assets & Takedown**：本仓库**不分发完整的图鉴立绘包、数据库文件、原始官方立绘归档或第三方模型权重**，所有运行数据均由用户通过脚本从公开数据源（[PokéAPI](https://pokeapi.co/) / [Hugging Face](https://huggingface.co/)）按需在本地获取。`docs/assets/` 目录仅包含少量带检测标注的实测演示截图与基准图表，仅用于技术效果展示；其中涉及的角色形象与相关知识产权归原权利人所有，**如有权利方提出异议，联系后将第一时间删除**。
  This repository does not distribute the Pokédex asset pack, SQLite database, original artwork archive, or third-party model weights. The `docs/assets/` directory contains only a small number of annotated demo screenshots and benchmark charts for technical showcase; underlying character rights remain with their respective owners and will be removed promptly upon request.
- **开源协议与第三方许可分离 / License Scope**：[MIT License](LICENSE) **仅适用于本仓库的自研源代码**。第三方模型权重与数据集各自遵循其原始许可协议——例如 `ViT-B-16-SigLIP2`、`SSDLite320`（torchvision），以及可选的 **`BRIA RMBG-1.4`（仅限非商业用途 / Non-Commercial Use Only）**；PokéAPI 元数据与官方立绘亦不适用本仓库的 MIT 协议。
  The [MIT License](LICENSE) applies **solely to this repository's source code**. Third-party models (`ViT-B-16-SigLIP2`, `SSDLite320`, and the optional `BRIA RMBG-1.4`, which is **non-commercial only**) as well as PokéAPI data and artwork remain governed by their respective original licenses.
