# 知图（ZhiTu）——本地多模态 AI 文献与图像管理助手

本仓库根目录为**实验 2：知图**。实验 1「基于多模态模型的噪声标签检测与纠正」的[代码与结果](./ZuoYe1/)和[实验报告](./ZuoYe1/experiment_report.md)在 `ZuoYe1/` 目录中。

用中文或英文在本地查英文论文、定位到 PDF 页码和片段，按自定义主题归档论文，或用一句话检索照片。按 [Experiment2.md](./Experiment2.md) 的六个接口实现。无需训练、API Key 或向量数据库服务。首次下载后，模型只从本地加载，查询和资料均在本机处理。

![知图本地应用：图片库与语义搜索](docs/app.png)

## 本地应用

完成下方环境和模型准备后，在项目根目录运行：

```powershell
python app.py
```

[app.py](./app.py) 会在本机启动服务并打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。应用和命令行共用默认索引，已有资料不必再次导入。界面资源全部来自 [ui/](./ui/)，无需安装 Node.js。关闭标签页不会停止服务，在启动终端按 Ctrl+C 退出并释放模型。

| 操作 | 用法 |
| --- | --- |
| 导入资料 | 选择图片或论文目录，也可直接粘贴路径。重新导入会跳过未变化的文件。 |
| 检索 | 选图片库或论文库，按 `/` 聚焦，输入描述后回车，或直接点击示例。按相关度显示前 12 项。首次查询需要加载对应模型，后续查询复用。 |
| 浏览 | 网格与列表可切换，支持按名称、修改时间、大小排序。默认画廊优先展示部分 COCO128 示例，不影响搜索排名。 |
| 预览 | 点击缩略图或文件名查看原图、PDF 命中页及片段。可复制路径或打开原件。用左右键切换，Esc 关闭。若浏览器不支持内嵌 PDF，可用“打开原件”。 |
| 收藏与历史 | 点击星标收藏，最近搜索可一键重放。记录只保存在当前浏览器的本地存储中，收藏按文件路径识别。 |
| 智能归档 | 支持单篇和批量。先检查来源路径、主题和目标路径，再确认移动。预览不会移动文件；编辑输入后必须重新预览。 |

可选参数：`python app.py --no-browser --port 8766 --device cpu --db .local/other.sqlite`。应用只监听回环地址，不要将端口转发给其他人。命令行在应用运行期间更新了索引时，刷新页面即可同步。

## 安装与复现

推荐使用 **64 位 Python 3.11** 和至少 8 GB 内存。建议预留 6 GB 磁盘用于数据和模型，另留空间安装 PyTorch。以下命令在项目根目录执行。已在 Windows、Python 3.11、PyTorch 2.7.1+cu128、RTX 5070 Ti 上运行。没有 NVIDIA 显卡可走 CPU，模型相同但较慢。

```powershell
conda create -n zhitu python=3.11 -y
conda activate zhitu

# NVIDIA + 支持 CUDA 12.8 的驱动。CPU 用户跳过此行，按下文选择 CPU 安装。
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

CPU 版 Windows/Linux 将上面安装 torch 的一行替换为 `python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu`。macOS 可用 `python -m pip install torch==2.7.1`。不用 Conda 也可先创建并激活 Python 3.11 venv。

### 准备模型和数据

实验 2 的模型、数据和自用下载脚本不随仓库提交。首次使用时，在项目根目录运行 Hugging Face 官方 CLI，按固定版本获取所需文件（两份权重共约 1.97 GB）。只使用一种检索功能时只需准备对应模型。

```powershell
hf download intfloat/multilingual-e5-small config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 --local-dir models/e5
hf download google/siglip2-base-patch16-224 config.json tokenizer.json tokenizer_config.json special_tokens_map.json preprocessor_config.json model.safetensors --revision 75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2 --local-dir models/siglip2
```

已有本地资料时可直接将下文建库命令中的目录替换为自己的目录，跳过参考数据核验。如需复现实验截图和数据核验，请按下列方式准备：

1. 按 [实验 2 附录](./Experiment2.md) 的 50 个链接获取论文，保存到 `data/papers/`，每个文件名保留对应的 arXiv 编号，如 `1706.03762.pdf`。编号只用于核对清单，不参与检索或分类。
2. 将 [COCO128 压缩包](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) 保存为 `data/coco128.zip`，解压至 `data/`，确认 `data/coco128/images/train2017/` 下有 128 张 JPG。保留压缩包供核验，无需标注。
3. 运行下面的建库命令。模型、数据和 SQLite 索引均保存在本机，各模型与数据沿用原作者许可。

## 运行

### 建库和检索

```powershell
python main.py index_papers data/papers
python main.py index_images data/coco128/images/train2017
python verify_data.py

python main.py search_paper "Transformer 的核心架构是什么？" -k 3 --html .local/papers.html
python main.py search_paper "如何通过残差连接训练更深的神经网络？" --files-only
python main.py search_paper "real-time object detection" --top-k 3 --json
python main.py search_image "在草地上吃草的斑马" -k 6 --html .local/images.html
python main.py search_image "a skier on snow" --files-only -k 3
```

索引命令递归处理子目录，支持 PDF 和 JPG/JPEG、PNG、WebP、BMP、TIF/TIFF。PDF 结果默认按文件去重，给出绝对路径、从 1 开始的 PDF 页序和片段；控制台优先围绕英文检索词或摘要截取最多 360 字符，JSON 保留完整片段。搜图默认给出文件路径和分数。用浏览器打开生成的 HTML 即可查看缩略图、片段及原文件链接。**HTML 含本机路径，图片结果还内嵌缩略图，不应直接公开。**

### 单篇添加与批量归档

以下 PowerShell 示例只操作副本，以免打乱参考数据；在其他系统上可手动复制 PDF 到对应目录。实际使用时把输入路径替换成自己的文件或目录。

```powershell
New-Item -ItemType Directory -Force .local/inbox,.local/filing
Copy-Item data/papers/*1810.04805*.pdf .local/inbox
$paper = (Get-ChildItem .local/inbox/*.pdf).FullName
python main.py add_paper "$paper" --topics "CV,NLP,RL" --db .local/demo.sqlite

Get-ChildItem data/papers -Filter *.pdf | Where-Object { $_.Name -match '1512\.03385|1506\.02640|1706\.03762|2103\.00020|2006\.11239' } | Copy-Item -Destination .local/filing
python main.py organize_papers .local/filing --topics "CV,NLP,Multimodal,GenAI,RL,Robotics" --dry-run --db .local/filing.sqlite
python main.py organize_papers .local/filing --topics "CV,NLP,Multimodal,GenAI,RL,Robotics" --db .local/filing.sqlite --html .local/archive.html
python main.py search_paper "attention" --db .local/filing.sqlite --files-only
```

**不加 `--dry-run` 会移动文件。** 默认在原文件所在目录或批量输入根目录建立主题子目录；可通过 `--output "D:/Library"` 指定目标根目录。归档时自动索引新论文并同步路径；重名时追加 ` (1)` 等编号，不覆盖原文件。若目录已整理好，重复批量执行不会再嵌套同名主题。中英文主题均可，用半角或全角逗号分隔，例如 `--topics "计算机视觉,自然语言处理,强化学习"`。主题互相重叠时仍只选择一个最高分主题，建议先预览。

### 参数与存储

| 参数 | 说明 |
| --- | --- |
| `--db PATH` | 适用于六个命令。默认项目下 `.local/library.sqlite`。多次导入会累积；给不同资料库指定不同数据库，搜索时使用同一路径。 |
| `--device auto/cpu/cuda` | 默认自动选择 CUDA，否则 CPU。显存不足时加 `--device cpu`。 |
| `--json` / `--html PATH` | 标准输出 JSON / 另存本地结果页，可组合使用。 |
| `--top-k K` 或 `-k K` | 搜索返回前 K 个不同文件，默认 5。 |
| `--files-only` | 只输出文件列表，可配合 JSON，便于脚本调用。 |

相同路径、大小、纳秒修改时间和索引版本会跳过重复编码。库外删除或修改的文件不再参与查询；移动、更新数据或迁移电脑后请重新索引。数据库含原文片段和绝对路径，未加密。图片无标注也能检索；纯扫描 PDF 需先 OCR，加密 PDF 需先解锁。单文件失败会报告原因并继续处理其他文件。退出码 0 表示成功、1 表示有文件失败、2 表示参数或运行错误。执行 `python main.py --help` 或子命令后加 `--help` 查看参数。

## 技术选型与检索机制

| 模块 | 实现与理由 |
| --- | --- |
| 文本 | [multilingual-E5-small](https://huggingface.co/intfloat/multilingual-e5-small) 输出 384 维向量，支持中文问题与英文论文对齐。比仅面向英文的轻量基线更贴合本任务。PyMuPDF 逐页提取，按 tokenizer 切成最多 320 token、重叠 64 token 的片段，保留页码。 |
| 分类 | 用 E5 对主题描述和论文开头、摘要做零样本匹配；常用缩写扩展为领域描述，每命中一个不同术语加 0.012，最多加 0.04。不按文件名或样本编号分类。 |
| 图像 | [SigLIP 2 Base Patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) 的图像和多语言文本编码器共享 768 维空间，可直接用中文搜图。图片按 EXIF 方向校正后转 RGB，模型预处理至 224×224；文本小写、补齐或截断到 64 token。 |
| 存储 | Python 自带 SQLite 持久化路径、页码、原文和 float32 向量。NumPy 对归一化向量做精确内积；无需额外服务或近似检索参数。时间随库规模线性增长，适合课程数据和个人小型资料库。 |

E5 查询和文档分别加 `query:`、`passage:` 前缀，掩码平均池化后 L2 归一化。单看最大相似度容易选中长论文引用列表；因此论文得分为 **0.55 × 首段分 + 0.45 × 最佳片段分**，其中片段以余弦相似度为基础，按命中的英文关键词比例最多加 0.015，后续页若年份、作者缩写或 arXiv 引用密集则片段减 0.06。返回最佳片段所在页，不生成答案。图像直接按余弦相似度排序。各分数仅用于同一查询内排序，不能解释为概率，也不能跨模态比较。

代码入口：[main.py](./main.py)；[模型封装](./library/encoders.py)；[任务调度](./library/actions.py)；[分类与归档](./library/papers.py)；[向量索引](./library/store.py)；[结果页](./library/report.py)。

上游开源实现与用法参考：[Microsoft E5](https://github.com/microsoft/unilm/tree/master/e5)、[Transformers SigLIP](https://github.com/huggingface/transformers/tree/v4.51.3/src/transformers/models/siglip)、[PyMuPDF](https://github.com/pymupdf/PyMuPDF)。本项目使用已有权重做推理，索引、检索排序、归档和演示流程在本仓库实现。

## 演示报告

在同一默认索引上执行 `python verify_data.py`，核验结果如下。论文页数包含没有可提取文本的页，不按页数推算向量数。

| 参考库 | 文件数 | 已核验内容 | 向量数 |
| --- | ---: | --- | ---: |
| arXiv 论文 | 50 | 1,672 页，片段页码在有效范围内 | 6,557 |
| COCO128 | 128 | 逐张解码并与原压缩包比对 | 128 |

### 跨语言论文检索

在 50 篇论文中提问“Transformer 的核心架构是什么？”，首条命中 *Attention Is All You Need* 第 1 页，综合分 0.8339。下图是命令生成的本地 HTML 页面截图。展示片段优先选用命中页内含检索词的摘要，便于读者核对原文。

![本地论文检索结果](docs/papers.png)

### 以文搜图

下图来自 128 张 COCO128 图片的真实检索。中文查询“在草地上吃草的斑马”的前两张是 `000000000034.jpg`、`000000000154.jpg`，均含斑马。后续结果包含大象和长颈鹿，说明相似草地场景也可能被召回。

![从 COCO128 找到吃草的斑马](docs/images.png)

### 论文归档

单文件测试中，BERT 副本被移入 NLP。批量测试中，5 篇副本被移到 4 个主题目录。以下为实际移动后的命令结果页，非人工指定标签。

![五篇论文归档后的目标目录](docs/archive.png)

### 验证方法

```powershell
python -m unittest discover -s tests -v
python verify_data.py
```

[离线测试](./tests/test_library.py) 使用小型替身编码器，检查真实 PDF/图片读写、重复索引、排序与页码、路径更新、预览、重名保护、坏文件和 HTML 转义，不衡量模型质量。[数据核验](./verify_data.py) 需要先下载并建立默认索引，检查清单、PDF 可读性、图片与压缩包字节一致性、索引有效性、向量长度和页码。截图是功能演示，不是带标准答案的准确率评测。
