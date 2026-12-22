# 面向商户评论的情感分析与可解释预测系统

自然语言处理期中课程设计。项目包含真实训练的三类模型、消融实验、固定数据划分、全部测试集预测及模板格式Word报告。全部核心功能在本地运行，不调用在线大模型接口。

## 1. 启动演示

本机双击 `启动演示.cmd`，保持终端运行，在浏览器打开 http://127.0.0.1:8766 。也可以在项目目录运行：

```powershell
.\run_project.ps1
```

界面包含单条分析、实验对比和批量预测。批量CSV必须包含 `text` 列，可使用 `data/demo_reviews.csv`。支持正面/负面英文评论，不支持中文情感识别或中性类别。TextCNN只处理前256个清洗后词。模型输出未经概率校准，不应解释为可靠置信度。

启动脚本优先使用本机 `D:\anaconda\python.exe`，其他电脑可指定 `-PythonExe`。本机Anaconda环境有重复Intel OpenMP运行库，启动脚本只在选择Anaconda解释器时设置进程级 `KMP_DUPLICATE_LIB_OK=TRUE`，实际实验环境记录于 `results/environment.json`。其他电脑建议使用下面的干净虚拟环境，避免依赖此兼容措施。

## 2. 新电脑安装

建议Python 3.12，CPU即可加载模型进行推理；重新训练TextCNN推荐NVIDIA GPU。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

GPU训练需要与驱动匹配的PyTorch CUDA构建；本次实际使用PyTorch 2.5.1 / CUDA 12.1。若安装的是CPU构建，程序会自动使用CPU。所有模型均应只加载本项目提供或自行生成的可信模型文件。

## 3. 命令行预测

```powershell
python predict.py --text "The food was delicious and the staff were friendly." --model lr --explain
python predict.py --input data/demo_reviews.csv --output predictions.csv --model textcnn
```

模型参数为 `nb`、`lr`、`textcnn`。`--explain` 输出逻辑回归的TF-IDF×权重贡献，解释对象始终是逻辑回归。

## 4. 重现实验

交付包已经包含固定训练/验证/测试CSV、原始行号、规范化文本哈希、初始词嵌入矩阵及词表。无需另行下载完整GloVe即可重新训练相同配置：

```powershell
python train.py --reuse-data
python make_figures.py
python verify_project.py
```

`--reuse-data` 使用交付CSV及同一初始嵌入矩阵，并重新训练所有模型。程序会覆盖同名模型与实验输出；如需保留本次结果，请先复制项目目录。硬件、库构建和浮点运算差异可能造成末位变化；GPU耗时也会随负载改变。随机种子、早停与数据哈希均有记录。

若从原始压缩包完整重做数据审计和抽样，并使用同一GloVe资源：

```powershell
python train.py --archive ../yelp_review_polarity_csv.tar --glove /path/to/glove.6B.50d.txt
```

省略 `--glove` 且不使用 `--reuse-data` 时会随机初始化词嵌入，属于另一配置，不能与本报告的GloVe结果混用。

## 5. 数据与资源来源

- Yelp Review Polarity：Zhang、Zhao、LeCun在2015年提出的公开二分类基准；原始训练560,000条、测试38,000条，标签1/2转为0/1。
- 数据说明：https://www.tensorflow.org/datasets/catalog/yelp_polarity_reviews
- 数据镜像：https://s3.amazonaws.com/fast-ai-nlp/yelp_review_polarity_csv.tgz
- 数据集论文：https://arxiv.org/abs/1509.01626
- TextCNN参考论文：Kim, 2014，https://aclanthology.org/D14-1181/
- GloVe参考论文：https://aclanthology.org/D14-1162/
- GloVe资源：https://nlp.stanford.edu/projects/glove/ ，本次使用 `glove.6B.50d.txt`。仅保留本项目训练词表对应的初始向量，未打包完整171MB词向量文件。
- Scikit-learn：https://scikit-learn.org/stable/ ，实际运行版本1.7.2。
- PyTorch：https://pytorch.org/ ，实际运行版本2.5.1。

`data/DATASET_README.txt` 保留原始数据说明。原始README中星级映射存在疑点，因此本项目只依据已给定二分类标签，不重新推断星级，不将全部Yelp商户评论误称为纯餐饮数据。

## 6. 实验设计与文件对应

| 文件 | 作用 |
|---|---|
| `config.json` | 训练规模、词表、架构和随机种子 |
| `src/core.py` | 清洗、编码、TextCNN、统一推理和解释 |
| `train.py` | 审计、训练、验证集选模、最终测试 |
| `app.py`、`ui/index.html` | 仅绑定127.0.0.1的本地交互界面 |
| `predict.py` | 单条及CSV批量预测 |
| `verify_project.py` | 数据隔离、指标重算、模型重载和解释核验 |
| `data/train.csv`、`validation.csv`、`test.csv` | 固定划分与原始来源行号 |
| `data/initial_embedding.npy`、`models/vocab.json` | 可复现的初始词向量与训练集词表 |
| `models/*.joblib`、`*.pt` | 训练完成的模型 |
| `results/data_audit.json` | 重复、空文本、冲突标签与数据哈希 |
| `results/validation_search.csv` | 全部线性模型验证集参数搜索 |
| `results/history_seed*.csv` | TextCNN逐轮训练记录 |
| `results/cnn_runs.json` | 各次训练的最佳轮次与耗时 |
| `results/model_comparison.csv` | 主模型与消融配置的最终测试结果 |
| `results/test_predictions.csv` | 38,000条测试评论全部预测，可重算指标 |
| `results/bootstrap.json` | LR与选定TextCNN的配对bootstrap区间 |
| `results/slice_metrics.csv`、`error_cases.csv` | 文本长度、否定词分组与固定抽样错误案例 |
| `results/figures/` | 从真实记录生成的论文图表 |
| `results/screenshots/` | 实际本地界面运行截图 |
| `results_training.log` | 本次完整训练日志 |
| `qa/` | 报告生成、模板及内部排版核验材料 |

主比较采用相同训练/验证/测试划分，但输入表示不同；TextCNN额外使用通用预训练GloVe，不能把差异单独归因于分类器结构。参数选择仅使用验证集。TextCNN运行42、52、62三个种子，部署种子按验证Macro-F1选取，全部种子的测试结果同时保留。学习曲线仅针对固定C=1的逻辑回归，不代表TextCNN的样本量变化规律。

## 7. 相对已有课堂作业的新增工作

已有作业提供Yelp任务背景与本机数据资源。本项目重新组织独立源码，新增跨集合重复检查、固定官方测试集、20,000条训练数据、验证集参数搜索、词序列TextCNN与三随机种子、预处理消融、学习曲线、配对区间、长度/否定词切片、精确线性贡献解释、批量导出和本地交互界面。朴素贝叶斯、逻辑回归的优化使用Scikit-learn；TextCNN前向结构、训练循环和实验组织自行实现。报告应在理解代码并亲自演示后提交。
