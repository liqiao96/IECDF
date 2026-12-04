# IECDF 部署与运行 README（Weibo21）

本说明针对当前仓库的 Weibo21 配置。代码、数据、预训练权重和训练输出需分别准备；大文件不放入 Git。

## 1. 环境要求

推荐使用 Linux + NVIDIA GPU + CUDA。当前实验环境：Python 3.10、PyTorch 2.2.2+cu121、NumPy 1.26.4、Transformers 4.40.2、tokenizers 0.19.1、huggingface-hub 0.23.5、mamba-ssm 2.0.4、cn-clip。`requirements.txt` 列出项目依赖；安装 PyTorch/CUDA 时请按目标机器匹配官方安装命令。

```bash
conda create -n iecdf python=3.10 -y
conda activate iecdf
# 先安装与本机 CUDA 匹配的 PyTorch，再安装项目依赖
pip install -r requirements.txt
python -c "import torch, transformers, cn_clip, mamba_ssm; print(torch.__version__, torch.cuda.is_available())"
```

RTX 4080 SUPER 可以运行本项目配置。训练模型较大，建议预留约 16 GB 显存；完整模型检查点每份约 7.7 GiB。

## 2. 获取代码

```bash
git clone https://github.com/liqiao96/IECDF.git
cd IECDF
```

## 3. 准备预训练权重

Weibo21 运行需要下列本地资源，路径默认写在 `main.py`、`test.py` 和 `model/Net_CN.py` 中：

```text
/root/autodl-tmp/models/bert-base-chinese/{config.json,model.safetensors,vocab.txt}
/root/autodl-tmp/models/mae_pretrain_vit_base.pth
/root/autodl-tmp/models/cn_clip_vit_b16/clip_cn_vit-b-16.pt
```

中文编码器使用 Hugging Face `google-bert/bert-base-chinese`。如机器上的模型放在其他路径，请修改 `main.py` 和 `test.py` 的 `--bert`、`--bert_vocab_file` 默认值，并修改 `model/Net_CN.py` 中 MAE 与 CN-CLIP 路径。

## 4. 准备 Weibo21 数据

数据需有文本、标签、图片路径和 `category` 领域列；图片路径相对数据根目录。每个划分需要对应两个按行对齐的缓存文件：

```text
<data-root>/train_datasets.xlsx
<data-root>/val_datasets.xlsx
<data-root>/test_datasets.xlsx
<data-root>/train_loader.pkl
<data-root>/train_clip_loader.pkl
<data-root>/val_loader.pkl
<data-root>/val_clip_loader.pkl
<data-root>/test_loader.pkl
<data-root>/test_clip_loader.pkl
```

每个 Excel 至少应包含 `content`、`label`、`category`、`image` 列。Weibo21 标签约定为 `0=Fake`、`1=Real`；领域名必须对应 `main.py`/`test.py` 中的九领域映射。

保留收到的三个划分全部行并补齐领域标签，可参考脚本：

```bash
python scripts/prepare_weibo21_full_splits.py \
  --source /path/to/weibo21 \
  --output /path/to/weibo21_full
```

图像缓存由 MAE 与 CN-CLIP 两套预处理组成：

```bash
python scripts/build_weibo21_image_cache.py \
  --root /path/to/weibo21_full --split all
```

默认遇到无法读取的图像会报错。若为保持划分行数而显式使用占位图：

```bash
python scripts/build_weibo21_image_cache.py \
  --root /path/to/weibo21_full --split all --allow-missing
```

该选项将黑色占位图写入两种缓存，并为每个划分生成 `<split>_missing_images.json`。使用前应记录缺图样本和处理决定。脚本按每条新闻图片列表顺序取第一张可读图。

**当前 AutoDL 数据差异：**原始总表为 9,128 行，但目前拿到的 train/val/test 文件合计 6,160 行（4,928/616/616，约 8:1:1）。论文写 9,128 条和 7:1:2；目前尚未确认作者实验实际使用的划分文件。当前复现目录为 `/root/weibo21_full_repro`，5 条领域冲突按 JSON 多数标注，训练集中 1 条缺图使用黑色占位图。跨环境部署时应优先确认数据来源和行顺序，不能仅依靠文件名推断与论文划分相同。

## 5. 训练

默认保存目录为 `/root/autodl-tmp/param_model`。传入数据目录覆盖数据配置：

```bash
python main.py \
  --dataset weibo21 \
  --root_path /path/to/weibo21_full \
  --epoch 50 --batchsize 64 --gpu 0 \
  --save_param_dir /path/to/param_model
```

AutoDL 当前环境命令示例：

```bash
cd /root/code/IECDF
/root/autodl-tmp/conda_envs/iecdf/bin/python main.py \
  --dataset weibo21 \
  --root_path /root/weibo21_full_repro \
  --epoch 50 --batchsize 64 --gpu 0 \
  --save_param_dir /root/autodl-tmp/param_model
```

程序按验证集宏 F1 保留前两份权重，并写训练 loss、验证日志和 `top2_checkpoints.json`。请确保保存盘空间足够容纳至少两份模型权重及临时文件；一次完整保存两份约需 16 GB 可用空间。

## 6. 测试

选择验证集宏 F1 最佳的权重，在独立测试集评估：

```bash
python test.py \
  --dataset weibo21 \
  --root_path /path/to/weibo21_full \
  --test_split test --batchsize 64 --gpu 0 \
  --weight_path /path/to/run/IECDF/weibo21_epoch_XXX_f1_XXXXXX.pkl
```

不要根据测试集结果继续调参。测试指标保存在权重文件所在目录的 `test_summary_test.txt` 与 `test_final_test.txt`；同名文件会被后续测试覆盖。

## 7. 当前代码修复记录与注意事项

- 领域专家输出现在按原批次索引还原，避免交错领域批次中的样本错位。
- 冻结的 BERT、MAE、CN-CLIP 在训练时保持 `eval()`，关闭冻结编码器内部 dropout。
- Weibo21 的 Real/Fake 分类指标映射修正为 `0=Fake`、`1=Real`。
- 评测收集顺序仍需专门用样本 ID 验证：模型分支输出按领域拼接，验证/测试代码必须对预测和标签执行相同的领域重排。在该点核验前，已生成的分类指标应谨慎解释。
- 第二轮 6,160 行实验：验证宏 F1 0.5972，测试准确率 0.6088、宏 F1 0.6035、AUC 0.5558。属于单次运行且划分与论文描述不一致，不能直接与论文五次运行均值 0.9406 比较。

更多修改细节见 `docs/相对官方源码的修改说明.md`；实验记录见 `docs/Weibo21_部署训练测试简报.md` 及对应 Word 文件。
