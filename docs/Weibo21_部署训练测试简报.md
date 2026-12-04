# IECDF Weibo21 部署、训练与测试简报

记录日期：2026-12-04。以下数字来自本次服务器文件与运行日志，属于一次实验结果。

## 1. 环境与部署

- 工程：`/root/code/IECDF`；代码仓库：<https://github.com/liqiao96/IECDF>。
- Python：`/root/autodl-tmp/conda_envs/iecdf/bin/python`；GPU：RTX 4080 SUPER。
- 环境曾验证 CUDA 可用，PyTorch `2.2.2+cu121`、NumPy `1.26.4`、Transformers `4.40.2`、`mamba-ssm 2.0.4` 和 `cn_clip` 可导入；当时 `pip check` 无依赖冲突。
- 本地预训练权重：`/root/autodl-tmp/models/chinese_roberta_wwm_ext/`、`/root/autodl-tmp/models/mae_pretrain_vit_base.pth`、`/root/autodl-tmp/models/cn_clip_vit_b16/clip_cn_vit-b-16.pt`。`main.py`、`test.py` 和 `model/Net_CN.py` 已配置使用这些绝对路径。
- 代码仓库不包含数据、预训练模型或本次训练权重；迁移机器时需单独复制。若目录不同，应同步修改上述文件中的路径。

## 2. 数据准备

原始 Weibo21 位于 `/root/autodl-tmp/datasets/weibo21/`。总表 `all_datasets_Weibo21_origin.xlsx` 有 9,128 行；收到的训练、验证、测试文件分别为 4,928、616、616 行，合计 6,160 行。使用 `scripts/clean_weibo21_splits.py` 处理领域标注、重复和异常样本后，训练实际读取 `/root/autodl-tmp/datasets/weibo21_clean/`：

| 划分 | 清理前 | 本次使用 |
| --- | ---: | ---: |
| 训练 | 4,928 | 4,737 |
| 验证 | 616 | 611 |
| 测试 | 616 | 615 |
| 合计 | 6,160 | 5,963 |

图片按行预处理为 MAE 和 CN-CLIP 两套 `.pkl` 缓存，分别对应三个划分，生成过程见 `scripts/build_weibo21_image_cache.py`。训练 DataLoader 为避免最后一个单样本批次而丢弃末批，故每轮实际参与优化的训练样本为 4,736；验证和测试不丢批。

## 3. 训练

在 Linux/AutoDL 终端运行：

```bash
cd /root/code/IECDF
/root/autodl-tmp/conda_envs/iecdf/bin/python main.py --dataset weibo21 --epoch 50 --batchsize 64 --gpu 0
```

本次训练完成 50 轮，初始学习率 `1e-4`。保存策略按验证集宏 F1 保留排名前两位权重；日志与权重目录为 `/root/autodl-tmp/param_model/20261204_105448_weibo21/IECDF/`。

| 权重 | 轮次 | 验证宏 F1 |
| --- | ---: | ---: |
| `weibo21_epoch_010_f1_0.636052.pkl` | 10 | **0.6361** |
| `weibo21_epoch_009_f1_0.626816.pkl` | 9 | 0.6268 |

最佳轮次的验证准确率为 **0.6367**，AUC 为 **0.6042**。第 50 轮验证宏 F1 为 **0.5753**；正式测试使用第 10 轮权重。`weibo21_best.pkl` 是指向第 10 轮权重的符号链接。训练细节见 `training_weibo21_log.txt`、`training_weibo21_loss.txt` 和 `top2_checkpoints.json`。

## 4. 独立测试

测试前修复了 `test.py` 构造 `MDModel` 时多传 `dataset_name` 参数的问题。`python -m py_compile test.py` 通过。随后使用第 10 轮最佳权重运行：

```bash
cd /root/code/IECDF
/root/autodl-tmp/conda_envs/iecdf/bin/python test.py --dataset weibo21 --test_split test --batchsize 64 --gpu 0 --weight_path /root/autodl-tmp/param_model/20261204_105448_weibo21/IECDF/weibo21_epoch_010_f1_0.636052.pkl
```

测试读取 615 条样本并正常退出，最终分支结果：

| 指标 | 结果 |
| --- | ---: |
| 准确率 | **0.6537** |
| 宏 F1 | **0.6531** |
| 宏精确率 | 0.6554 |
| 宏召回率 | 0.6542 |
| AUC | 0.5873 |

详细输出为同一权重目录中的 `test_summary_test.txt` 和 `test_final_test.txt`。测试程序之后再次运行会覆盖这两个同名文件；当前汇总文件记录相同指标。

## 5. 解释与后续核查

- IECDF 原论文在 Weibo21 报告总体宏 F1 **0.9406**，论文描述的训练/验证/测试比例为 **7:1:2**，且报告五次独立运行均值。本次数据文件约为 **8:1:1**、经清理后仅 5,963 条，且本报告是一轮训练。因此这两个数字不能直接当成同设置对比。
- 当前 `utils.metricsTrueFalse()` 对 Weibo21 的 `Real News` / `Fake News` 名称可能与 Excel 中的标签语义相反。总体准确率、宏 F1 不受名称影响；分类别结果在修正语义前不宜引用。
- 代码中领域专家输出可能与原批次样本顺序错位，尚未通过针对性实验确认影响。后续研究应先核查这一点和数据划分，再建立多随机种子基线。
