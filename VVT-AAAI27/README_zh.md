# VVT：面向多模态机器翻译的验证式选择性视觉条件框架

对应 AAAI-27 论文：

**Seeing Is Not Always Believing: Verified Selective Visual Conditioning for Multimodal Translation**

VVT 将视觉证据验证与翻译生成分离：先从源句抽取视觉声明，再利用配对图像逐条验证，只将图像支持的声明转换为紧凑文本证据传递给翻译模型。如果没有抽取到声明，或没有声明通过验证，则回退到仅使用源句的翻译路径。

## 核心组成

- 声明类型：Color、Quantity、Action、Relation。
- 训练目标：Text-only Translation Replay、Verified-evidence Translation、Same-image Counterfactual Verification。
- 推理路径：Text Translation、Fallback Text Translation、Verified Visual-Text Translation。
- 主干模型：Qwen3-VL-4B；泛化模型：Qwen3-VL-8B、InternVL3-8B。

## 正式实验配置

- 正式训练预算：2,500 updates。
- 每 500 updates 评估并保存 checkpoint。
- 最终使用 checkpoint-2500。
- 验证损失权重：alpha = 0.15。
- alpha 在 M3-AmbigCaps 英译印地语开发集上确定，随后固定用于其余方向和数据集。
- 3,000 updates 仅用于开发阶段的 checkpoint 选择诊断，不是正式报告实验的训练预算。

## 目录

- `src/preprocess/`：数据规范化、Stanza 声明抽取、声明筛选、多语言对齐。
- `src/claims/`：视觉声明验证、同图反事实声明构造。
- `src/training/`：VVT、Text-SFT、Image-Text-SFT 及消融训练。
- `src/inference/`：VVT 三路径推理及基线推理。
- `src/evaluation/`：BLEU、chrF++、COMET、CCDA、视觉扰动和运行效率评测。
- `src/analysis/`：声明类型统计和人工评测辅助工具。
- `configs/paper_config.json`：论文配置。
- `docs/`：数据格式、命令行参数、复现流程和发布审计。

## 使用

先安装与 CUDA 版本匹配的 PyTorch/torchvision，再执行：

```bash
pip install -r requirements.txt
python -c "import stanza; stanza.download('en')"
bash scripts/run_smoke_test.sh
python -m unittest discover -s tests -v
```

每个训练和评测脚本均可通过 `--help` 查看参数。所有数据、模型和输出路径都需要由使用者自行指定。

## 数据与模型

压缩包不包含完整数据集、图像库、预训练权重或 LoRA checkpoint。请根据 `docs/DATA.md` 准备公开数据，并遵守各数据集及模型的使用许可。

## 发布说明

当前压缩包是 GitHub 发布候选版。显著性检验、人工评测汇总、checkpoint/alpha 分析的最终脚本尚待补齐；具体见 `docs/RELEASE_AUDIT.md`。公开前还需要由作者确定代码许可证。
