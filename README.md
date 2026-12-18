# Human Object Cortex Residual Representations (LOC vs. VVC)

**剥离视觉与显性分类后，人类客体皮层是否仍存在跨被试可泛化的隐含语义表征？**

本项目基于 **THINGS-fMRI** 数据库（3 名被试 × 720 概念 × 12 张自然图像），聚焦外侧枕叶复合体（LOC）与腹侧视觉复合体（VVC），通过嵌套分块岭回归剥离 V1、DINOv2 与 THINGS-53，再对残余跨被试表征几何进行自下而上的结构辨识与多层次竞争模型归因。

> 📄 **完整技术报告、统计细节与讨论见 [REPORT.md](./REPORT.md)**

---

## 核心发现

- **剥离完备性成立**：Phase 1 解释了 LOC 约 **94.1%–94.9%**、VVC 约 **88.2%–92.7%** 的跨被试共享 RDM 方差；Phase 2 反向解码（THINGS-53 全部 0/53、DINOv2/V1 主成分样本外 $R^2<0$）、去均值 V1 RDM 与 RBF 核审计全部通过。
- **残余几何稳健但连续无簇**：LOC 存在 **2 条跨被试 CV-PLS 共享主轴**（核心区 4 条）与 **4–9 维分布式 rCCA 线性方向**，第 3 被试留出预测 $p=0.000999$；VVC 收敛为 **1 条单维轴**，与 LOC Axis 1 共线（$r=-0.8101$）。两区均为连续梯度，无离散聚类、无弯曲非线性流形。
- **非语言语义归因被否决**：控制 ResNet50_L3L4 或 CLIP_Image 后，LOC 原本显著命中的 8–10/66 个 THINGS-66 行为维度全部归零；THINGS-66、SBERT、CLIP-Text 的两步正交独立增量严格为负。
- **残余主体最可能来源**：剥离全部视觉与语义模型后约 **93%+** 的跨被试 RDM 结构仍留存，但核心极端词高度异质、无可命名高阶概念主题；更可能反映**同刺激照片触发的中高层图像物理细节/构图上下文**，或皮层固有的非语言生态组织拓扑。

---

## 分析流水线

```mermaid
flowchart TD
    A[Phase 0<br/>uniqueID 对齐与满秩校验] --> B[Phase 1<br/>嵌套 5折 Banded Ridge 联合剥离<br/>V1 + DINOv2 + THINGS-53]
    B --> C[Phase 2<br/>三重完备性审计<br/>反向解码 / V1 RDM / RBF]
    C --> D[Stage 3<br/>CV-PLS / CV-rCCA 几何辨识<br/>流形与聚类证伪]
    D --> E[Phase 4<br/>ResNet50 / CLIP / THINGS-66 / SBERT<br/>两步正交增量归因]
```

---

## 仓库结构

```text
THINGS_LOC_VVC_Representation/
├── README.md
├── REPORT.md                  # 完整学术研究报告
├── requirements.txt
├── code/
│   ├── stage3_utils.py
│   ├── stage3_step1_axes.py
│   ├── stage3_step2_manifold.py
│   ├── stage3_step3_clustering.py
│   └── phase4_unified_attribution.py
├── data/metadata/             # 720 概念刺激与对齐轻量元数据
├── phase0/                    # uniqueID 对齐产物与满秩校验报告
├── phase1/                    # LOC vs VVC 剥离回归与诊断
├── phase2/                    # 完备性审计表
├── phase3/
│   ├── figures/
│   └── sub01_vs_sub02/
└── phase4/
    ├── figures/
    └── axis_semantics/
```

---

## 快速复现

```bash
# 环境
python >= 3.10
pip install -r requirements.txt

# 按序运行核心分析
python code/stage3_utils.py
python code/stage3_step1_axes.py
python code/stage3_step2_manifold.py
python code/stage3_step3_clustering.py
python code/phase4_unified_attribution.py
```

> 特征提取阶段依赖：`torch`、`torchvision`、`transformers`、`sentence-transformers`。

---

## 数据来源与合规声明

- 神经影像数据来自 **THINGS-fMRI**（Hebart et al., 2023, *eLife*）。
- 仓库**不包含**受版权保护的原始自然刺激图像（`.jpg`）及体积过大的单被试原始体素时间序列文件；仅提供脱敏派生特征、残差矩阵、统计结果与复现代码。
- 使用时请遵循 THINGS 数据库原始许可协议。

## 引用

如使用本仓库代码或派生结果，请同时引用 THINGS-fMRI 原始文献及本项目：

```bibtex
@article{hebart2023things,
  title={THINGS-data, a multimodal collection of large-scale datasets for investigating object representations in human brain and behavior},
  author={Hebart, Martin N and others},
  journal={eLife},
  year={2023}
}
```
