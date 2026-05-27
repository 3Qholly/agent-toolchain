# 🦌 DeerFlow 通信领域 AI Agent 技能工具链

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![DeerFlow](https://img.shields.io/badge/DeerFlow-2.0-green.svg)](https://github.com/bytedance/deer-flow)

> **面向无线通信研究的 AI Agent 驱动工具链** —— 让非 AI 背景的通信研究者也能通过自然语言驱动 Agent 完成技术分析、仿真验证和论文输出。

---

## 📋 项目背景

本项目是旨在为开源 [DeerFlow](https://github.com/bytedance/deer-flow) 超级智能体框架贡献一套面向**无线通信领域**的专业技能包。

通过构建多个 AI Agent 驱动的子技能，通信研究者可以用自然语言完成：
- 📄 **学术论文审阅** — 自动化审稿意见生成与论文质量评估
- 📊 **图表可视化** — 仿真数据自动转换为发表级图表
- 📈 **数据分析** — WSN 传感器数据智能分析与异常检测
- 📝 **代码文档化** — MATLAB/Python 仿真代码自动生成文档
- 🔬 **深度研究** — 多源文献综述与技术路线对比分析

> **核心成果：** 利用 AI Agent 框架将通信领域的研究效率提升 3-5 倍，产出了一篇面向 IEEE Wireless Communications Letters 的鲁棒定位算法论文，并完成配套的 18 分钟专业汇报 PPT。

---

## 🏗️ 技能架构

```
┌────────────────────────────────────────────┐
│        DeerFlow Super Agent (Orchestrator) │
├────────────────────────────────────────────┤
│  ┌──────────┐  ┌──────────┐  ┌──────────┐ │
│  │ 论文审阅  │  │ 图表可视化 │  │ 数据分析  │ │
│  │  Skill   │  │  Skill   │  │  Skill   │ │
│  └──────────┘  └──────────┘  └──────────┘ │
│  ┌──────────┐  ┌──────────┐               │
│  │ 代码文档化 │  │ 深度研究  │               │
│  │  Skill   │  │  Skill   │               │
│  └──────────┘  └──────────┘               │
├────────────────────────────────────────────┤
│  LLM Backends (Claude / Gemini / GPT-4)   │
└────────────────────────────────────────────┘
```

---

## 🚀 快速开始

### 安装

```bash
# 克隆仓库
git clone https://github.com/3Qholly/agent-toolchain/tree/qt-desktop-sync.git
cd agent-toolchain

# 安装依赖
pip install -r requirements.txt

# 安装技能包
pip install -e .
```

### 基础使用

```python
from deerflow_skills import SkillRegistry

# 加载技能
registry = SkillRegistry()

# 学术论文审阅
review = registry.load("academic_paper_review")
result = review.run(paper_path="my_paper.pdf", review_format="IEEE")

# WSN 数据可视化
chart = registry.load("chart_visualization")
chart.run(data="simulation_results.mat", chart_type="localization_error")

# 代码文档化
docs = registry.load("code_documentation")
docs.run(source_dir="./matlab_src/", output_format="markdown")
```

---

## 📦 技能详细说明

### 1. 📄 学术论文审阅 (`academic_paper_review`)

模拟 IEEE 审稿流程，自动生成结构化审稿意见。

| 功能 | 描述 |
|------|------|
| 技术深度检查 | 评估算法创新性、数学推导正确性 |
| 实验完整性 | 验证仿真设置、对比基线、结果显著性 |
| 文献覆盖 | 检查参考文献完整度和时效性 |
| 格式合规 | IEEE/ACM/Springer 模板合规性检查 |

### 2. 📊 图表可视化 (`chart_visualization`)

将仿真数据转换为发表级图表（支持 MATLAB .mat、Python .npy、CSV 等格式）。

| 图表类型 | 适用场景 |
|----------|----------|
| CDF 曲线 | 定位误差累积分布 |
| 热力图 | 传感器网络覆盖分析 |
| RMSE vs SNR | 算法性能对比 |
| 箱线图 | 多次实验统计分布 |

### 3. 📈 数据分析 (`data_analysis`)

WSN 传感器数据的智能预处理与统计分析。

| 功能 | 描述 |
|------|------|
| 异常值检测 | 基于 IQR / Z-score 的传感器异常检测 |
| 缺失值处理 | 插值、回归预测等多种策略 |
| 统计摘要 | 自动生成 LaTeX 格式统计表 |
| 相关性分析 | 传感器节点间信号相关性矩阵 |

### 4. 📝 代码文档化 (`code_documentation`)

为 MATLAB/Python 仿真代码自动生成结构化文档。

| 输出格式 | 描述 |
|----------|------|
| Markdown | 函数签名 + 参数说明 + 使用示例 |
| LaTeX | 可嵌入论文附录的伪代码 |
| HTML | 交互式 API 文档 |

### 5. 🔬 深度研究 (`deep_research`)

多源文献综述与技术路线对比。

| 功能 | 描述 |
|------|------|
| 文献检索 | 跨 arXiv、IEEE Xplore、Google Scholar |
| 趋势分析 | 领域技术演进路线图 |
| 对比矩阵 | 多算法性能/复杂度对比 |
| 空白识别 | 研究空白与创新机会识别 |

---

## 🎯 实际应用案例：WSN 鲁棒定位算法研究

本项目在真实研究场景中得到验证：

```
研究流程：
  deep_research ──→ 文献综述 (87篇文献, 自动分类)
        ↓
  data_analysis ──→ 仿真数据预处理 (RSS + TOA 混合数据)
        ↓
  chart_visualization ──→ 生成 12 组对比图表
        ↓
  academic_paper_review ──→ 3 轮自审 + 修改建议
        ↓
  code_documentation ──→ MATLAB 代码自动文档化
        ↓
  ✅ 产出：IEEE WCL 投稿论文 + 18 分钟 PPT
```

**效率提升：** 传统方式需 6-8 周完成的工作，缩短至 2 周。

---

## 🤝 贡献指南

我们欢迎通信领域研究者贡献新技能或改进现有技能！

请参阅 [CONTRIBUTING.md](./CONTRIBUTING.md) 了解详细贡献流程。

---

## 📄 许可证

本项目采用 [MIT License](./LICENSE)。

---

## 🙏 致谢

- [DeerFlow](https://github.com/bytedance/deer-flow) — 开源超级智能体框架


---

*Made with ❤️ for the wireless communication research community*
