"""Generate a Word document introducing the DeerFlow project architecture by module."""

from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml

doc = Document()

# ── Page margins ──
for section in doc.sections:
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.18)
    section.right_margin = Cm(3.18)

# ── Style helpers ──
style = doc.styles['Normal']
style.font.name = '微软雅黑'
style.font.size = Pt(11)
style.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

def set_cell_shading(cell, color):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)

def add_styled_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'
    # Header row
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(10)
                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_shading(cell, "2E75B6")
    # Data rows
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = table.rows[ri + 1].cells[ci]
            cell.text = str(val)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(10)
            if ri % 2 == 1:
                set_cell_shading(cell, "D6E4F0")
    if col_widths:
        for ri, row_obj in enumerate(table.rows):
            for ci, w in enumerate(col_widths):
                row_obj.cells[ci].width = Cm(w)
    return table

# ═══════════════════════════════════════════════════
# Title
# ═══════════════════════════════════════════════════
title = doc.add_heading('DeerFlow Communication Skills Toolchain', level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
for run in title.runs:
    run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run('项目架构与模块介绍')
run.font.size = Pt(16)
run.font.color.rgb = RGBColor(0x59, 0x56, 0x59)
run.bold = True

doc.add_paragraph()  # spacer

# ═══════════════════════════════════════════════════
# 1. Project Overview
# ═══════════════════════════════════════════════════
doc.add_heading('一、项目概览', level=1)

doc.add_paragraph(
    'DeerFlow Communication Skills Toolchain 是一个面向无线通信研究人员的 Python AI Agent 技能工具链。'
    '它采用插件式架构，提供 5 个专业技能模块（论文审稿、图表可视化、数据分析、代码文档生成、深度文献调研），'
    '通过命令行（CLI）、交互式智能体（Agent）和 Flask Web 界面三种方式访问。'
)
doc.add_paragraph(
    '项目领域为无线传感器网络（WSN）鲁棒定位研究，已通过生成一篇目标 IEEE Wireless Communications Letters 的论文进行验证。'
)

add_styled_table(doc,
    ['属性', '值'],
    [
        ['包名', 'deerflow-comm-skills'],
        ['版本', 'v0.1.0'],
        ['作者', 'LI RUI AN'],
        ['许可证', 'MIT (2026)'],
        ['Python 版本', '>= 3.9（已测试 3.10 / 3.11 / 3.12）'],
    ],
    col_widths=[4, 10],
)

# ═══════════════════════════════════════════════════
# 2. Directory Layout
# ═══════════════════════════════════════════════════
doc.add_heading('二、顶层目录结构', level=1)

add_styled_table(doc,
    ['路径', '类型', '说明'],
    [
        ['src/deerflow_skills/', '目录', 'Python 主包（全部源代码）'],
        ['examples/', '目录', '独立演示脚本（WSN 定位 Monte Carlo 演示）'],
        ['tests/', '目录', '单元测试（当前为空）'],
        ['docs/', '目录', '中文使用文档'],
        ['charts/', '目录', '生成的图表输出（CDF pdf/png）'],
        ['.github/workflows/', '目录', 'CI/CD 流水线（test.yml）'],
        ['setup.py', '文件', '包构建与安装配置'],
        ['requirements.txt', '文件', '依赖列表'],
        ['README.md', '文件', '项目说明文档（中文）'],
        ['start_web.bat', '文件', 'Windows 启动 Web UI 的批处理脚本'],
    ],
    col_widths=[4.5, 2, 8],
)

# ═══════════════════════════════════════════════════
# 3. Architecture Diagram (text)
# ═══════════════════════════════════════════════════
doc.add_heading('三、整体架构', level=1)

doc.add_paragraph(
    '项目采用经典的分层插件架构，自上而下分为三个层次：接口层、框架层和技能层。'
    '下图展示了模块间的调用关系：'
)

arch_text = (
    '┌─────────────────────────────────────────────────────────────┐\n'
    '│                    接口层 (Interface Layer)                  │\n'
    '│   cli.py (Click CLI)  │  agent.py (NLU Agent)  │  Web UI   │\n'
    '└───────────────────────────────┬─────────────────────────────┘\n'
    '                                │ 调用\n'
    '┌───────────────────────────────▼─────────────────────────────┐\n'
    '│                    框架层 (Framework Layer)                  │\n'
    '│          registry.py (SkillRegistry + SkillBase)             │\n'
    '│          schemas.py  (数据模型、枚举、领域数据类)              │\n'
    '└───────────────────────────────┬─────────────────────────────┘\n'
    '                                │ 注册 & 导入\n'
    '┌───────────────────────────────▼─────────────────────────────┐\n'
    '│                    技能层 (Skill Layer)                      │\n'
    '│  academic_   │  chart_      │  data_     │  code_    │ deep_ │\n'
    '│  paper_review│  visualization│  analysis  │  docs     │research│\n'
    '└─────────────────────────────────────────────────────────────┘\n'
)
p = doc.add_paragraph()
run = p.add_run(arch_text)
run.font.name = 'Consolas'
run.font.size = Pt(8)

doc.add_paragraph(
    '核心设计原则：所有技能模块继承 SkillBase 抽象基类，通过 SkillRegistry 统一注册和调度。'
    '技能之间互不依赖，仅依赖框架层提供的数据模型和服务。'
)

# ═══════════════════════════════════════════════════
# 4. Core Framework
# ═══════════════════════════════════════════════════
doc.add_heading('四、框架核心模块详解', level=1)

# 4.1 schemas.py
doc.add_heading('4.1 schemas.py — 数据模型与枚举', level=2)
doc.add_paragraph(
    '该文件定义了整个项目的数据基础，所有模块都依赖于此。'
    '包含枚举类型、配置类、结果类和领域数据类。'
)

add_styled_table(doc,
    ['类名', '类型', '说明'],
    [
        ['SkillStatus', '枚举', 'PENDING / RUNNING / COMPLETED / FAILED'],
        ['ReviewStandard', '枚举', 'IEEE / ACM / SPRINGER / GENERAL'],
        ['ChartType', '枚举', 'CDF / RMSE_SNR / HEATMAP / BOXPLOT / BAR / LINE / SCATTER'],
        ['OutputFormat', '枚举', 'MARKDOWN / LATEX / HTML / RST'],
        ['DataFormat', '枚举', '.mat / .npy / .csv / .json / .npz'],
        ['SkillConfig', '数据类', '技能配置：skill_name, input_path, output_path, params, model, timeout'],
        ['SkillResult', '数据类', '技能结果：success, output_path, summary, metrics, errors, artifacts'],
        ['PaperReviewResult', '领域类', '论文审稿结果：四维评分 + 优缺点 + 建议'],
        ['DataAnalysisReport', '领域类', '数据分析报告：样本数、缺失率、异常值、相关矩阵等'],
        ['ResearchReport', '领域类', '研究报告：论文数、关键发现、趋势、差距、方向'],
    ],
    col_widths=[3.5, 2, 9],
)

# 4.2 registry.py
doc.add_heading('4.2 registry.py — 插件注册中心', level=2)
doc.add_paragraph('该文件定义了插件系统的契约，包含两个核心类：')

p = doc.add_paragraph()
r = p.add_run('SkillBase（抽象基类）')
r.bold = True
doc.add_paragraph(
    '所有技能模块必须继承此类。定义了 name、description、version、supported_formats、requires_llm 等属性，'
    '以及抽象方法 execute(config) -> SkillResult。提供 validate_input() 方法检查文件存在性和格式。'
)
p = doc.add_paragraph()
r = p.add_run('SkillRegistry（注册中心）')
r.bold = True
doc.add_paragraph(
    '单例模式的注册中心。构造时通过 importlib 动态导入并注册 5 个内置技能。'
    '提供 register()、load()、list_skills() 和 run() 等方法。'
    '新技能只需继承 SkillBase 并实现 execute 方法，即可被自动发现和调用。'
)

# 4.3 agent.py
doc.add_heading('4.3 agent.py — 智能体与自然语言理解', level=2)

p = doc.add_paragraph()
r = p.add_run('IntentParser（意图解析器）')
r.bold = True
doc.add_paragraph(
    '基于正则表达式和关键词的 NLU 模块，将用户的中英文自然语言映射到技能名称。'
    '包含关键词-技能映射表，可从自由文本中提取文件路径、图表类型和审稿标准。'
)

p = doc.add_paragraph()
r = p.add_run('Agent（交互式智能体）')
r.bold = True
doc.add_paragraph(
    '基于 Rich 库的交互式 REPL 循环。解析用户意图 → 展示执行计划 → 确认 → 执行技能 → 展示结果。'
)

# 4.4 cli.py
doc.add_heading('4.4 cli.py — 命令行接口', level=2)
doc.add_paragraph('基于 Click 框架，注册了 6 个命令行入口：')

add_styled_table(doc,
    ['命令', '功能'],
    [
        ['deerflow-review', '论文审稿（PDF/LaTeX/Markdown）'],
        ['deerflow-viz', '从数据文件生成图表'],
        ['deerflow-docs', '生成代码文档'],
        ['deerflow-research', '深度文献调研'],
        ['deerflow-agent', '启动交互式智能体'],
        ['deerflow-web', '启动 Web UI 服务器'],
    ],
    col_widths=[4, 10],
)

# ═══════════════════════════════════════════════════
# 5. Skill Modules
# ═══════════════════════════════════════════════════
doc.add_heading('五、五大技能模块详解', level=1)

# 5.1 Paper Review
doc.add_heading('5.1 学术论文审稿 (Academic Paper Review)', level=2)

add_styled_table(doc,
    ['属性', '值'],
    [
        ['类名', 'AcademicPaperReviewSkill (v1.0.0)'],
        ['目录', 'src/deerflow_skills/academic_paper_review/'],
        ['输入格式', '.pdf, .tex, .md, .txt'],
        ['是否需要 LLM', '是（当前为规则模拟）'],
    ],
    col_widths=[3.5, 10],
)

doc.add_paragraph('功能说明：', style='List Bullet')
doc.add_paragraph('模拟 IEEE/ACM 同行评审流程，从四个维度对论文进行加权评分：', style='List Bullet 2')
doc.add_paragraph('技术深度 (Technical Depth) — 权重 30%', style='List Bullet 2')
doc.add_paragraph('实验质量 (Experimental Quality) — 权重 25%', style='List Bullet 2')
doc.add_paragraph('写作清晰度 (Clarity) — 权重 20%', style='List Bullet 2')
doc.add_paragraph('创新性 (Novelty) — 权重 25%', style='List Bullet 2')
doc.add_paragraph(
    '采用关键词启发式方法：正向关键词（如 "convex optimization", "Cramer-Rao", "NLOS mitigation"）加分，'
    '关注关键词（如 "assume", "ignoring"）减分。最终生成结构化 Markdown 审稿报告，'
    '给出 Accept / Minor Revision / Major Revision / Reject 建议。'
)

# 5.2 Chart Visualization
doc.add_heading('5.2 图表可视化 (Chart Visualization)', level=2)

add_styled_table(doc,
    ['属性', '值'],
    [
        ['类名', 'ChartVisualizationSkill (v1.0.0)'],
        ['目录', 'src/deerflow_skills/chart_visualization/'],
        ['输入格式', '.mat, .npy, .csv, .json, .npz'],
        ['是否需要 LLM', '否'],
    ],
    col_widths=[3.5, 10],
)

doc.add_paragraph('功能说明：', style='List Bullet')
doc.add_paragraph('生成符合 IEEE 出版标准的研究图表，支持 7 种图表类型：', style='List Bullet 2')

add_styled_table(doc,
    ['图表类型', '典型用途'],
    [
        ['CDF', '定位误差累积分布'],
        ['RMSE vs SNR', '信噪比下的定位精度曲线'],
        ['Heatmap', '空间覆盖热力图'],
        ['Boxplot', '多算法误差分布对比'],
        ['Bar', '算法性能柱状图'],
        ['Line', '趋势曲线'],
        ['Scatter', '散点图'],
    ],
    col_widths=[3.5, 10],
)

doc.add_paragraph(
    '应用 IEEE 样式：Times New Roman 字体、9pt 基准、300 DPI。'
    '若无输入文件，自动生成 WSN 演示数据（对数正态分布、路径损耗 RMSE 曲线等）。'
    '同时输出 PNG 和 PDF 两种格式。'
)

# 5.3 Data Analysis
doc.add_heading('5.3 数据分析 (Data Analysis)', level=2)

add_styled_table(doc,
    ['属性', '值'],
    [
        ['类名', 'DataAnalysisSkill (v1.0.0)'],
        ['目录', 'src/deerflow_skills/data_analysis/'],
        ['输入格式', '.mat, .csv, .json, .npy, .npz'],
        ['是否需要 LLM', '否'],
    ],
    col_widths=[3.5, 10],
)

doc.add_paragraph('功能说明：', style='List Bullet')
doc.add_paragraph('对 WSN 传感器数据进行智能分析，主要流程：', style='List Bullet 2')
doc.add_paragraph('数据加载：从文件读取，或生成 8 锚点 × 500 样本的演示 RSS 数据（含注入异常值和缺失值）', style='List Bullet 2')
doc.add_paragraph('异常检测：IQR 法或 Z-score 法', style='List Bullet 2')
doc.add_paragraph('缺失值处理：插值、均值、中位数或删除', style='List Bullet 2')
doc.add_paragraph('描述统计：每个锚点的 mean, std, min, max, Q25, Q50, Q75', style='List Bullet 2')
doc.add_paragraph('相关分析：锚点间的 Pearson 相关矩阵', style='List Bullet 2')
doc.add_paragraph('报告生成：输出包含数据概览、统计表、相关矩阵、异常分析和建议的 Markdown 报告', style='List Bullet 2')

# 5.4 Code Documentation
doc.add_heading('5.4 代码文档生成 (Code Documentation)', level=2)

add_styled_table(doc,
    ['属性', '值'],
    [
        ['类名', 'CodeDocumentationSkill (v1.0.0)'],
        ['目录', 'src/deerflow_skills/code_documentation/'],
        ['输入格式', '.py, .m, .ipynb'],
        ['是否需要 LLM', '是（当前为规则模拟）'],
    ],
    col_widths=[3.5, 10],
)

doc.add_paragraph('功能说明：', style='List Bullet')
doc.add_paragraph('从 Python/MATLAB 源代码自动生成结构化文档：', style='List Bullet 2')
doc.add_paragraph('使用 Python ast 模块解析源文件，提取函数（名称、参数、文档字符串、装饰器、行号）、类（名称、基类、方法、文档字符串）和导入', style='List Bullet 2')
doc.add_paragraph('对于无法解析的文件，生成包含领域特定函数名的合成文档（如 robust_wls_localization, compute_crlb, sdp_relaxation）', style='List Bullet 2')
doc.add_paragraph('区分科学计算库和标准库依赖', style='List Bullet 2')
doc.add_paragraph('输出包含模块结构、依赖、类、函数和使用示例的 Markdown 文档', style='List Bullet 2')

# 5.5 Deep Research
doc.add_heading('5.5 深度文献调研 (Deep Research)', level=2)

add_styled_table(doc,
    ['属性', '值'],
    [
        ['类名', 'DeepResearchSkill (v1.0.0)'],
        ['目录', 'src/deerflow_skills/deep_research/'],
        ['输入格式', '.json, .yaml, .yml'],
        ['是否需要 LLM', '是（当前为规则模拟）'],
    ],
    col_widths=[3.5, 10],
)

doc.add_paragraph('功能说明：', style='List Bullet')
doc.add_paragraph('自动化文献综述与技术趋势分析：', style='List Bullet 2')
doc.add_paragraph('内含研究主题分类体系：WSN 定位、MIMO 通信、AI+无线通信', style='List Bullet 2')
doc.add_paragraph('通过关键词匹配从用户查询中识别主题', style='List Bullet 2')
doc.add_paragraph('引用分析：总引用数、H-index、引用趋势', style='List Bullet 2')
doc.add_paragraph('技术趋势分析：增长率与置信度', style='List Bullet 2')
doc.add_paragraph('研究差距识别：计算效率、动态环境、多模态融合、恶意攻击检测、非高斯噪声', style='List Bullet 2')
doc.add_paragraph('输出综合 Markdown 报告：文献表、引用分析、趋势、差距、路线图建议、期刊推荐', style='List Bullet 2')

# ═══════════════════════════════════════════════════
# 6. Web Application
# ═══════════════════════════════════════════════════
doc.add_heading('六、Web 应用层', level=1)

doc.add_paragraph(
    '基于 Flask 的 Web 界面（src/deerflow_skills/web/），提供 6 个标签页的单页应用：'
    'Agent（聊天界面）、Review、Chart、Analysis、Docs、Research。'
)

add_styled_table(doc,
    ['API 端点', '方法', '功能'],
    [
        ['/', 'GET', '返回 SPA 页面'],
        ['/api/skills', 'GET', '列出可用技能'],
        ['/api/review', 'POST', '上传论文文件，执行审稿'],
        ['/api/chart', 'POST', '生成图表（可选文件上传）'],
        ['/api/analysis', 'POST', '执行数据分析'],
        ['/api/docs', 'POST', '生成代码文档'],
        ['/api/research', 'POST', '深度文献调研'],
        ['/api/agent', 'POST', '自然语言智能体端点'],
    ],
    col_widths=[3, 2, 9],
)

doc.add_paragraph(
    '前端使用 marked.js 渲染 Markdown，支持文件拖拽上传。'
    'Flask 应用上传限制为 50MB，生成的产物通过 /uploads/<filename> 提供下载。'
)

# ═══════════════════════════════════════════════════
# 7. Dependencies
# ═══════════════════════════════════════════════════
doc.add_heading('七、核心依赖', level=1)

add_styled_table(doc,
    ['依赖', '版本', '用途'],
    [
        ['numpy', '>=1.24.0', '数组运算、仿真数据'],
        ['scipy', '>=1.10.0', '.mat 文件加载、科学计算'],
        ['matplotlib', '>=3.7.0', '图表生成'],
        ['pandas', '>=2.0.0', 'CSV 数据加载'],
        ['rich', '>=13.0.0', '终端 UI、进度条、表格'],
        ['click', '>=8.0.0', 'CLI 框架'],
        ['flask', '>=3.0.0', 'Web 应用'],
        ['PyYAML', '>=6.0', 'YAML 解析'],
        ['jinja2', '>=3.1.0', '模板渲染'],
    ],
    col_widths=[3, 2.5, 9],
)

doc.add_paragraph('可选扩展：')
doc.add_paragraph('langgraph >= 0.2.0 + langchain >= 0.3.0 — DeerFlow 框架集成', style='List Bullet')
doc.add_paragraph('plotly >= 5.14.0 + seaborn >= 0.12.0 — 高级可视化', style='List Bullet')

# ═══════════════════════════════════════════════════
# 8. Entry Points
# ═══════════════════════════════════════════════════
doc.add_heading('八、入口与启动方式', level=1)

doc.add_paragraph('项目提供多种启动方式：')
doc.add_paragraph('pip install -e . 安装后，通过 6 个 CLI 命令直接使用', style='List Bullet')
doc.add_paragraph('python -m deerflow_skills.web.app 启动 Web 服务（端口 5000）', style='List Bullet')
doc.add_paragraph('start_web.bat Windows 一键启动批处理', style='List Bullet')
doc.add_paragraph('python examples/wsn_localization_demo.py 运行 WSN 定位 Monte Carlo 演示', style='List Bullet')

# ═══════════════════════════════════════════════════
# 9. CI/CD
# ═══════════════════════════════════════════════════
doc.add_heading('九、CI/CD 流水线', level=1)

doc.add_paragraph('GitHub Actions 工作流（.github/workflows/test.yml）：')
doc.add_paragraph('测试矩阵：Python 3.10 / 3.11 / 3.12', style='List Bullet')
doc.add_paragraph('代码检查：ruff lint + mypy 类型检查', style='List Bullet')
doc.add_paragraph('冒烟测试：WSN 演示脚本执行验证', style='List Bullet')
doc.add_paragraph('发布：标签推送时自动发布到 PyPI', style='List Bullet')

# ═══════════════════════════════════════════════════
# 10. Module Relationship Summary
# ═══════════════════════════════════════════════════
doc.add_heading('十、模块关系总结', level=1)

doc.add_paragraph(
    '整个项目的模块关系可以概括为：'
)
doc.add_paragraph(
    '1. schemas.py 是基础 —— 所有模块依赖其定义的数据模型和枚举。'
)
doc.add_paragraph(
    '2. registry.py 定义插件契约 —— SkillBase 是所有技能的抽象父类，SkillRegistry 通过 importlib 动态注册技能。'
)
doc.add_paragraph(
    '3. 五大技能模块相互独立 —— 各自继承 SkillBase，仅依赖框架层，不互相调用。'
)
doc.add_paragraph(
    '4. 接口层（CLI / Agent / Web）统一通过 SkillRegistry 调度技能 —— Agent 额外提供自然语言意图解析。'
)
doc.add_paragraph(
    '5. Web 层将所有功能整合为 SPA —— 使用 IntentParser 处理聊天端点，产物通过 Flask 静态文件服务。'
)

# ── Save ──
output_path = r'E:\harness\文件\agent-toolchain\DeerFlow项目架构介绍.docx'
doc.save(output_path)
print(f'Document saved to: {output_path}')
