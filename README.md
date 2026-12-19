# 曲面互容触摸布线（Surface-Conforming Capacitive Routing）

复现 *Retrofitting Existing 3D Objects with Surface-Conforming Capacitive Sensing*
（Ilic et al., ACM SIGGRAPH 2026, arXiv:2607.16739）的**布线部分**：给一个 3D 模型，
自动生成贴合曲面的 Tx/Rx 两条电极走线、交叉点上的焊盘、可送刻字机切割的 2D 展开图，
以及用于定位的外扩定位壳。

论文未公开代码，这里是按论文第 5–7 节重写的独立实现。

---

## 1. 目录结构

```
cap_sensing/
├── core/                    核心算法（纯 numpy/scipy）
│   ├── config.py            全部可调参数（唯一参数入口）
│   ├── mesh.py              网格容器：面框架、邻接、测地距离、补洞、清理
│   ├── field.py             trivial connection、平行移动、曲线追踪、调和场、禁布区
│   ├── layout.py            曲线族、求交、选线、焊盘 ILP
│   ├── fabricate.py         等距展开、轮廓、排版、SVG、预览
│   ├── unwrap.py            管道参数化（中心线、θ–弧长映射）
│   ├── region.py            「弯曲凸侧」感测区域
│   ├── viewer3d.py          软件光栅渲染器
│   └── prepare_mesh.py      任意 CAD/扫描网格 → 可布线曲面
├── scripts/                 命令行入口
│   ├── run_all.py           build / optimise / export 三阶段
│   ├── make_views.py        四视角标注图
│   ├── make_viewer.py       3D 浏览器 viewer.html
│   ├── make_picker.py       手动选线界面 picker.html
│   ├── make_unwrap.py       展开参考图
│   └── make_shell.py        外扩定位壳（STL）
├── legacy/                  早期路线，保留备查（不参与运行）
├── data/fr3_link5.npz       示例网格（FR3 下臂，16.9k 顶点）
├── outputs/                 最终交付
│   ├── stencils_1..3.svg    切割文件（1:1 mm）
│   ├── stencils_*_preview.png
│   ├── viewer.html / picker.html
│   ├── shell.stl / shell_preview.png
│   ├── label_{front,back,left,right}.png
│   ├── views_4up_clean.png
│   ├── unwrap_map.svg/.png
│   ├── pad_positions.csv
│   ├── metrics.json
│   └── archive/             迭代过程中的旧图（可删）
└── three.min.js             内联进 HTML 的 three.js
```

---

## 2. 用法

```bash
pip install -r requirements.txt

python scripts/run_all.py build      # 网格分析 + connection + 候选曲线   (~45 s)
python scripts/run_all.py optimise   # 求交 + 选线 + 焊盘                (~40 s)
python scripts/run_all.py export     # 展开 + SVG + 预览 + metrics       (~60 s)

python scripts/make_views.py         # 四视角标注图
python scripts/make_viewer.py        # viewer.html（3D 交互）
python scripts/make_picker.py        # picker.html（手动选线）
python scripts/make_shell.py         # 外扩定位壳 STL
python scripts/make_unwrap.py        # 展开参考图
```

用自己的模型：

```bash
python core/prepare_mesh.py my_part.stl -o data/my_part.npz --pitch 3 --smooth 60
```

---

## 3. 参数

全部在 `core/config.py` 的 `CFG` 里，主要几项：

| 参数 | 含义 | 当前值 |
|---|---|---|
| `max_drive` / `max_sense` | Tx / Rx 通道数 | 14 / 14 |
| `manual_tx` / `manual_rx` | 手选的候选线索引 | 13 / 15 条 |
| `method` | 选线方式 `manual`/`outer`/`even`/`biased`/`ilp` | `manual` |
| `wiring_margin` | 基座走线走廊 | 70 mm（50 走线 + 20 隔离） |
| `bottom_exclude` | 底部球头禁布高度 | 80 mm |
| `mounting_expand` | 安装面外扩 | 30 mm |
| `helix_deg` | Rx 螺旋缠绕角 | 30° |
| `pad_offset` | 焊盘沿自身走线偏移 | 6 mm |
| `pad_d_min` | 焊盘最小间距 | 12 mm |
| `trace_w` / `pad_r` / `end_pad_r` / `landmark_r` | 线宽 / 电极盘 / 焊线盘 / 标记 | 2.5 / 3.0 / 3.0 / 1.0 mm |
| `lead_mm_tx` / `lead_mm_rx` | 焊线引线长度 | 30 / 45 mm |
| `sheet_w/h`, `sheet_gap` | 切割盘 290×290，件间距 4 mm | — |

---

## 4. 算法

1. **网格预处理**：CAD 装配体 → 体素化 → Marching Cubes → 平滑 → 简化，得到闭合亏格 0 曲面。
2. **基座/极点**：按法向生长出基座（非感测区），取测地最远点为极点。
3. **离散 trivial connection**（Crane 2010）：基座/极点各放一个 index-1 奇异点，
   解 `min‖θ‖² s.t. Aθ = 2πk − D`，并用「绕顶点平行移动一周 = 2πk」自检
   （残差 4×10⁻⁷ rad）。
4. **Tx 经线**：沿该连接场从调和等值线布种子积分到极点（互不相交，C1 自然满足）。
5. **Rx 螺旋**：调和场梯度 + 绕圈分量合成螺旋场，从同一等值线出发，绕行上升。
6. **选线**：`manual` 模式直接用 `manual_tx/rx` 索引；另有 `outer`（凸侧）、`even`、
   `biased`、`ilp` 备选。
7. **焊盘**：最大独立集 ILP（HiGHS），间距 ≥ 12 mm；并把引线整段、自由端、
   焊线盘都作为障碍点，避免任何重叠。
8. **展开**：沿面法向展开（弧长+转角 developing），长度严格保持。
9. **出图**：2.5 mm 线宽 + 电极盘（偏移 6 mm）+ 焊线盘 + 引线，
   多边形嵌套排版到 290×290 盘中。
10. **定位壳**：把感测区域外扩 2 mm 做成 1 mm 厚实体，用圆柱布尔切出 71 个正对法向的通孔。

---

## 5. 当前结果（FR3 下臂 link5，310 mm）

| 指标 | 数值 |
|---|---|
| 走线 | 13 Tx + 15 Rx |
| 交点 | 119 |
| 焊盘 | 71（≥ 10.3 mm 间距，且离引线 ≥ 13.7 mm、离自由端 ≥ 12.8 mm） |
| 覆盖 | 中位数 9.8 mm |
| 切割盘 | 3 张 290×290（15 / 16 / 17 件） |
| 定位壳 | 71 孔，Ø7.2，孔轴沿法向 |

---

## 6. 与论文的差异

| 环节 | 论文 | 本实现 |
|---|---|---|
| trivial connection | Crane 2010 | 一致（含 holonomy 自检） |
| Tx | 从最远点种子沿场积分 | 一致（种子放调和等值线） |
| Rx | 第二套 connection，基座两个奇异点 | 调和场螺旋线（实测前者力线缩在基座附近） |
| 选线 | Gurobi 两阶段 ILP | 手选索引 / 随机搜索评分（ILP 备选） |
| 焊盘 | ILP 最大独立集 | 一致（HiGHS），并增加引线/端头避让 |
| 展开 | 三角形条带展开 | 一致 |
| 禁布区 | 仅基座 | 基座 + 走线走廊 + 安装面 + 底部球头 |
| 扫描/投影/采集 | SAM3D + Kinect + 投影 + FT5316DME | 未实现（硬件侧） |

---

## 7. 性能

纯 CPU。示例（16.9k 顶点 / 33.9k 面）：build ~45 s，optimise ~40 s，export ~60 s，
峰值内存 < 1 GB；`make_shell.py` 的布尔运算 ~60 s。普通笔记本足够，无需服务器。

---

## 8. 限制

1. 假设亏格 0；贯穿孔需更多奇异点。
2. 14 条经线绕一圈固定 26°，鼓包最宽处弧长间隔 ≈ 32 mm，是通道数的几何极限。
3. Rx 为螺旋线，纵向疏密不完全均匀（等距环线方案在 `legacy/` 与 `layout.ring_family`）。
4. 不建模电学（走线长度、寄生电容、屏蔽）。
5. 定位壳外轮廓随网格三角面边界，有细锯齿；可进一步用等值面裁切平滑。

---

## 9. 引用与署名

本仓库是对以下论文第 5–7 节（几何建模 + 布线优化 + 展开出图）的**独立重实现**，
论文作者未发布代码，本仓库与原作者无关：

> Andela Ilic, Junpeng Gao, Zhipeng Li, Yijing Jiang, Rachel Schuchert, Manuel Meier,
> Philipp Herholz, Christian Holz.
> *Retrofitting Existing 3D Objects with Surface-Conforming Capacitive Sensing.*
> ACM SIGGRAPH 2026. arXiv:2607.16739 · DOI 10.1145/3799902.3811213

示例网格 `data/fr3_link5.npz` 由 Franka Robotics 公开的 `franka_description`
模型（`fr3` 的 link5）重网格化而来，版权归 Franka Robotics GmbH。

几何方法参考：Keenan Crane, Mathieu Desbrun, Peter Schröder.
*Trivial Connections on Discrete Surfaces.* SGP 2010.

---

## 10. 许可

本仓库代码以 [MIT License](LICENSE) 发布。
`data/fr3_link5.npz` 派生自 Franka Robotics 的 `franka_description`（版权归 Franka Robotics GmbH），
不在 MIT 许可范围内，仅供演示使用。
