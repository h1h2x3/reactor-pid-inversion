# -*- coding: utf-8 -*-
"""生成自包含、带交互按钮可展开细节的 HTML 报告（内嵌 Base64 图片与完整数据表）。"""
import base64
import html
import json
import os
import pandas as pd

ROOT = r'e:\OneDrive\文档\2024年files\华能项目\年度进展\2026\data'
CLAUDE = os.path.join(ROOT, 'reactor-pid-inversion', 'Claude')
RES = os.path.join(CLAUDE, 'results')
PHOTO_DIR = r'C:\Users\Huhaixiang\.gemini\antigravity\brain\ed0c6ae9-8660-4001-9d64-ea5108a7c176\scratch\my-code1\Data before october 28'


def b64_img(path):
    ext = os.path.splitext(path)[1].lower().lstrip('.')
    mime = 'image/jpeg' if ext in ('jpg', 'jpeg') else 'image/png'
    with open(path, 'rb') as f:
        return f'data:{mime};base64,' + base64.b64encode(f.read()).decode('ascii')


with open(os.path.join(RES, 'fitted_params.json'), encoding='utf-8') as f:
    fp = json.load(f)
with open(os.path.join(RES, 'inverse_regression.json'), encoding='utf-8') as f:
    inv = json.load(f)

metrics_df = pd.read_csv(os.path.join(RES, 'metrics.csv'))
heatup_df = pd.read_csv(os.path.join(RES, 'holdout_heatup_events.csv'))
lofo_df = pd.read_csv(os.path.join(RES, 'lofo_metrics.csv'))
rec_df = pd.read_csv(os.path.join(RES, 'recommended_pid_table.csv'))
grid_df = pd.read_csv(os.path.join(RES, 'tuning_grid_top.csv'))

imgs = {
    'pA': b64_img(os.path.join(PHOTO_DIR, '3598.jpg')),
    'pB': b64_img(os.path.join(PHOTO_DIR, '3594.jpg')),
    'holdout_A': b64_img(os.path.join(RES, 'holdout_A.png')),
    'holdout_B': b64_img(os.path.join(RES, 'holdout_B.png')),
    'train_A': b64_img(os.path.join(RES, 'train_A.png')),
    'train_B': b64_img(os.path.join(RES, 'train_B.png')),
    'tuning': b64_img(os.path.join(RES, 'tuning_comparison.png')),
    'ident': b64_img(os.path.join(RES, 'identifiability_and_heatmap.png')),
}

codes = {}
for fn in ['core.py', 'fit_validate.py', 'tuning_study.py']:
    with open(os.path.join(CLAUDE, fn), encoding='utf-8') as f:
        codes[fn] = html.escape(f.read())


def df_to_html_table(df, table_id=''):
    tid = f' id="{table_id}"' if table_id else ''
    cols = ''.join(f'<th>{html.escape(str(c))}</th>' for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        tds = []
        for v in r:
            if isinstance(v, float):
                s = f'{v:.3f}' if abs(v) < 100 else f'{v:.1f}'
            else:
                s = str(v)
            tds.append(f'<td>{html.escape(s)}</td>')
        rows.append('<tr>' + ''.join(tds) + '</tr>')
    return f'<div class="tbl-wrap"><table class="data-tbl"{tid}><thead><tr>{cols}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


# 整理留出集逐文件指标表
per_file_test = metrics_df[metrics_df['split'].str.startswith('test:') & (metrics_df['part'] == 'all')].copy()
per_file_test['split'] = per_file_test['split'].str.replace('test:', '', regex=False)

# LOFO 汇总表
lofo_agg = (
    lofo_df.groupby(['kettle', 'model', 'part'])[['rmse_Tr_model', 'rmse_Tr_baseSP', 'rmse_To_model', 'rmse_To_baseOffset']]
    .median()
    .reset_index()
)

# 植物参数对比表
p_rows = []
name_map = {
    'kh': ('100% 功率油浴绝热温升率 k_h', '°C/s'),
    't1': ('油浴→釜体耦合时间常数 τ1', 's'),
    't2': ('油浴→环境散热时间常数 τ2', 's'),
    'qc0': ('60°C 等效常开制冷速率 q_c0', '°C/s'),
    'qc1': ('制冷速率温度系数 q_c1', '1/s'),
    't3': ('釜内热响应主时间常数 τ3', 's'),
    't4': ('釜体→环境散热时间常数 τ4', 's'),
    'd0': ('8MPa/60°C 稳态油釜温差偏置 d0', '°C'),
    'd1': ('油釜温差对压力系数 d1 = ∂δ/∂P', '°C/MPa'),
    'd2': ('油釜温差对温度系数 d2 = ∂δ/∂T', '-'),
    'kinj': ('注气整釜吸热系数 k_inj', '°C/MPa'),
    'kvent': ('排空吸热系数 k_vent', '°C/MPa'),
    'ks': ('注气冲刷探头快模态系数 k_s', '°C/MPa'),
    'taus': ('探头快模态恢复时间常数 τ_s', 's'),
    'tact': ('加热执行器/油循环滞后 τ_act', 's'),
}
for k_param, (desc, unit) in name_map.items():
    p_rows.append({
        '参数': k_param,
        '物理意义': desc,
        '单位': unit,
        'A釜 (band)': fp['params']['A_band']['plant'][k_param],
        'A釜 (nominal)': fp['params']['A_nominal']['plant'][k_param],
        'A釜 (free)': fp['params']['A_free']['plant'][k_param],
        'B釜 (band)': fp['params']['B_band']['plant'][k_param],
        'B釜 (nominal)': fp['params']['B_nominal']['plant'][k_param],
        'B釜 (free)': fp['params']['B_free']['plant'][k_param],
    })
plant_df = pd.DataFrame(p_rows)

html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>高压 CO₂-水反应釜 PID 控制规律反演与跨工况整定交互报告 (Claude)</title>
<style>
:root {{
  --bg: #0f172a;
  --panel: #1e293b;
  --card: #ffffff;
  --ink: #0f172a;
  --muted: #475569;
  --line: #e2e8f0;
  --brand: #2563eb;
  --brand-soft: #dbeafe;
  --ok: #059669;
  --ok-soft: #d1fae5;
  --warn: #d97706;
  --warn-soft: #fef3c7;
  --bad: #dc2626;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: #f1f5f9;
  color: var(--ink);
  line-height: 1.65;
}}
header {{
  background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
  color: #fff;
  padding: 28px 24px 20px;
  box-shadow: 0 4px 20px rgba(15,23,42,0.18);
}}
.container {{ max-width: 1280px; margin: 0 auto; }}
header h1 {{ margin: 0 0 8px; font-size: 26px; font-weight: 700; letter-spacing: .3px; }}
header p {{ margin: 0; color: #cbd5e1; font-size: 14px; }}
.badge-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
.badge {{
  background: rgba(255,255,255,0.12);
  border: 1px solid rgba(255,255,255,0.22);
  color: #f8fafc;
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 12.5px;
}}
.badge a {{ color: #93c5fd; text-decoration: none; font-weight: 600; }}

/* 顶部主导航按钮栏 */
.nav-bar {{
  position: sticky;
  top: 0;
  z-index: 50;
  background: #fff;
  border-bottom: 1px solid var(--line);
  box-shadow: 0 2px 10px rgba(15,23,42,0.05);
  padding: 10px 24px;
}}
.nav-inner {{
  max-width: 1280px;
  margin: 0 auto;
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  justify-content: space-between;
}}
.tab-group {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.tab-btn {{
  border: 1px solid #cbd5e1;
  background: #f8fafc;
  color: #1e293b;
  padding: 8px 15px;
  border-radius: 8px;
  font-size: 13.5px;
  font-weight: 600;
  cursor: pointer;
  transition: all .15s;
}}
.tab-btn:hover {{ border-color: var(--brand); color: var(--brand); }}
.tab-btn.active {{
  background: var(--brand);
  color: #fff;
  border-color: var(--brand);
  box-shadow: 0 2px 8px rgba(37,99,235,0.28);
}}
.action-group {{ display: flex; gap: 8px; flex-wrap: wrap; }}
.act-btn {{
  border: 1px solid #94a3b8;
  background: #fff;
  color: #334155;
  padding: 6px 12px;
  border-radius: 6px;
  font-size: 12.5px;
  cursor: pointer;
}}
.act-btn:hover {{ background: #f1f5f9; border-color: #475569; }}

main {{ max-width: 1280px; margin: 20px auto 60px; padding: 0 20px; }}
.tab-section {{ display: none; }}
.tab-section.active {{ display: block; animation: fadeIn .2s ease-in; }}
@keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: translateY(0); }} }}

/* KPI 卡片网格 */
.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(265px, 1fr));
  gap: 14px;
  margin-bottom: 18px;
}}
.kpi-card {{
  background: var(--card);
  border-radius: 12px;
  padding: 16px 18px;
  border: 1px solid var(--line);
  box-shadow: 0 1px 4px rgba(15,23,42,0.04);
}}
.kpi-title {{ font-size: 12.5px; color: var(--muted); font-weight: 600; text-transform: uppercase; }}
.kpi-val {{ font-size: 23px; font-weight: 800; color: var(--brand); margin: 4px 0; }}
.kpi-sub {{ font-size: 12.5px; color: #334155; }}

/* 折叠详情抽屉 */
.drawer {{
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 12px;
  margin-bottom: 14px;
  overflow: hidden;
  box-shadow: 0 1px 4px rgba(15,23,42,0.04);
}}
.drawer-head {{
  width: 100%;
  text-align: left;
  background: #fff;
  border: none;
  padding: 15px 20px;
  font-size: 15.5px;
  font-weight: 700;
  color: var(--ink);
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  transition: background .15s;
}}
.drawer-head:hover {{ background: #f8fafc; }}
.drawer-head .left {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
.pill {{
  font-size: 11.5px;
  padding: 2px 9px;
  border-radius: 999px;
  font-weight: 600;
}}
.pill-blue {{ background: var(--brand-soft); color: #1d4ed8; }}
.pill-green {{ background: var(--ok-soft); color: #047857; }}
.pill-amber {{ background: var(--warn-soft); color: #b45309; }}
.toggle-chip {{
  font-size: 12.5px;
  font-weight: 600;
  color: var(--brand);
  background: #eff6ff;
  border: 1px solid #bfdbfe;
  padding: 4px 11px;
  border-radius: 6px;
  white-space: nowrap;
}}
.drawer.open .toggle-chip {{ background: var(--brand); color: #fff; border-color: var(--brand); }}
.drawer-body {{
  display: none;
  padding: 4px 20px 20px;
  border-top: 1px solid #f1f5f9;
}}
.drawer.open .drawer-body {{ display: block; }}

/* 表格与代码块 */
.tbl-wrap {{ overflow-x: auto; margin: 10px 0; border: 1px solid var(--line); border-radius: 8px; }}
table.data-tbl {{ width: 100%; border-collapse: collapse; font-size: 13px; background: #fff; }}
table.data-tbl th {{
  background: #f8fafc;
  color: #1e293b;
  font-weight: 700;
  text-align: left;
  padding: 9px 12px;
  border-bottom: 2px solid var(--line);
  white-space: nowrap;
}}
table.data-tbl td {{
  padding: 8px 12px;
  border-bottom: 1px solid #f1f5f9;
  white-space: nowrap;
}}
table.data-tbl tr:hover td {{ background: #f8fafc; }}
.eq-box {{
  background: #0f172a;
  color: #e2e8f0;
  padding: 14px 18px;
  border-radius: 8px;
  font-family: "Consolas", "JetBrains Mono", monospace;
  font-size: 13.5px;
  overflow-x: auto;
  margin: 10px 0;
  line-height: 1.7;
}}
.callout {{
  border-left: 4px solid var(--brand);
  background: #eff6ff;
  padding: 12px 16px;
  border-radius: 0 8px 8px 0;
  margin: 12px 0;
  font-size: 13.8px;
}}
.callout.warn {{ border-left-color: var(--warn); background: #fffbeb; }}
.callout.ok {{ border-left-color: var(--ok); background: #ecfdf5; }}
.img-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 14px; margin: 12px 0; }}
.img-box {{
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 10px;
  background: #fff;
  text-align: center;
}}
.img-box img {{ max-width: 100%; height: auto; border-radius: 6px; cursor: zoom-in; }}
.img-cap {{ font-size: 12.5px; color: var(--muted); margin-top: 6px; font-weight: 600; }}
pre.code-view {{
  background: #0f172a;
  color: #f8fafc;
  padding: 14px;
  border-radius: 8px;
  max-height: 520px;
  overflow: auto;
  font-size: 12.5px;
  font-family: "Consolas", monospace;
}}
.calc-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
  background: #f8fafc;
  padding: 16px;
  border-radius: 10px;
  border: 1px solid var(--line);
  margin: 10px 0;
}}
.calc-grid label {{ font-size: 12.5px; font-weight: 700; color: #334155; display: block; margin-bottom: 4px; }}
.calc-grid input, .calc-grid select {{
  width: 100%;
  padding: 7px 10px;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  font-size: 14px;
}}
/* 图片灯箱 */
#lightbox {{
  display: none;
  position: fixed;
  inset: 0;
  background: rgba(15,23,42,0.88);
  z-index: 999;
  align-items: center;
  justify-content: center;
  padding: 24px;
}}
#lightbox img {{ max-width: 96vw; max-height: 92vh; border-radius: 8px; background: #fff; }}
</style>
</head>
<body>

<header>
  <div class="container">
    <h1>高压 CO₂–水反应釜温控系统：离线 PID 控制规律反演与跨工况整定报告</h1>
    <p>科幂仪器 CHEM<sup>N</sup> / MCGS 触摸屏（低压 A 釜 + 高压 B 釜） · 纯离线灰箱动力学辨识 · 6 份独立留出实验 + 15 折交叉验证</p>
    <div class="badge-row">
      <span class="badge">数据：15 份历史 CSV（gb18030）+ 2 张面板 PID 照片</span>
      <span class="badge">训练集：前 9 份 CSV（8,571 min/釜）</span>
      <span class="badge">独立留出集：后 6 份 CSV（5,989 min/釜）</span>
      <span class="badge">GitHub 仓库：<a href="https://github.com/h1h2x3/reactor-pid-inversion/tree/master/Claude" target="_blank">h1h2x3/reactor-pid-inversion/Claude</a></span>
    </div>
  </div>
</header>

<div class="nav-bar">
  <div class="nav-inner">
    <div class="tab-group">
      <button class="tab-btn active" onclick="switchTab('tab-overview', this)">1. 核心结论与思路总览</button>
      <button class="tab-btn" onclick="switchTab('tab-method', this)">2. 物理发现与建模做法</button>
      <button class="tab-btn" onclick="switchTab('tab-obj1', this)">3. 目标1：反演结果与留出验证</button>
      <button class="tab-btn" onclick="switchTab('tab-obj2', this)">4. 目标2：跨工况整定与交互计算器</button>
      <button class="tab-btn" onclick="switchTab('tab-charts', this)">5. 全部实验回放图集</button>
      <button class="tab-btn" onclick="switchTab('tab-code', this)">6. 完整 Python 源码</button>
    </div>
    <div class="action-group">
      <button class="act-btn" onclick="toggleAllDrawers(true)">展开当前页全部细节</button>
      <button class="act-btn" onclick="toggleAllDrawers(false)">折叠当前页全部细节</button>
      <button class="act-btn" onclick="showAllTabs()">平铺展开整份报告</button>
    </div>
  </div>
</div>

<main>

<!-- ======================= TAB 1: 核心结论与思路总览 ======================= -->
<section id="tab-overview" class="tab-section active">
  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-title">面板“比例 P”真实物理语义</div>
      <div class="kpi-val">比例带 P<sub>B</sub> (°C)</div>
      <div class="kpi-sub">K<sub>c</sub> = c / P<sub>panel</sub> (c ≈ 93.3 %·°C/°C)，比“比例增益假设”训练残差低 <b>43.1%</b></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">面板“积分 I / 微分 D”关系</div>
      <div class="kpi-val">D ≡ 0.2 × I (秒)</div>
      <div class="kpi-sub">两釜照片 343.2/1716 = 0.2000、313/1565 = 0.2000，系自整定固定比例 T<sub>d</sub> = 0.2 T<sub>i</sub></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">6 份独立留出集自由闭环 RMSE</div>
      <div class="kpi-val">A: 0.99°C | B: 1.48°C</div>
      <div class="kpi-sub">全程 10~22 小时不用实测温度修正；A 釜比基线(3.44°C)降 <b>71.3%</b>，事件段降 <b>74.4%</b></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">推荐通用面板 PID（稳态 ±0.1°C）</div>
      <div class="kpi-val">A: 40/1140/228<br><span style="font-size:19px">B: 14/1140/228</span></div>
      <div class="kpi-sub">B 釜稳态 RMSE 0.084→0.056°C，6 MPa 注气恢复时间 56 min → <b>24 min</b></div>
    </div>
  </div>

  <div class="drawer open">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-blue">核心思路</span> 为什么没记录 MV% 也能反演出 PID 控制规律？（三步破局法）</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <p>历史 CSV 只有设定温度 $SP$、釜温 $T_r$、油温 $T_o$、室温 $T_a$ 和压力 $P$，既没有加热输出百分比 $MV\%$，也没有制冷机功率记录。如果直接对单条恒温曲线拟合，控制器增益 $K_c$ 与加热器效率 $k_h$ 必然以乘积 $K_c \cdot k_h$ 耦合在一起。我们通过以下三步彻底解开这一盲区：</p>
      <ol>
        <li><b>第一步：利用“大升温阶段功率饱和在已知上限 $u_{{\max}}$”锚定加热功率绝对尺度 $k_h$</b><br>
            两张面板照片给出了极其关键的硬件边界：<b>A 釜输出功率上限 $u_{{\max,A}}=80\%$，B 釜输出功率上限 $u_{{\max,B}}=100\%$</b>。在 $25\to 80/85/90\;^\circ\text{{C}}$ 的大升温初期，误差 $e(t) > 30\;^\circ\text{{C}}$，任何合理的 PID 输出都必然顶死在 $u_{{\max}}$。此时油浴温升斜率 $\dot{{T}}_o$ 直接由 $k_h u_{{\max}} / 100$ 决定，不再依赖 $K_c$！</li>
        <li><b>第二步：利用“油浴脱离饱和点 + 釜温首次超调峰”锁定比例带 $P$ 与积分时间 $I$</b><br>
            当 $T_r$ 接近 $SP$ 时，比例项回落、微分项制动，控制器在何时退出 $u_{{\max}}$ 饱和、产生多大的首波超调（例如实测 $2.1\sim 6.5\;^\circ\text{{C}}$），唯一取决于无量纲比值 $K_c$ 与积分累积速率 $1/T_i$。</li>
        <li><b>第三步：双釜跨通道共享换算常数 $(c, m_I, m_D)$ 盲测证伪</b><br>
            A 釜面板 $P=82.5$，B 釜面板 $P=27.2$（相差 3.03 倍）。我们让两釜<b>共享同一套面板单位换算公式</b>：
            <ul>
              <li>假设 H1（比例带 `band`）：$K_c = c / P_{{\text{{panel}}}}$（即 B 釜增益是 A 釜的 3.03 倍）</li>
              <li>假设 H2（比例增益 `gain`）：$K_c = c \cdot P_{{\text{{panel}}}}$（即 A 釜增益是 B 釜的 3.03 倍）</li>
              <li>假设 H0（名义零自由度 `nominal`）：直接取 $K_c = 100/P_{{\text{{panel}}}},\; T_i = I_{{\text{{panel}}}}\;\text{{秒}},\; T_d = D_{{\text{{panel}}}}\;\text{{秒}}$，<b>不拟合任何控制器参数</b></li>
              <li>假设 H3（完全自由 `free`）：两釜各自独立拟合 $(K_c, T_i, T_d)$ 共 6 个参数作为理论上限</li>
            </ul>
            结果 H1 (`band`, cost=70,031) 和 H0 (`nominal`, cost=79,832) 远优于 H2 (`gain`, cost=123,003)，并且与完全自由的 H3 (`free`, cost=65,357) 高度吻合，一举证实了面板控制规律。</li>
      </ol>
    </div>
  </div>

  <div class="drawer">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-green">现场照片核验</span> 展开查看两张 MCGS 触摸屏原始 PID 参数照片与读数</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <div class="img-grid">
        <div class="img-box">
          <img src="{imgs['pA']}" onclick="openLightbox(this.src)" alt="3598.jpg 低压A釜">
          <div class="img-cap">3598.jpg —— 低压 A 釜（2026-10-28 15:34:58）：比例 82.5，积分 1716，微分 343.2，输出功率 80%</div>
        </div>
        <div class="img-box">
          <img src="{imgs['pB']}" onclick="openLightbox(this.src)" alt="3594.jpg 高压B釜">
          <div class="img-cap">3594.jpg —— 高压 B 釜（2026-10-28 15:36:42）：比例 27.2，积分 1565，微分 313，输出功率 100%</div>
        </div>
      </div>
    </div>
  </div>

  <div class="drawer">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-amber">反例警示</span> 展开查看：为什么“先由油温求导反推 MV(t)，再对误差做线性回归”会失败？</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <p>我们在 <code>fit_validate.py</code> 的 <code>inverse_regression()</code> 函数中也实现了直观的“两步逆向回归法”：先用 Savitzky–Golay 滤波对实测油温求导 $\dot{{T}}_o$，代入油浴热平衡方程反推 $\hat{{u}}(t)$，再在恒温调节段对 $\hat{{u}}(t) = a\,e(t) + b\int e\,dt - c\,\dot{{T}}_r + u_0$ 做最小二乘回归 + 200 次块自助法（Block Bootstrap）。结果如下：</p>
      <div class="eq-box">
A 釜训练集 (n=14,744): Kc = 0.624 %/°C (90% CI: [0.391, 0.925]), Ti = 630 s (90% CI: [370, 992]), Td = 134 s, R² = 0.991
A 釜留出集 (n= 9,379): Kc = -0.103 %/°C (90% CI: [-0.366, +0.060])  → 符号反转，回归崩溃！
B 釜训练集 (n=13,596): Kc = 0.933 %/°C (90% CI: [-0.686, +3.046])  → 置信区间跨越正负！
B 釜留出集 (n= 9,976): Kc = 0.525 %/°C (90% CI: [-0.424, +2.999])  → 置信区间跨越正负！</div>
      <div class="callout warn">
        <b>原因剖析</b>：① 恒温段设定值 $SP$ 恒定，测量误差 $|e(t)| \le 0.1\;^\circ\text{{C}}$ 绝大多数时间停留在 ADC 量化台阶上，信噪比极低；② 对量化温度做二阶数值微分（$\dot{{T}}_o$ 与 $\ddot{{T}}_o$）把高频测量噪声放大了 $\omega^2$ 倍；③ 线性回归丢失了“升温阶段输出顶死在 $80\%/100\%$”这一最强的非线性物理边界。因此<b>必须在含饱和与抗饱和的完整前向闭环微分方程上做轨迹拟合</b>。
      </div>
    </div>
  </div>
</section>

<!-- ======================= TAB 2: 物理发现与建模做法 ======================= -->
<section id="tab-method" class="tab-section">
  <div class="drawer open">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-blue">数据勘探发现</span> 展开查看 15 份历史 CSV 的稳态热力学诊断表与三大物理异常</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <p>我们对每份 CSV 最后 3 小时稳态区段取中位数，发现三个直接决定模型结构的物理特征：</p>
      <ol>
        <li><b>25 °C 低温实验（9月21日）油温仍远高于釜温</b>：当 $SP=25\;^\circ\text{{C}} < T_a=28.0\;^\circ\text{{C}}$ 时，A 釜稳态油温 $T_o=33.6\;^\circ\text{{C}}$（比釜温高 $8.7\;^\circ\text{{C}}$），B 釜 $T_o=27.5\;^\circ\text{{C}}$（比釜温高 $2.6\;^\circ\text{{C}}$）。说明<b>制冷机常开提供背景冷量 $q_c(T_o)$，PID 控制器只单向调节加热功率 $u \in [0, u_{{\max}}]$ 与之平衡</b>，同时顶盖热电偶向环境存在导热温差偏置 $\delta$。</li>
        <li><b>B 釜油釜温差随压力升高显著下降</b>：在 $SP=80\;^\circ\text{{C}}$ 下，当压力 $P_B$ 从 $5.4\;\text{{MPa}}$ 增至 $15.1\;\text{{MPa}}$ 时，$T_{{o,B}}-T_{{r,B}}$ 从 $10.5\;^\circ\text{{C}}$ 降至 $7.0\;^\circ\text{{C}}$（斜率约 $-0.38\;^\circ\text{{C/MPa}}$），反映高压超临界/密相 $\text{{CO}}_2$ 强化了釜内传热。</li>
        <li><b>10 月 18 日前后 A 釜出现未记录的工况跳变</b>：前 9 份训练集中 A 釜在 $80\;^\circ\text{{C}}$ 下稳态 $T_{{o,A}}-T_{{r,A}} \equiv 10.3 \pm 0.4\;^\circ\text{{C}}$；而在 10 月 18 日、23–24 日、25–26 日、26 日四份留出实验中，$T_{{o,A}}-T_{{r,A}}$ 跳变至 <b>$14.4\sim 16.1\;^\circ\text{{C}}$</b>（增大约 $5.5\;^\circ\text{{C}}$），提示装料量、搅拌或制冷机挡位在 10 月中旬做过调整。</li>
      </ol>
      <div class="tbl-wrap">
        <table class="data-tbl">
          <thead>
            <tr><th>#</th><th>CSV 文件名</th><th>划分</th><th>有效时长 (min)</th><th>主设定 SP (°C)</th><th>稳态 P<sub>A</sub> / P<sub>B</sub> (MPa)</th><th>室温 T<sub>a</sub> (°C)</th><th>A釜 T<sub>o</sub>-T<sub>r</sub> (°C)</th><th>B釜 T<sub>o</sub>-T<sub>r</sub> (°C)</th></tr>
          </thead>
          <tbody>
            <tr><td>1</td><td>Data. september 18-19. 2026.csv</td><td>训练</td><td>1190</td><td>80</td><td>12.88 / 12.96</td><td>34.6</td><td>11.0</td><td>7.2</td></tr>
            <tr><td>2</td><td>Data. september 20. 2026.csv</td><td>训练</td><td>406</td><td>80 (升温)</td><td>7.81 / 7.94</td><td>33.8</td><td>10.5</td><td>9.5</td></tr>
            <tr><td>3</td><td>Data. september 21, 2026.csv</td><td>训练</td><td>280</td><td>25 (低温)</td><td>5.70 / 6.25</td><td>28.0</td><td><b>8.7</b></td><td><b>2.6</b></td></tr>
            <tr><td>4</td><td>Data. September 25, 2026.csv</td><td>训练</td><td>800</td><td>80</td><td>8.48 / 8.61</td><td>34.9</td><td>10.3</td><td>8.7</td></tr>
            <tr><td>5</td><td>Data. Date October 2-3, 2026.csv</td><td>训练</td><td>1090</td><td>80</td><td>15.31 / 15.08</td><td>30.5</td><td>10.6</td><td>7.0</td></tr>
            <tr><td>6</td><td>Data, Date. October 3-4, 2026.csv</td><td>训练</td><td>1223</td><td>80 (升温)</td><td>14.61 / 14.26</td><td>29.8</td><td>10.6</td><td>7.1</td></tr>
            <tr><td>7</td><td>Data. date october 5, 2026.csv</td><td>训练</td><td>1288</td><td>65 (升温)</td><td>13.27 / 13.00</td><td>30.1</td><td>10.7</td><td>5.6</td></tr>
            <tr><td>8</td><td>Data. Date oCTOBER 6, 2026.csv</td><td>训练</td><td>1211</td><td>50 (升温)</td><td>10.10 / 10.07</td><td>28.9</td><td>10.1</td><td>4.3</td></tr>
            <tr><td>9</td><td>Data. Date October 7, 2026.csv</td><td>训练</td><td>1082</td><td>80 (升温)</td><td>5.05 / 5.35</td><td>29.2</td><td>10.0</td><td>10.5</td></tr>
            <tr style="background:#eff6ff"><td>10</td><td>Data. Date October 18, 2026.csv</td><td><b>留出</b></td><td>1088</td><td>90</td><td>14.31 / 14.42</td><td>31.4</td><td><b>14.4</b></td><td>7.6</td></tr>
            <tr style="background:#eff6ff"><td>11</td><td>Data. Date October 18-19, 2026.csv</td><td><b>留出</b></td><td>973</td><td>50</td><td>9.82 / 9.89</td><td>27.9</td><td>10.6</td><td>4.1</td></tr>
            <tr style="background:#eff6ff"><td>12</td><td>Data, date october 20, 2026.csv</td><td><b>留出</b></td><td>1088</td><td>80</td><td>5.26 / 5.69</td><td>30.3</td><td>9.9</td><td>10.3</td></tr>
            <tr style="background:#eff6ff"><td>13</td><td>Data, date October 23-24, 2026.csv</td><td><b>留出</b></td><td>1310</td><td>85 (升温)</td><td>5.03 / 5.12</td><td>30.5</td><td><b>15.8</b></td><td>8.5</td></tr>
            <tr style="background:#eff6ff"><td>14</td><td>Data. Date. October 25-26, 2026.csv</td><td><b>留出</b></td><td>836</td><td>85 (升温)</td><td>4.81 / 4.94</td><td>31.0</td><td><b>16.1</b></td><td>8.3</td></tr>
            <tr style="background:#eff6ff"><td>15</td><td>Data, Date October 26, 2026.csv</td><td><b>留出</b></td><td>694</td><td>85→90 (升温)</td><td>5.09 / 5.28</td><td>30.5</td><td><b>16.1</b></td><td>8.4</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="drawer open">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-blue">数学模型</span> 展开查看五状态灰箱微分方程与数值求解做法</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <div class="eq-box">
【1. 位置式 PID + 测量值滤波微分 + 条件抗饱和 (Clamping Anti-Windup)】
  测量釜温：  T_r,meas(t) = T_r(t) + s(t),     误差：e(t) = SP(t) - T_r,meas(t)
  滤波微分：  d(d_f)/dt = ( -dT_r,meas/dt - d_f ) / (T_d / 8)
  未限幅输出：u_raw(t)  = K_c * [ e(t) + I(t) + T_d * d_f(t) ]
  功率限幅：  u(t)      = clip( u_raw(t), 0, u_max )      (A釜 u_max = 80%, B釜 u_max = 100%)
  条件积分：  dI/dt     = 0   若 (u_raw >= u_max 且 e > 0) 或 (u_raw <= 0 且 e < 0)
                        = e(t) / T_i   其他情况

【2. 执行器滞后与油浴能量平衡】
  执行器：    du_a/dt = ( u(t) - u_a(t) ) / τ_act
  油浴温度：  dT_o/dt = k_h * u_a(t)/100 - (T_o - T_r)/τ_1 - (T_o - T_a)/τ_2 - [ q_c0 + q_c1*(T_o - 60) ]

【3. 釜内传热 + 压力相关温差偏置 + 注气双时间尺度冷冲击】
  釜内温度：  dT_r/dt = ( T_o - T_r - δ(P, T_r) )/τ_3 - (T_r - T_a)/τ_4 - k_inj * dP+/dt - k_vent * dP-/dt
  温差偏置：  δ(P,T_r)= d_0 + d_1*(P - 8.0) + d_2*(T_r - 60.0)
  探头快冲击：ds/dt   = -s/τ_s - k_s * dP+/dt</div>
      <p><b>参数辨识做法</b>：使用 Numba JIT 编译 5 秒子步长积分器（单次跑完 9 份训练文件 51,426 步仅需 <b>3.3 毫秒</b>），外层用 SciPy <code>least_squares(..., loss='soft_l1', f_scale=3.0)</code> 对归一化残差 $[(T_{{r,\text{{sim}}}}-T_r)/0.2,\; (T_{{o,\text{{sim}}}}-T_o)/2.0]$ 做多起点全局鲁棒最小二乘优化。</p>
    </div>
  </div>
</section>

<!-- ======================= TAB 3: 目标1 反演结果与留出验证 ======================= -->
<section id="tab-obj1" class="tab-section">
  <div class="drawer open">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-green">关键表格 1</span> 四种控制规律假设盲测对比与反演出的全部模型参数</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <div class="callout ok">
        <b>反演出的面板换算公式（`band` 模型）</b>：
        $K_c\;(\%/^\circ\text{{C}}) = \dfrac{{93.29}}{{P_{{\text{{panel}}}}}}$，
        $T_i\;(\text{{s}}) = 1.402 \times I_{{\text{{panel}}}}$（15 折 LOFO 中位数为 $0.788 \times I_{{\text{{panel}}}}$），
        $T_d\;(\text{{s}}) = 0.695 \times D_{{\text{{panel}}}}$。
        因此 <b>A 釜</b> $K_c = 1.131\;\%/^\circ\text{{C}},\; T_i = 2407\;\text{{s}},\; T_d = 238.5\;\text{{s}}$；
        <b>B 釜</b> $K_c = 3.430\;\%/^\circ\text{{C}},\; T_i = 2195\;\text{{s}},\; T_d = 217.5\;\text{{s}}$。
      </div>
      {df_to_html_table(plant_df)}
    </div>
  </div>

  <div class="drawer open">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-blue">关键表格 2</span> 训练集（9 份）与独立留出集（6 份）总体自由闭环回放 RMSE 对比</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <p>说明：<code>all</code> 为全部有效分钟，<code>event</code> 为设定值变化/注气事件后窗口及 $|e|>0.3\;^\circ\text{{C}}$ 的动态段，<code>steady</code> 为其余恒温段。基线 <code>baseSP</code> 为假定 $T_r \equiv SP$，<code>baseOffset</code> 为假定 $T_o \equiv SP + \text{{训练集平均温差}}$。</p>
      {df_to_html_table(metrics_df[metrics_df['split'].isin(['train', 'test'])])}
    </div>
  </div>

  <div class="drawer">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-blue">展开细节</span> 留出集 6 份 CSV 逐文件 RMSE 明细表</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      {df_to_html_table(per_file_test)}
    </div>
  </div>

  <div class="drawer">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-green">展开细节</span> 留出集大升温事件（超调量 &amp; 升温到达时间）实测 vs 模型对比表</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      {df_to_html_table(heatup_df)}
    </div>
  </div>

  <div class="drawer">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-amber">展开细节</span> 15 折留一文件交叉验证（LOFO-CV）中位数指标汇总表</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      {df_to_html_table(lofo_agg)}
    </div>
  </div>
</section>

<!-- ======================= TAB 4: 目标2 跨工况整定与计算器 ======================= -->
<section id="tab-obj2" class="tab-section">
  <div class="drawer open">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-green">交互小工具</span> 面板 P / I / D 在线换算与工况整定推荐计算器</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <div class="calc-grid">
        <div>
          <label>选择反应釜</label>
          <select id="c-kettle" onchange="updateCalc()">
            <option value="A">低压 A 釜 (上限 80%)</option>
            <option value="B">高压 B 釜 (上限 100%)</option>
          </select>
        </div>
        <div>
          <label>目标设定温度 SP (°C)</label>
          <input type="number" id="c-sp" value="80" min="20" max="150" step="5" onchange="updateCalc()">
        </div>
        <div>
          <label>工作压力 P (MPa)</label>
          <input type="number" id="c-p" value="8" min="0" max="20" step="1" onchange="updateCalc()">
        </div>
        <div>
          <label>装料量相对标准值 (%)</label>
          <input type="number" id="c-load" value="100" min="50" max="180" step="10" onchange="updateCalc()">
        </div>
        <div>
          <label>面板 比例 P</label>
          <input type="number" id="c-P" value="38.1" step="0.5" oninput="updateCalcOnly()">
        </div>
        <div>
          <label>面板 积分 I</label>
          <input type="number" id="c-I" value="1139" step="10" oninput="updateCalcOnly()">
        </div>
        <div>
          <label>面板 微分 D</label>
          <input type="number" id="c-D" value="227.8" step="5" oninput="updateCalcOnly()">
        </div>
      </div>
      <div id="calc-out" class="callout ok"></div>
    </div>
  </div>

  <div class="drawer open">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-blue">推荐参数总表</span> 跨温度、跨压力、跨装料（0.7x~1.4x）鲁棒整定对比表</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      {df_to_html_table(rec_df)}
      <div class="img-grid">
        <div class="img-box">
          <img src="{imgs['tuning']}" onclick="openLightbox(this.src)" alt="跨工况整定对比">
          <div class="img-cap">当前面板参数 vs 推荐面板参数：25→80°C 升温曲线与 6 MPa 注气冲击 + 室温波动下的控制误差</div>
        </div>
      </div>
    </div>
  </div>

  <div class="drawer open">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-amber">可辨识性缺口与最简实验</span> 展开查看 (Kc, kh) 尺度简并定理与 40 分钟破简并实验方案</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <div class="img-grid">
        <div class="img-box">
          <img src="{imgs['ident']}" onclick="openLightbox(this.src)" alt="可辨识性与热力图">
          <div class="img-cap">左：(Kc, kh) 在无饱和恒温段完全简并（蓝线 RMSE≡0），靠升温饱和上限（橙线）与中途改 P（绿线）破简并；右：B 釜稳态 RMSE 随面板 (P, I) 热力分布</div>
        </div>
      </div>
      <ol>
        <li><b>缺口 1：(Kc, kh) 与常开制冷项 qc0 的残余耦合</b>——最简补充实验：在 80 °C 恒温稳态下，<b>把面板“输出功率”上限从 100%（或 80%）临时改成 40% 保持 20 分钟再改回</b>（或把面板 `比例 P` 临时减半 20 分钟），相当于注入精确已知幅值的阶跃激励，可把 $k_h, q_{{c0}}, K_c$ 解耦到 $\pm 5\%$ 以内。</li>
        <li><b>缺口 2：历史数据中 $D \equiv 0.2\,I$ 完全共线</b>——最简补充实验：在一次升温或注气恢复实验中将面板 `微分 D` 设为 `0`，即可独立标定微分通道。</li>
        <li><b>缺口 3：未记录装料水量、探头插入深度与制冷挡位</b>——10 月 18 日后 A 釜稳态 $T_o-T_r$ 从 $10.3\;^\circ\text{{C}}$ 跳变至 $16.0\;^\circ\text{{C}}$，建议每次实验在文件名中附注加水量（mL）与制冷开关状态。</li>
      </ol>
    </div>
  </div>

  <div class="drawer">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-blue">展开细节</span> 各工况网格搜索 Top-15 参数组合明细表</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      {df_to_html_table(grid_df.round(3))}
    </div>
  </div>
</section>

<!-- ======================= TAB 5: 全部实验回放图集 ======================= -->
<section id="tab-charts" class="tab-section">
  <div class="drawer open">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-green">留出集自由闭环回放</span> 后 6 份未见实验（10月18日–10月26日）：A 釜与 B 釜（点击图片可放大）</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <div class="img-grid">
        <div class="img-box">
          <img src="{imgs['holdout_A']}" onclick="openLightbox(this.src)" alt="留出集 A 釜">
          <div class="img-cap">留出集 A 釜自由闭环回放（Tr 实测 vs 模型、To 实测 vs 模型、反演 MV% 与压力）</div>
        </div>
        <div class="img-box">
          <img src="{imgs['holdout_B']}" onclick="openLightbox(this.src)" alt="留出集 B 釜">
          <div class="img-cap">留出集 B 釜自由闭环回放（Tr 实测 vs 模型、To 实测 vs 模型、反演 MV% 与压力）</div>
        </div>
      </div>
    </div>
  </div>

  <div class="drawer">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-blue">训练集闭环回放</span> 展开查看前 9 份训练实验（9月18日–10月7日）：A 釜与 B 釜</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <div class="img-grid">
        <div class="img-box">
          <img src="{imgs['train_A']}" onclick="openLightbox(this.src)" alt="训练集 A 釜">
          <div class="img-cap">训练集 A 釜闭环回放与反演 MV%(t)</div>
        </div>
        <div class="img-box">
          <img src="{imgs['train_B']}" onclick="openLightbox(this.src)" alt="训练集 B 釜">
          <div class="img-cap">训练集 B 釜闭环回放与反演 MV%(t)</div>
        </div>
      </div>
    </div>
  </div>
</section>

<!-- ======================= TAB 6: 完整 Python 源码 ======================= -->
<section id="tab-code" class="tab-section">
  <div class="drawer open">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-blue">core.py</span> 数据清洗、有效段切分与 Numba 五状态闭环仿真核</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body"><pre class="code-view">{codes['core.py']}</pre></div>
  </div>

  <div class="drawer">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-green">fit_validate.py</span> 目标 1：四种控制规律盲测拟合、留出验证、15 折 LOFO-CV 与逆向回归</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body"><pre class="code-view">{codes['fit_validate.py']}</pre></div>
  </div>

  <div class="drawer">
    <button class="drawer-head" onclick="toggleDrawer(this)">
      <span class="left"><span class="pill pill-amber">tuning_study.py</span> 目标 2：跨工况 PID 网格整定与可辨识性简并实验</span>
      <span class="toggle-chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body"><pre class="code-view">{codes['tuning_study.py']}</pre></div>
  </div>
</section>

</main>

<div id="lightbox" onclick="this.style.display='none'">
  <img id="lightbox-img" src="" alt="放大预览">
</div>

<script>
function switchTab(id, btn) {{
  document.querySelectorAll('.tab-section').forEach(s => s.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
}}
function toggleDrawer(btn) {{
  btn.parentElement.classList.toggle('open');
}}
function toggleAllDrawers(open) {{
  const active = document.querySelectorAll('.tab-section.active .drawer');
  active.forEach(d => open ? d.classList.add('open') : d.classList.remove('open'));
}}
function showAllTabs() {{
  document.querySelectorAll('.tab-section').forEach(s => s.classList.add('active'));
  document.querySelectorAll('.drawer').forEach(d => d.classList.add('open'));
}}
function openLightbox(src) {{
  document.getElementById('lightbox-img').src = src;
  document.getElementById('lightbox').style.display = 'flex';
}}

function updateCalc() {{
  const k = document.getElementById('c-kettle').value;
  const sp = parseFloat(document.getElementById('c-sp').value) || 80;
  const p = parseFloat(document.getElementById('c-p').value) || 8;
  const load = (parseFloat(document.getElementById('c-load').value) || 100) / 100.0;
  let P, I;
  if (k === 'A') {{
    P = sp >= 85 ? 44.1 : 38.1;
    I = Math.round(1139 * Math.pow(load, 0.85));
  }} else {{
    P = (sp >= 85 || p >= 12) ? 16.0 : 13.9;
    I = Math.round(((sp >= 85 || p >= 12) ? 983 : 1139) * Math.pow(load, 0.85));
  }}
  const D = +(0.2 * I).toFixed(1);
  document.getElementById('c-P').value = P;
  document.getElementById('c-I').value = I;
  document.getElementById('c-D').value = D;
  updateCalcOnly();
}}
function updateCalcOnly() {{
  const k = document.getElementById('c-kettle').value;
  const P = parseFloat(document.getElementById('c-P').value) || 40;
  const I = parseFloat(document.getElementById('c-I').value) || 1140;
  const D = parseFloat(document.getElementById('c-D').value) || 228;
  const Kc_band = (93.2938 / P).toFixed(3);
  const Kc_nom = (100.0 / P).toFixed(3);
  const Ti_band = (1.4025 * I).toFixed(0);
  const Td_band = (0.6950 * D).toFixed(1);
  const umax = k === 'A' ? 80 : 100;
  document.getElementById('calc-out').innerHTML =
    `<b>【${{k}} 釜面板设置 → 内部控制器物理量换算】</b><br>` +
    `• 推荐填入面板：<b>比例 P = ${{P}}</b>，<b>积分 I = ${{I}}</b>，<b>微分 D = ${{D}}</b>，<b>输出功率 = ${{umax}}%</b><br>` +
    `• 反演等效增益：<b>K<sub>c</sub> = ${{Kc_band}} %/°C</b>（名义 100/P = ${{Kc_nom}} %/°C） · ` +
    `等效积分时间 <b>T<sub>i</sub> ≈ ${{Ti_band}} s</b>（名义 ${{I}} s） · ` +
    `等效微分时间 <b>T<sub>d</sub> ≈ ${{Td_band}} s</b>（名义 ${{D}} s）<br>` +
    `• 大跨度升温提示：若升温跨度 ≥ 25 °C，建议先设 SP = 目标 - 5 °C，待釜温接近时再设至目标值，可将首波超调压至 ≤ 0.3 °C。`;
}}
updateCalc();
</script>
</body>
</html>
"""

out1 = os.path.join(ROOT, 'PID反演与温控调参报告_Claude.html')
out2 = os.path.join(CLAUDE, 'PID反演与温控调参报告_Claude.html')
for p in (out1, out2):
    with open(p, 'w', encoding='utf-8') as f:
        f.write(html_doc)
    print('Wrote', p, os.path.getsize(p))
