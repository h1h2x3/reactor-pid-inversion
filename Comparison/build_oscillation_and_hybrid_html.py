# -*- coding: utf-8 -*-
"""
build_oscillation_and_hybrid_html.py
将“平衡后规则正弦振荡反演复现 + Hybrid 联合模型升温曲线验证 + 双模型黄金 PID 寻优”
的全部计算结果、图表与源码打包为一份自包含、可点击展开细节的交互式 HTML 报告。
"""
import base64
import html
import os
import shutil
import pandas as pd

ROOT = r'e:\OneDrive\文档\2024年files\华能项目\年度进展\2026\data'
REPO = os.path.join(ROOT, 'reactor-pid-inversion')
COMP_REPO = os.path.join(REPO, 'Comparison')
COMP_LOCAL = os.path.join(ROOT, 'Comparison')


def b64_img(path):
    with open(path, 'rb') as f:
        return 'data:image/png;base64,' + base64.b64encode(f.read()).decode('ascii')


def df_to_html(df):
    cols = ''.join(f'<th>{html.escape(str(c))}</th>' for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        tds = []
        for v in r:
            if pd.isna(v):
                s = '—'
            elif isinstance(v, float):
                s = f'{v:.3f}' if abs(v) < 100 else f'{v:.1f}'
            else:
                s = str(v)
            tds.append(f'<td>{html.escape(s)}</td>')
        rows.append('<tr>' + ''.join(tds) + '</tr>')
    return f'<div class="tbl-wrap"><table class="data-tbl"><thead><tr>{cols}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


osc_df = pd.read_csv(os.path.join(COMP_REPO, 'oscillation_reproduction_summary.csv'))
hyb_df = pd.read_csv(os.path.join(COMP_REPO, 'hybrid_heatup_validation.csv'))
gold_df = pd.read_csv(os.path.join(COMP_REPO, 'joint_golden_pid.csv'))

img_osc = b64_img(os.path.join(COMP_REPO, 'fig_oscillation_reproduction.png'))
img_hyb = b64_img(os.path.join(COMP_REPO, 'fig_hybrid_heatup_curves.png'))
img_gold = b64_img(os.path.join(COMP_REPO, 'fig_joint_golden_pid.png'))
img_ov = b64_img(os.path.join(COMP_REPO, 'fig_comparison_overview.png'))

codes = {}
for fn in ['reproduce_oscillations.py', 'hybrid_thermal_model.py', 'joint_hybrid_optimizer.py']:
    with open(os.path.join(COMP_REPO, fn), encoding='utf-8') as f:
        codes[fn] = html.escape(f.read())

html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>平衡后规则正弦振荡复现、Hybrid 联合模型验证与黄金 PID 调参指南</title>
<style>
:root {{
  --bg: #f1f5f9;
  --card: #ffffff;
  --ink: #0f172a;
  --muted: #475569;
  --line: #e2e8f0;
  --brand: #1d4ed8;
  --brand-soft: #eff6ff;
  --teal: #0f766e;
  --teal-soft: #f0fdfa;
  --amber: #b45309;
  --amber-soft: #fffbeb;
  --red: #dc2626;
  --red-soft: #fef2f2;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: var(--bg);
  color: var(--ink);
  line-height: 1.72;
}}
header {{
  background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0f766e 100%);
  color: #fff;
  padding: 28px 24px 22px;
  box-shadow: 0 6px 24px rgba(15,23,42,0.18);
}}
.wrap {{ max-width: 1280px; margin: 0 auto; }}
header h1 {{ margin: 0 0 8px; font-size: 26px; font-weight: 800; }}
header p {{ margin: 0; color: #cbd5e1; font-size: 14.5px; }}
.badges {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
.badge {{
  background: rgba(255,255,255,0.13);
  border: 1px solid rgba(255,255,255,0.24);
  color: #f8fafc;
  padding: 4px 12px;
  border-radius: 999px;
  font-size: 12.5px;
}}
.badge a {{ color: #93c5fd; text-decoration: none; font-weight: 700; }}

.nav {{
  position: sticky;
  top: 0;
  z-index: 50;
  background: #fff;
  border-bottom: 1px solid var(--line);
  padding: 10px 24px;
  box-shadow: 0 2px 10px rgba(15,23,42,0.06);
}}
.nav-in {{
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
  font-weight: 700;
  cursor: pointer;
  transition: all .15s;
}}
.tab-btn:hover {{ border-color: var(--brand); color: var(--brand); }}
.tab-btn.active {{
  background: var(--brand);
  color: #fff;
  border-color: var(--brand);
  box-shadow: 0 2px 8px rgba(29,78,216,0.28);
}}
.act-btn {{
  border: 1px solid #94a3b8;
  background: #fff;
  color: #334155;
  padding: 6px 12px;
  border-radius: 6px;
  font-size: 12.5px;
  cursor: pointer;
}}
.act-btn:hover {{ background: #f1f5f9; }}

main {{ max-width: 1280px; margin: 20px auto 64px; padding: 0 20px; }}
.sec {{ display: none; }}
.sec.active {{ display: block; animation: fade .18s ease-in; }}
@keyframes fade {{ from {{ opacity: 0; transform: translateY(3px); }} to {{ opacity: 1; transform: translateY(0); }} }}

.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 14px;
  margin-bottom: 18px;
}}
.kpi {{
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 16px 18px;
  box-shadow: 0 2px 6px rgba(15,23,42,0.04);
}}
.kpi .t {{ font-size: 12.5px; color: var(--muted); font-weight: 700; }}
.kpi .v {{ font-size: 22px; font-weight: 800; color: var(--brand); margin: 4px 0; }}
.kpi .s {{ font-size: 12.5px; color: #334155; }}

.drawer {{
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 12px;
  margin-bottom: 15px;
  overflow: hidden;
  box-shadow: 0 2px 6px rgba(15,23,42,0.04);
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
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}}
.drawer-head:hover {{ background: #f8fafc; }}
.drawer-head .left {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
.pill {{ font-size: 11.5px; padding: 2px 9px; border-radius: 999px; font-weight: 700; }}
.p-blue {{ background: #dbeafe; color: #1d4ed8; }}
.p-teal {{ background: #ccfbf1; color: #0f766e; }}
.p-amber {{ background: #fef3c7; color: #b45309; }}
.p-red {{ background: #fee2e2; color: #b91c1c; }}
.chip {{
  font-size: 12px;
  color: var(--brand);
  background: var(--brand-soft);
  border: 1px solid #bfdbfe;
  padding: 4px 11px;
  border-radius: 6px;
  white-space: nowrap;
}}
.drawer.open .chip {{ background: var(--brand); color: #fff; border-color: var(--brand); }}
.drawer-body {{ display: none; padding: 6px 20px 20px; border-top: 1px solid #f1f5f9; }}
.drawer.open .drawer-body {{ display: block; }}

.callout {{
  border-left: 4px solid var(--brand);
  background: var(--brand-soft);
  padding: 13px 16px;
  border-radius: 0 8px 8px 0;
  margin: 12px 0;
  font-size: 14px;
}}
.callout.teal {{ border-left-color: var(--teal); background: var(--teal-soft); }}
.callout.amber {{ border-left-color: var(--amber); background: var(--amber-soft); }}
.callout.red {{ border-left-color: var(--red); background: var(--red-soft); }}

.grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; margin: 12px 0; }}
.box-card {{
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 14px 16px;
  background: #fafcff;
}}
.box-card h4 {{ margin: 0 0 8px; font-size: 15px; color: var(--brand); }}

.eq-box {{
  background: #0f172a;
  color: #e2e8f0;
  padding: 14px 18px;
  border-radius: 8px;
  font-family: Consolas, "JetBrains Mono", monospace;
  font-size: 13.5px;
  overflow-x: auto;
  margin: 10px 0;
  line-height: 1.75;
}}
.tbl-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; margin: 10px 0; }}
table.data-tbl {{ width: 100%; border-collapse: collapse; font-size: 13px; background: #fff; }}
table.data-tbl th {{
  background: #f8fafc;
  color: #1e293b;
  font-weight: 700;
  text-align: left;
  padding: 9px 11px;
  border-bottom: 2px solid var(--line);
  white-space: nowrap;
}}
table.data-tbl td {{ padding: 8px 11px; border-bottom: 1px solid #f1f5f9; white-space: nowrap; }}
table.data-tbl tr:hover td {{ background: #f8fafc; }}

.img-box {{
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 12px;
  background: #fff;
  text-align: center;
  margin: 12px 0;
}}
.img-box img {{ max-width: 100%; height: auto; border-radius: 6px; cursor: zoom-in; }}
.img-cap {{ font-size: 13px; color: var(--muted); margin-top: 8px; font-weight: 600; }}

.diag-panel {{
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 10px;
  padding: 16px;
  margin: 10px 0;
}}
.diag-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 12px;
  margin-bottom: 12px;
}}
.diag-grid label {{ display: block; font-size: 12.5px; font-weight: 700; color: #334155; margin-bottom: 4px; }}
.diag-grid select {{
  width: 100%;
  padding: 8px 10px;
  border: 1px solid #94a3b8;
  border-radius: 6px;
  font-size: 14px;
  background: #fff;
}}

pre.code-view {{
  background: #0f172a;
  color: #f8fafc;
  padding: 14px;
  border-radius: 8px;
  max-height: 500px;
  overflow: auto;
  font-size: 12.5px;
  font-family: Consolas, monospace;
}}
#lb {{
  display: none;
  position: fixed;
  inset: 0;
  background: rgba(15,23,42,0.88);
  z-index: 999;
  align-items: center;
  justify-content: center;
  padding: 20px;
}}
#lb img {{ max-width: 96vw; max-height: 92vh; border-radius: 8px; background: #fff; }}
</style>
</head>
<body>

<header>
  <div class="wrap">
    <h1>平衡后规则正弦振荡复现 · Hybrid 联合模型验证 · 黄金 PID 调参指南</h1>
    <p>科幂仪器 CHEM<sup>N</sup> / MCGS 反应釜（低压 A 釜 &amp; 高压 B 釜）——从“把实测正弦振荡用公式精准复现出来”到“一套直接上机的 ±0.1°C 黄金 PID 参数”</p>
    <div class="badges">
      <span class="badge">核心确认：面板 P = 100 / K<sub>p</sub>（倒数比例带），I、D 单位为秒</span>
      <span class="badge">10/6 规则正弦波复现 R²：A釜 0.992 / B釜 0.782</span>
      <span class="badge">10/25-26 升温盲测 RMSE：Hybrid 0.765°C (降61%)</span>
      <span class="badge">GitHub：<a href="https://github.com/h1h2x3/reactor-pid-inversion/tree/master/Comparison" target="_blank">h1h2x3/reactor-pid-inversion/Comparison</a></span>
    </div>
  </div>
</header>

<div class="nav">
  <div class="nav-in">
    <div class="tab-group">
      <button class="tab-btn active" onclick="sw('t1',this)">1. 一页看懂：规则正弦振荡复现</button>
      <button class="tab-btn" onclick="sw('t2',this)">2. 升温与注气预测：Hybrid 联合模型优势</button>
      <button class="tab-btn" onclick="sw('t3',this)">3. 现场直接填表：黄金 PID 与症状诊断器</button>
      <button class="tab-btn" onclick="sw('t4',this)">4. 完整计算数据表 &amp; Python 源码</button>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <button class="act-btn" onclick="allD(true)">展开当前页全部</button>
      <button class="act-btn" onclick="allD(false)">折叠当前页全部</button>
      <button class="act-btn" onclick="flatAll()">平铺展开整份报告</button>
    </div>
  </div>
</div>

<main>

<!-- ===================== TAB 1: 规则正弦振荡复现 ===================== -->
<section id="t1" class="sec active">
  <div class="kpi-grid">
    <div class="kpi">
      <div class="t">Case 2：10/6 A釜 4周期规则正弦波</div>
      <div class="v">Tr R² = 0.992 | To R² = 0.890</div>
      <div class="s">0 外部干扰，纯靠反演公式闭环自发复现 36 分钟周期正弦波（RMSE 仅 0.206°C）</div>
    </div>
    <div class="kpi">
      <div class="t">Case 1：10/6 B釜 4周期规则正弦波</div>
      <div class="v">Tr R² = 0.782 | T ≈ 44 min</div>
      <div class="s">常压未注气段油温 56~61°C、隐藏 MV% 在 34~40% 做同步正弦摆动，注气后自然消失</div>
    </div>
    <div class="kpi">
      <div class="t">Case 3 &amp; 4：18小时 120min 等幅正弦波</div>
      <div class="v">9/18-19 (9周期) | 10/5 (7周期)</div>
      <div class="s">A 釜因面板 P=82.5 太大（比例太弱），恒温段形成周期 2 小时、±0.35°C 的持续慢波</div>
    </div>
    <div class="kpi">
      <div class="t">调参消振闭环验证</div>
      <div class="v">振荡幅值压扁至 ≤ ±0.1°C</div>
      <div class="s">同一被控对象上改用推荐黄金参数后，44 min 与 120 min 两类正弦振荡均被抹平</div>
    </div>
  </div>

  <div class="drawer open">
    <button class="drawer-head" onclick="tog(this)">
      <span class="left"><span class="pill p-red">核心大图</span> 平衡后 4 段典型“规则正弦振荡”的闭环公式复现（釜温 Tr + 油温 To + 隐藏功率 MV%）</span>
      <span class="chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <div class="callout teal">
        <b>怎么看这张图（每行对应一次实测振荡实验，点击图片可全屏放大）</b>：<br>
        • <b>左列</b>：<b>黑实线</b>是实测釜温正弦振荡；<b>红实线</b>是我们用反演公式 100% 闭环复现出的正弦振荡；<b>绿虚线</b>是把面板 PID 改成推荐值后振荡被直接压平的效果。<br>
        • <b>中列</b>：<b>黑实线</b>是实测油浴温度正弦振荡；<b>蓝实线</b>是反演公式复现出的油浴正弦波。<br>
        • <b>右列</b>：<b>橙实线</b>是历史 CSV 里没记录、但被我们公式反演还原出来的<b>隐藏加热功率 MV%(t) 周期正弦波</b>（可以看到它刚好滞后釜温波谷约 90° 相位！）。
      </div>
      <div class="img-box">
        <img src="{img_osc}" onclick="lb(this.src)" alt="平衡后正弦振荡三联复现图">
        <div class="img-cap">图 1：10/6 B釜 (44min 4周期)、10/6 A釜 (36min 4周期)、9/18-19 A釜 (120min 9周期)、10/5 A釜 (120min 7周期) 闭环复现与调参消振对比</div>
      </div>
    </div>
  </div>

  <div class="drawer open">
    <button class="drawer-head" onclick="tog(this)">
      <span class="left"><span class="pill p-blue">一图看懂物理原因</span> 为什么会有“40 分钟正弦波”和“120 分钟正弦波”两种完全不同的振荡？</span>
      <span class="chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <div class="eq-box">
设备内部已验证的 PID 控制公式（面板 P 与常规比例系数 Kp 互为倒数）：
  u(t) = clip( (100 / P_面板) * [ e(t) + (1 / I_面板) * ∫e(τ)dτ - D_面板 * dTr,f/dt ],  0,  u_max )

换算成常规 PID（u = Kp·e + Ki·∫e - Kd·dTr/dt）：
  • 比例增益 Kp = 100 / P_面板          （P 越小，控制越猛；P 越大，控制越软）
  • 积分增益 Ki = 100 / (P_面板 × I_面板)（P 和 I 都在分母！同时决定积分快慢）
  • 微分增益 Kd = 100 × D_面板 / P_面板  （刹车阻尼力度）</div>

      <div class="grid-2">
        <div class="box-card">
          <h4>① 10月6日 B 釜的 44 分钟规则正弦波（“常压欠阻尼自激振荡”）</h4>
          <p><b>现象</b>：刚升到 50°C 平衡后（此时压力 = 0 MPa，还没注高压气），B 釜连续走了 4 个 44 分钟周期的正弦波；但到 t=318 min 注完 10 MPa 高压 CO₂ 后，振荡突然自己消失变成直线！</p>
          <p><b>原因</b>：没注高压气时釜内换热慢、热滞后大，此时 B 釜原有的 <code>P=27.2, I=1565</code> 对常压釜来说<b>稍微偏激进</b>，二阶热滞后 + 积分相位滞后构成自激正弦波（完全不需要外部干扰，公式闭环就能自己走出来）。注了高压 CO₂ 后，超临界/高压气体强化了釜内对流换热，阻尼增大，振荡自然停止。</p>
          <p><b>应对</b>：常压空釜/未注气段若振荡，略调大 <code>P</code>（如 32~36）或等注完高压气即可稳定。</p>
        </div>
        <div class="box-card">
          <h4>② 9/18-19 与 10/5 A 釜的 120 分钟规则正弦波（“P 太大导致的慢速积分波”）</h4>
          <p><b>现象</b>：平衡后长达 14~18 小时里，A 釜每隔 120 分钟准时鼓起一个 +0.3~0.4°C 的波峰、再掉到 -0.3°C 的波谷；而同一时间旁边的 B 釜却稳在 ±0.1°C 内。</p>
          <p><b>原因</b>：A 釜面板 <code>P = 82.5</code> 太大（取倒数后 Kp 只有 1.21 %/°C，只有 B 釜的 1/3）！温度偏离 0.1°C 量化台阶时，比例项几乎没反应（只变 0.12% 功率），全靠积分慢慢攒上 50 分钟才把油温推上去，过头后再花 50 分钟反向退回来——一来一回正好 120 分钟！</p>
          <p><b>应对</b>：把 A 釜面板 <b><code>P</code> 从 <code>82.5</code> 调低到 <code>38</code></b>，把比例刚度提高 2 倍以上，慢波立刻被压平（见左图绿虚线）。</p>
        </div>
      </div>

      {df_to_html(osc_df)}
    </div>
  </div>
</section>

<!-- ===================== TAB 2: Hybrid 联合模型升温验证 ===================== -->
<section id="t2" class="sec">
  <div class="kpi-grid">
    <div class="kpi">
      <div class="t">留出实验 1：10/25-26 A釜全程升温</div>
      <div class="v">RMSE 降至 0.765°C</div>
      <div class="s">相比 V14 (2.81°C)、Claude (2.03°C)、Antigravity (1.97°C)，误差直接砍掉 <b>61%</b></div>
    </div>
    <div class="kpi">
      <div class="t">留出实验 3：10/18-19 恒温+注气冲击</div>
      <div class="v">A: 0.793°C | B: 1.036°C</div>
      <div class="s">全场唯一同时稳住前段初值、又精准捕捉 t=138m 高压 CO₂ 注气掉温的模型</div>
    </div>
    <div class="kpi">
      <div class="t">留出实验 4：10/26 20→90°C 两段升温</div>
      <div class="v">RMSE = 1.105°C</div>
      <div class="s">实测峰值超调 3.23°C，Hybrid 预测 3.48°C（误差仅 0.25°C）</div>
    </div>
    <div class="kpi">
      <div class="t">为什么联合模型更准？</div>
      <div class="v">吸收两家全部物理长板</div>
      <div class="s">Antigravity(20~30s纯延迟 + 15m前缀校准) + Claude(压力耦合 + 注气dP/dt + Numba)</div>
    </div>
  </div>

  <div class="drawer open">
    <button class="drawer-head" onclick="tog(this)">
      <span class="left"><span class="pill p-teal">眼见为实</span> 4 份从未参与训练的独立留出升温/注气实验曲线盲测对比图</span>
      <span class="chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <div class="callout">
        <b>为什么说这张图证明了“联合模型推荐的 PID 值得信任”？</b><br>
        因为所有预测都是在<b>前 15 分钟初始化之后彻底断开实测温度反馈</b>、让模型自己跑完后面 225 分钟的升温爬坡、过冲回落和中途注气掉温。<b>红实线（★ Hybrid 联合模型）</b>在 10/25-26 大升温、10/18-19 注气冷冲击、10/26 90°C 升温上都紧贴<b>黑实线（实测釜温）</b>，全面优于旧版 V14、单独 Claude 和单独 Antigravity。
      </div>
      <div class="img-box">
        <img src="{img_hyb}" onclick="lb(this.src)" alt="Hybrid联合模型升温曲线盲测">
        <div class="img-cap">图 2：4 份独立留出实验升温与注气曲线盲测对比（黑实线=实测，红实线=Hybrid联合模型，绿虚线=单独Antigravity，蓝点划线=单独Claude）</div>
      </div>
      {df_to_html(hyb_df)}
    </div>
  </div>

  <div class="drawer">
    <button class="drawer-head" onclick="tog(this)">
      <span class="left"><span class="pill p-blue">补充对比</span> 展开查看 Claude 与 Antigravity 两套原始方案的四联综合对比图</span>
      <span class="chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <div class="img-box">
        <img src="{img_ov}" onclick="lb(this.src)" alt="四联对比图">
        <div class="img-cap">图 3：两套独立方案在比例带换算常数 (0.933 vs 0.938)、釜内主时间常数 (A≈12m, B≈28m) 上的高度一致性</div>
      </div>
    </div>
  </div>
</section>

<!-- ===================== TAB 3: 黄金 PID 与现场症状诊断器 ===================== -->
<section id="t3" class="sec">
  <div class="drawer open">
    <button class="drawer-head" onclick="tog(this)">
      <span class="left"><span class="pill p-teal">现场速查工具</span> 交互式“温控症状诊断与面板 P / I / D 调参计算器”</span>
      <span class="chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <div class="diag-panel">
        <div class="diag-grid">
          <div>
            <label>① 选择你要调的反应釜</label>
            <select id="d-kettle" onchange="runDiag()">
              <option value="A">低压 A 釜（当前 82.5 / 1716 / 343.2 / 80%）</option>
              <option value="B">高压 B 釜（当前 27.2 / 1565 / 313.0 / 100%）</option>
            </select>
          </div>
          <div>
            <label>② 你现在看到的主要问题是什么？</label>
            <select id="d-sym" onchange="runDiag()">
              <option value="gold">通用最优目标：恒温死锁 ±0.1°C + 注气后最快恢复</option>
              <option value="slow120">平衡后出现慢速正弦波动（周期 1.5~2.5 小时，±0.3~0.5°C）</option>
              <option value="fast40">刚升到目标/常压未注气时出现 30~50 分钟规则正弦振荡</option>
              <option value="shock">注气冷冲击后恢复太慢，或者回温冲过头太大</option>
            </select>
          </div>
          <div>
            <label>③ 当前压力状态</label>
            <select id="d-press" onchange="runDiag()">
              <option value="high">已注高压 CO₂（5 ~ 16 MPa 反应状态）</option>
              <option value="zero">常压未注气（0 MPa 预热平衡阶段）</option>
            </select>
          </div>
        </div>
        <div id="diag-out" class="callout teal" style="margin-bottom:0"></div>
      </div>
    </div>
  </div>

  <div class="drawer open">
    <button class="drawer-head" onclick="tog(this)">
      <span class="left"><span class="pill p-blue">双模型联合黄金推荐表</span> 直接填入触摸屏的参数 &amp; 注气前 3 分钟预热技巧</span>
      <span class="chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      <div class="tbl-wrap">
        <table class="data-tbl">
          <thead>
            <tr>
              <th>反应釜</th><th>原来面板 (P / I / D / 上限)</th><th>★ 推荐黄金面板 (P / I / D / 上限)</th>
              <th>稳态 RMSE 改善 (双模型)</th><th>注气恢复至 ±0.1°C 时间改善</th><th>物理原理一句话</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><b>低压 A 釜</b></td>
              <td><code>82.5 / 1716 / 343.2 / 80%</code></td>
              <td><b><code>38.0 / 1500 / 375.0 / 80%</code></b><br><small>(安全范围 P:35~42, I:1400~1716)</small></td>
              <td>Antigravity: 0.091 → <b>0.045°C</b><br>Claude: 0.012 → <b>0.004°C</b> (100%达标)</td>
              <td>Antigravity: 118.5m → <b>60.2m</b> (快1小时)<br>Claude: 60.3m → <b>32.7m</b> (快一半)</td>
              <td>P 砍半以上把 Kp 与 Ki 同时放大 2.2 倍，彻底压平 120min 慢波，D=0.25I 防注气回温过冲</td>
            </tr>
            <tr>
              <td><b>高压 B 釜</b><br><small>(高压反应段)</small></td>
              <td><code>27.2 / 1565 / 313.0 / 100%</code></td>
              <td><b><code>14.0 / 1350 / 300.0 / 100%</code></b><br><small>(安全范围 P:13~16, I:1250~1500)</small></td>
              <td>Antigravity: 0.040 → <b>0.034°C</b><br>Claude: 0.068 → <b>0.050°C</b> (100%达标)</td>
              <td>Antigravity: 96.3m → <b>54.8m</b> (快42m)<br>Claude: 115.2m → <b>42.5m</b> (快73m)</td>
              <td>高压 CO₂ 换热阻尼大，收紧 P 到 14 可大幅加快注气回温且不振荡</td>
            </tr>
            <tr style="background:#fffbeb">
              <td><b>高压 B 釜</b><br><small>(0 MPa 常压未注气)</small></td>
              <td><code>27.2 / 1565 / 313.0 / 100%</code></td>
              <td>若常压段出现 44m 正弦波，临时用：<br><b><code>34.0 / 1800 / 400.0</code></b>（或直接注气）</td>
              <td>消除 10/6 实测 44min 周期 ±0.8°C 振荡</td>
              <td>—</td>
              <td>常压空气换热慢，放宽 P 增大阻尼即可立即消振；注完高压气后换回 14/1350/300</td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="callout amber">
        <b>★ 不改硬件让注气恢复再快一倍的“注气前 3 分钟预热油浴”实操法</b>：<br>
        1. 准备开阀注气<b>前 2～3 分钟</b>，把触摸屏上的设定温度 <code>SP</code> 临时调高 <b><code>+2.0 °C</code></b>（如 80.0 → 82.0°C），让油浴提前升温 3~5°C（釜内因热滞后几乎不变）；<br>
        2. <b>开阀注气！</b> 冷 CO₂ 进釜瞬间正好撞上已预热的油浴，掉温深度减半；<br>
        3. <b>关阀瞬间立刻把 <code>SP</code> 改回原目标值（80.0°C）</b>。
      </div>

      <div class="img-box">
        <img src="{img_gold}" onclick="lb(this.src)" alt="双模型黄金PID对比图">
        <div class="img-cap">图 4：当前面板 vs 黄金推荐面板（A: 38/1500/375，B: 14/1350/300）在 Antigravity 与 Claude 两套模型下的注气恢复与 ±0.1°C 稳态同台检验</div>
      </div>
    </div>
  </div>
</section>

<!-- ===================== TAB 4: 完整数据表与源码 ===================== -->
<section id="t4" class="sec">
  <div class="drawer open">
    <button class="drawer-head" onclick="tog(this)">
      <span class="left"><span class="pill p-blue">数据表</span> 双模型联合寻优 Top-12 面板 (P, I, D) 完整评分明细表</span>
      <span class="chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body">
      {df_to_html(gold_df)}
    </div>
  </div>

  <div class="drawer">
    <button class="drawer-head" onclick="tog(this)">
      <span class="left"><span class="pill p-red">源码 1</span> reproduce_oscillations.py —— 平衡后规则正弦振荡反演与波形复现脚本</span>
      <span class="chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body"><pre class="code-view">{codes['reproduce_oscillations.py']}</pre></div>
  </div>

  <div class="drawer">
    <button class="drawer-head" onclick="tog(this)">
      <span class="left"><span class="pill p-teal">源码 2</span> hybrid_thermal_model.py —— 融合 Claude 与 Antigravity 的 Hybrid 联合模型与升温盲测</span>
      <span class="chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body"><pre class="code-view">{codes['hybrid_thermal_model.py']}</pre></div>
  </div>

  <div class="drawer">
    <button class="drawer-head" onclick="tog(this)">
      <span class="left"><span class="pill p-amber">源码 3</span> joint_hybrid_optimizer.py —— 双模型联合黄金 PID 寻优与注气预热仿真</span>
      <span class="chip">点击折叠 / 展开</span>
    </button>
    <div class="drawer-body"><pre class="code-view">{codes['joint_hybrid_optimizer.py']}</pre></div>
  </div>
</section>

</main>

<div id="lb" onclick="this.style.display='none'"><img id="lb-img" src="" alt="全屏预览"></div>

<script>
function sw(id, btn) {{
  document.querySelectorAll('.sec').forEach(s => s.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
}}
function tog(btn) {{
  btn.parentElement.classList.toggle('open');
}}
function allD(open) {{
  document.querySelectorAll('.sec.active .drawer').forEach(d => open ? d.classList.add('open') : d.classList.remove('open'));
}}
function flatAll() {{
  document.querySelectorAll('.sec').forEach(s => s.classList.add('active'));
  document.querySelectorAll('.drawer').forEach(d => d.classList.add('open'));
}}
function lb(src) {{
  document.getElementById('lb-img').src = src;
  document.getElementById('lb').style.display = 'flex';
}}

function runDiag() {{
  const k = document.getElementById('d-kettle').value;
  const sym = document.getElementById('d-sym').value;
  const pr = document.getElementById('d-press').value;
  const out = document.getElementById('diag-out');
  let htmlText = '';
  if (k === 'A') {{
    if (sym === 'fast40') {{
      htmlText = `<b>【低压 A 釜 · 30~45 分钟规则正弦振荡诊断】</b><br>` +
        `• <b>病因</b>：升温刚到平衡点时二阶热滞后引起的欠阻尼阻尼波（如 10月6日 Case 2）。<br>` +
        `• <b>推荐设置</b>：<b>P = 42.0</b>（比 82.5 调低，但别低于 35），<b>I = 1500</b>，<b>D = 375</b>（加大微分刹车，快速衰减正弦波）。`;
    }} else if (sym === 'slow120') {{
      htmlText = `<b>【低压 A 釜 · 1.5~2.5 小时慢速正弦波动诊断】</b><br>` +
        `• <b>病因</b>：当前 <code>P = 82.5</code> 太大（倒数后 Kp 仅 1.21 %/°C），面对 0.1°C 量化台阶比例项无力，沦为 2 小时周期纯积分慢波（如 9/18-19 与 10/5）。<br>` +
        `• <b>调参方向</b>：<b>把 P 和 I 都调低！</b>直接改为 <b>P = 38.0，I = 1400 ~ 1500，D = 350 ~ 375</b>，慢波会直接压平在 ±0.1°C 内。`;
    }} else {{
      htmlText = `<b>【低压 A 釜 · 黄金通用推荐（稳态 ±0.1°C + 注气快恢复）】</b><br>` +
        `• <b>直接填入面板</b>：<b>比例 P = 38.0</b>，<b>积分 I = 1500</b>，<b>微分 D = 375.0</b>，<b>输出功率 = 80%</b>。<br>` +
        `• <b>预期效果</b>：两套模型交叉验证稳态 RMSE 降至 0.004~0.045°C（100% 落在 ±0.1°C 内），注气恢复时间缩短约 50%；配合注气前 3 分钟临时 SP +2°C 预热效果更佳。`;
    }}
  }} else {{
    if (sym === 'fast40' || pr === 'zero') {{
      htmlText = `<b>【高压 B 釜 · 常压未注气 / 40~45 分钟规则正弦振荡诊断】</b><br>` +
        `• <b>病因</b>：未注高压气时釜内换热慢、滞后大，原 <code>P = 27.2</code> 略显激进导致自激正弦波（如 10月6日 Case 1，周期 44 分钟）。<br>` +
        `• <b>调参方向</b>：常压预热段把 <b>P 往高调到 32 ~ 36，I 往高调到 1800，D = 400</b> 可立刻消振；一旦注完 5~15 MPa 高压 CO₂，换热变快后即可切回高压黄金值 <b>P = 14.0, I = 1350, D = 300</b>。`;
    }} else if (sym === 'shock') {{
      htmlText = `<b>【高压 B 釜 · 高压注气冷冲击快速恢复】</b><br>` +
        `• <b>直接填入面板</b>：<b>比例 P = 14.0</b>，<b>积分 I = 1350 ~ 1500</b>，<b>微分 D = 300.0</b>，<b>输出功率 = 100%</b>。<br>` +
        `• <b>防过冲提示</b>：若注气后回温冲过头超过 0.5°C，把 <code>I</code> 略调高到 <code>1700 ~ 2000</code>、<code>D</code> 保持 <code>350</code> 即可；注气前 3 分钟把 SP 临时 +2°C 预热油浴可使掉温减半。`;
    }} else {{
      htmlText = `<b>【高压 B 釜 · 高压反应段黄金通用推荐（稳态 ±0.1°C + 注气快恢复）】</b><br>` +
        `• <b>直接填入面板</b>：<b>比例 P = 14.0</b>，<b>积分 I = 1350</b>，<b>微分 D = 300.0</b>，<b>输出功率 = 100%</b>。<br>` +
        `• <b>预期效果</b>：稳态 RMSE 降至 0.034~0.050°C（100% 落在 ±0.1°C 内），注气恢复时间从 96~115 分钟缩短至 42~55 分钟。`;
    }}
  }}
  out.innerHTML = htmlText;
}}
runDiag();
</script>
</body>
</html>
"""

out_root = os.path.join(ROOT, '平衡后正弦振荡复现与联合模型调参报告.html')
out_comp_local = os.path.join(COMP_LOCAL, '平衡后正弦振荡复现与联合模型调参报告.html')
out_comp_repo = os.path.join(COMP_REPO, '平衡后正弦振荡复现与联合模型调参报告.html')

for p in (out_root, out_comp_local, out_comp_repo):
    with open(p, 'w', encoding='utf-8') as f:
        f.write(html_doc)
    print('Wrote:', p, os.path.getsize(p))

shutil.copyfile(__file__, os.path.join(COMP_LOCAL, 'build_oscillation_and_hybrid_html.py'))
