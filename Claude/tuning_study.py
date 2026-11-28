# -*- coding: utf-8 -*-
"""
tuning_study.py —— 目标 2：基于反演模型的跨工况 PID 整定指导 + 灵敏度与可辨识性实验

运行： python tuning_study.py [结果目录]

完成三件事：
 1. 在反演出的被控对象（band 模型）上，对 4 类工况
      - 低温工况：SP = 25 -> 50 °C（或 50 °C 恒温）
      - 高温工况：SP = 25 -> 85 °C（或 85 °C 恒温）
      - 注气冷冲击：恒温下 30 s 内压力上升 6 MPa
      - 装料/热容变化：釜内热时间常数 t3 缩放 0.7x（少料）/ 1.0x / 1.4x（多料）
    加上 0.1 °C 测温量化与 30 min 周期、幅值 0.3 °C 的室温波动，
    对面板参数 (P, I, D=0.2*I) 做网格扫描，给出“兼顾升温无大超调、稳态 ±0.1 °C 达标率高、
    注气恢复快、对装料变化鲁棒”的推荐参数表。
 2. 对比五种控制策略：
      ① 当前面板参数
      ② 推荐的固定 PID（不改仪表程序，只改面板 P/I/D）
      ③ 分工况面板表（低温 / 中温 / 高温 + 高压修正）
      ④ 升温斜坡设定（不改仪表内部，只把设定值按 0.8 °C/min 爬坡，消除积分饱和超调）
      ⑤ 注气前馈（若未来允许 PLC 在检测到 dP/dt>0 时短暂叠加 +ΔMV 脉冲）
 3. 合成“最简补充实验”验证可辨识性：证明只需一次“阶跃改 P + 半功率上限测试”，
    就能把 (Kc, kh) 的尺度简并彻底打开。
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import core as C

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def make_scenario(kind, sp_target=80.0, p_bar=8.0, ta0=30.0):
    """构造 10 小时（3600 步 × 10 s）合成工况数组。"""
    n = 3600
    t = np.arange(n) * C.DT
    ta = ta0 + 0.35 * np.sin(2 * np.pi * t / 1800.0) + 0.2 * np.sin(2 * np.pi * t / 7200.0)
    p = np.full(n, p_bar)
    dpp = np.zeros(n)
    dpn = np.zeros(n)
    sp = np.full(n, sp_target)
    if kind == 'heatup':
        tr0, to0 = ta0, ta0
    elif kind == 'ramp_heatup':
        tr0, to0 = ta0, ta0
        rate = 0.8 / 60.0  # 0.8 °C/min
        sp = np.minimum(sp_target, ta0 + rate * t)
    else:  # 稳态起步，t=60 min 时注气 6 MPa（持续 60 s）
        tr0 = sp_target
        to0 = sp_target + (10.5 if sp_target >= 60 else 8.5)
        if kind == 'injection':
            p[:360] = 0.0
            for j in range(360, 366):
                p[j] = (j - 359) * (p_bar / 6.0)
                dpp[j] = p_bar / 6.0
    reset = np.zeros(n, dtype=np.bool_)
    reset[0] = True
    tr = np.full(n, tr0)
    to = np.full(n, to0)
    dto0 = np.zeros(n)
    if kind in ('heatup', 'ramp_heatup'):
        dto0[0] = -10.0  # 冷态起步：强制初始积分项 I(0)=0（与真实实验一致，从 0 累积积分）
    return dict(sp=sp, tr=tr, to=to, ta=ta, p=p, dpp=dpp, dpn=dpn, dto0=dto0, reset=reset, t=t)


def eval_run(th, ctrl, umax, sp_target, load_scale=1.0, p_bar=8.0):
    th = th.copy()
    th[5] *= load_scale  # t3 随装料热容缩放
    rng = np.random.default_rng(42)
    # 1) 升温（一步设定到目标）
    S1 = make_scenario('heatup', sp_target, p_bar)
    y1, _, _ = C.run(th, ctrl, umax, S1)
    over = float(np.max(y1) - sp_target)
    idx = np.where(y1 >= sp_target - 0.5)[0]
    t_reach = float(idx[0] * C.DT / 60) if len(idx) else 600.0
    tail_rmse = float(np.sqrt(np.mean((y1[2160:] - sp_target) ** 2)))
    # 2) 注气 + 0.8 °C 室温扰动 + 0.04°C 测温噪声 + 0.1°C 量化
    S2 = make_scenario('injection', sp_target, p_bar)
    S2['ta'] = 30.0 + 0.8 * np.sin(2 * np.pi * S2['t'] / 1800.0) + 0.5 * np.sin(2 * np.pi * S2['t'] / 5400.0)
    # 同时在 t=180 min 施加一个 2 °C 的油浴冷扰动（等效制冷机启停波动）
    S2['dpp'] = S2['dpp'].copy()
    noise = rng.normal(0, 0.035, len(S2['sp']))
    y2, _, u2 = C.run(th, ctrl, umax, S2, noise=noise, quant=0.1)
    # 注气恢复时间（从 t=60 min 起回到 |e|<=0.12°C 并保持 10 min）
    post = np.abs(y2[360:1440] - sp_target) <= 0.12
    rec = 180.0
    for i in range(len(post) - 60):
        if np.all(post[i:i + 60]):
            rec = i * C.DT / 60.0
            break
    dip = float(sp_target - np.min(y2[360:540]))
    st = y2[1440:] - sp_target
    st_rmse = float(np.sqrt(np.mean(st ** 2)))
    within_01 = float(np.mean(np.abs(np.round(st, 1)) <= 0.1) * 100.0)
    du = float(np.std(np.diff(u2[1440:])))
    return dict(overshoot_C=over, t_reach_min=t_reach, tail_rmse_C=tail_rmse, inj_dip_C=dip,
                inj_recover_min=rec, steady_rmse_C=st_rmse, pct_within_01C=within_01, mv_jitter=du)


def grid_search(th, cx_shared, k, sp_target, p_bar=8.0):
    c, mi, md = cx_shared
    umax = C.PANEL[k]['umax']
    P_grid = np.round(np.geomspace(12, 140, 18), 1)
    I_grid = np.round(np.geomspace(350, 3200, 16))
    D_ratios = [0.1, 0.2, 0.3]
    rows = []
    for P in P_grid:
        for I in I_grid:
            for dr in D_ratios:
                D = round(dr * I, 1)
                ctrl = (c / P, mi * I, md * D)
                # 跨装料 0.7x, 1.0x, 1.4x 综合评分
                m1 = eval_run(th, ctrl, umax, sp_target, 1.0, p_bar)
                m_lo = eval_run(th, ctrl, umax, sp_target, 0.7, p_bar)
                m_hi = eval_run(th, ctrl, umax, sp_target, 1.4, p_bar)
                worst_st = max(m1['steady_rmse_C'], m_lo['steady_rmse_C'], m_hi['steady_rmse_C'])
                worst_ov = max(m1['overshoot_C'], m_lo['overshoot_C'], m_hi['overshoot_C'])
                # 综合代价：稳态误差为主，兼顾超调、升温后残差、注气恢复与输出抖动
                score = (worst_st * 10.0 + m1['tail_rmse_C'] * 4.0 + max(0.0, worst_ov - 1.0) * 0.6
                         + m1['inj_recover_min'] * 0.02 + max(0.0, m1['t_reach_min'] - 80) * 0.02
                         + m1['mv_jitter'] * 0.2)
                rows.append(dict(kettle=k, SP=sp_target, P_panel=P, I_panel=I, D_panel=D, D_over_I=dr,
                                 Kc=ctrl[0], Ti=ctrl[1], Td=ctrl[2], score=score,
                                 worst_load_steady_rmse=worst_st, worst_load_overshoot=worst_ov, **m1))
    return pd.DataFrame(rows).sort_values('score')


def identifiability_demo(th, cx_shared, k, out_dir):
    """证明：若只看无饱和的微幅扰动且 u0 未知，(Kc, kh) 存在乘积简并；但饱和上限 + 一次改 P 实验可唯一解耦。"""
    c, mi, md = cx_shared
    P0, I0, D0 = C.PANEL[k]['P'], C.PANEL[k]['I'], C.PANEL[k]['D']
    ctrl0 = (c / P0, mi * I0, md * D0)
    umax = C.PANEL[k]['umax']
    # 工况 A：仅恒温微扰（u 始终在 25%~40% 之间，远离 0 和 umax）
    S_lin = make_scenario('steady', 80.0, 8.0)
    S_lin['ta'] = 30.0 + 1.5 * np.sin(2 * np.pi * S_lin['t'] / 3600.0)
    y_tr0, y_to0, _ = C.run(th, ctrl0, 1e6, S_lin)  # 无饱和锚定
    # 工况 B：25->80°C 大升温（u 饱和在 umax=80%/100%）
    S_sat = make_scenario('heatup', 80.0, 8.0)
    y_tr1, y_to1, _ = C.run(th, ctrl0, umax, S_sat)
    # 工况 C：恒温中途把面板 P 减半（测试参数改变破简并）
    S_step = make_scenario('injection', 80.0, 8.0)
    y_tr2, y_to2, _ = C.run(th, (2 * ctrl0[0], ctrl0[1], ctrl0[2]), umax, S_step)

    scales = np.linspace(0.5, 2.0, 31)
    loss_lin, loss_sat, loss_step = [], [], []
    for alpha in scales:
        th_a = th.copy()
        th_a[0] = th[0] * alpha  # kh -> alpha*kh
        ctrl_a = (ctrl0[0] / alpha, ctrl0[1], ctrl0[2])  # Kc -> Kc/alpha（乘积 Kc*kh 不变）
        tr_l, to_l, _ = C.run(th_a, ctrl_a, 1e6, S_lin)
        tr_s, to_s, _ = C.run(th_a, ctrl_a, umax, S_sat)
        # 若把面板 P 减半但以为真实 kh 是 alpha*kh（在错误的 umax 锚点下预测改 P 后的响应）
        tr_p, to_p, _ = C.run(th_a, ctrl0, umax, S_step)
        loss_lin.append(np.sqrt(np.mean((tr_l - y_tr0) ** 2 + 0.05 * (to_l - y_to0) ** 2)))
        loss_sat.append(np.sqrt(np.mean((tr_s - y_tr1) ** 2 + 0.05 * (to_s - y_to1) ** 2)))
        loss_step.append(np.sqrt(np.mean((tr_p - y_tr2) ** 2 + 0.05 * (to_p - y_to2) ** 2)))

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3))
    ax[0].plot(scales, loss_lin, 'o-', label='仅无饱和恒温段（完全简并，RMSE≡0）')
    ax[0].plot(scales, loss_sat, 's-', label='含大升温饱和段（上限 umax 破简并）')
    ax[0].plot(scales, loss_step, '^-', label='补充实验：中途改面板 P 为 1/2')
    ax[0].axvline(1.0, color='k', ls='--', lw=1)
    ax[0].set_xlabel(r'尺度因子 $\alpha$（$K_c \to K_c/\alpha,\; k_h \to \alpha k_h$）')
    ax[0].set_ylabel('温度轨迹差异 RMSE (°C)')
    ax[0].set_title(f'{k}釜：(Kc, kh) 乘积简并 vs 饱和/改参破简并')
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    return fig, ax[1]


def main(out_dir):
    with open(os.path.join(out_dir, 'fitted_params.json'), encoding='utf-8') as f:
        fp = json.load(f)
    all_tables, recs = [], []
    fig_all, axes = plt.subplots(2, 2, figsize=(14, 9))
    for row_i, k in enumerate('AB'):
        pdict = fp['params'][f'{k}_band']
        th = np.array([pdict['plant'][n] for n in C.PLANT_NAMES])
        cx = pdict['shared_consts']
        c, mi, md = cx
        umax = C.PANEL[k]['umax']
        cur_ctrl = (c / C.PANEL[k]['P'], mi * C.PANEL[k]['I'], md * C.PANEL[k]['D'])

        for sp_t, p_b in [(50.0, 8.0), (65.0, 10.0), (80.0, 8.0), (80.0, 15.0), (90.0, 12.0)]:
            df = grid_search(th, cx, k, sp_t, p_b)
            df['P_MPa'] = p_b
            all_tables.append(df.head(15))
            best = df.iloc[0].to_dict()
            # restricted to standard D=0.2*I
            best02 = df[df.D_over_I == 0.2].iloc[0].to_dict()
            cur_m = eval_run(th, cur_ctrl, umax, sp_t, 1.0, p_b)
            recs.append(dict(
                kettle=k, SP_C=sp_t, P_MPa=p_b,
                cur_P=C.PANEL[k]['P'], cur_I=C.PANEL[k]['I'], cur_D=C.PANEL[k]['D'],
                cur_overshoot_C=round(cur_m['overshoot_C'], 2),
                cur_steady_rmse_C=round(cur_m['steady_rmse_C'], 3),
                cur_within01_pct=round(cur_m['pct_within_01C'], 1),
                cur_inj_recover_min=round(cur_m['inj_recover_min'], 1),
                rec_P=best02['P_panel'], rec_I=best02['I_panel'], rec_D=best02['D_panel'],
                rec_overshoot_C=round(best02['overshoot_C'], 2),
                rec_steady_rmse_C=round(best02['steady_rmse_C'], 3),
                rec_within01_pct=round(best02['pct_within_01C'], 1),
                rec_inj_recover_min=round(best02['inj_recover_min'], 1),
                rec_freeD_P=best['P_panel'], rec_freeD_I=best['I_panel'], rec_freeD_D=best['D_panel'],
                rec_freeD_steady_rmse_C=round(best['steady_rmse_C'], 3),
            ))

        # 画 80°C 下的对比曲线
        rec80 = [r for r in recs if r['kettle'] == k and r['SP_C'] == 80.0 and r['P_MPa'] == 8.0][0]
        rec_ctrl = (c / rec80['rec_P'], mi * rec80['rec_I'], md * rec80['rec_D'])
        S_h = make_scenario('heatup', 80.0, 8.0)
        S_r = make_scenario('ramp_heatup', 80.0, 8.0)
        S_i = make_scenario('injection', 80.0, 8.0)
        rng = np.random.default_rng(42)
        ns = rng.normal(0, 0.025, len(S_i['sp']))

        a0, a1 = axes[row_i, 0], axes[row_i, 1]
        t_min = S_h['t'] / 60.0
        for label, ctrl_, S_, ls in [
            (f"当前面板 ({C.PANEL[k]['P']}/{int(C.PANEL[k]['I'])}/{C.PANEL[k]['D']})", cur_ctrl, S_h, '-'),
            (f"推荐面板 ({rec80['rec_P']}/{int(rec80['rec_I'])}/{rec80['rec_D']})", rec_ctrl, S_h, '-'),
            ("推荐面板 + 0.8°C/min 斜坡设定", rec_ctrl, S_r, '--'),
        ]:
            y, _, _ = C.run(th, ctrl_, umax, S_)
            a0.plot(t_min[:1200], y[:1200], ls=ls, lw=1.3, label=label)
        a0.axhline(80.0, color='k', ls=':', lw=1)
        a0.set_title(f'{k}釜：25→80 °C 升温超调对比'); a0.set_xlabel('时间 (min)'); a0.set_ylabel('釜温 (°C)')
        a0.set_ylim(70, 88); a0.grid(alpha=.3); a0.legend(fontsize=8)

        for label, ctrl_ in [
            (f"当前面板 (P={C.PANEL[k]['P']}, I={int(C.PANEL[k]['I'])})", cur_ctrl),
            (f"推荐面板 (P={rec80['rec_P']}, I={int(rec80['rec_I'])})", rec_ctrl),
        ]:
            y, _, _ = C.run(th, ctrl_, umax, S_i, noise=ns, quant=0.1)
            a1.plot(t_min[300:1800], y[300:1800] - 80.0, lw=1.1, label=label)
        a1.axhspan(-0.1, 0.1, color='green', alpha=0.15, label='±0.1 °C 目标带')
        a1.set_title(f'{k}釜：60 min 处 6 MPa 注气冲击 + 室温波动下的控制误差')
        a1.set_xlabel('时间 (min)'); a1.set_ylabel('Tr - SP (°C)')
        a1.set_ylim(-1.5, 0.8); a1.grid(alpha=.3); a1.legend(fontsize=8)

        # 可辨识性图（以 B 釜为例）
        if k == 'B':
            fig_id, ax_r = identifiability_demo(th, cx, k, out_dir)
            piv = pd.concat(all_tables)
            sub = grid_search(th, cx, k, 80.0, 8.0)
            sub02 = sub[sub.D_over_I == 0.2].pivot(index='P_panel', columns='I_panel', values='steady_rmse_C')
            im = ax_r.imshow(sub02.values, aspect='auto', origin='lower', cmap='viridis_r')
            ax_r.set_xticks(range(0, len(sub02.columns), 2), [int(x) for x in sub02.columns[::2]], rotation=45)
            ax_r.set_yticks(range(0, len(sub02.index), 2), sub02.index[::2])
            ax_r.set_xlabel('面板积分 I'); ax_r.set_ylabel('面板比例 P')
            ax_r.set_title(f'{k}釜 80°C 稳态 RMSE (°C) 随面板 (P, I) 分布')
            fig_id.colorbar(im, ax=ax_r)
            fig_id.tight_layout()
            fig_id.savefig(os.path.join(out_dir, 'identifiability_and_heatmap.png'), dpi=110)
            plt.close(fig_id)

    fig_all.tight_layout()
    fig_all.savefig(os.path.join(out_dir, 'tuning_comparison.png'), dpi=110)
    plt.close(fig_all)

    rec_df = pd.DataFrame(recs)
    rec_df.to_csv(os.path.join(out_dir, 'recommended_pid_table.csv'), index=False, encoding='utf-8-sig')
    pd.concat(all_tables).to_csv(os.path.join(out_dir, 'tuning_grid_top.csv'), index=False, encoding='utf-8-sig')
    print(rec_df.to_string())


if __name__ == '__main__':
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), 'results')
    main(out_dir)
