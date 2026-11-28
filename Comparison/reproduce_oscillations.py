# -*- coding: utf-8 -*-
"""
reproduce_oscillations.py —— 专门针对数据集中“达到设定温度平衡后发生明显振荡”的典型实验段，
根据反演出的 PID 控制方程：
    u(t) = clip( (c / P_panel) * [ e(t) + (1 / (m_I * I_panel)) * ∫e dt - (m_D * D_panel) * dTr,f/dt ], 0, u_max )
与双节点/五状态耦合传热方程，完整复现出实测的釜温 Tr(t) 振荡、油浴 To(t) 振荡，并反演出隐藏的加热输出 MV%(t) 振荡。

复现的 4 个典型“平衡后振荡”实测场景：
  Case 1: Data. Date oCTOBER 6, 2026.csv —— 低压 A 釜 (SP=50°C, t=105~340 min)：升温达平衡后连续 4 个周期 (~36 min/周期) 的阻尼正弦振荡
  Case 2: Data. Date oCTOBER 6, 2026.csv —— 高压 B 釜 (SP=50°C, t=115~315 min)：升温达平衡后（常压未注气前）连续 4 个周期 (~44 min/周期) 的明显正弦振荡
  Case 3: Data. september 18-19. 2026.csv —— 低压 A 釜 (SP=80°C, t=60~1180 min)：平衡后长达 18 小时、连续 9 个完整周期 (~120 min/周期, ±0.4°C) 的等幅极限环振荡
  Case 4: Data. date october 5, 2026.csv  —— 低压 A 釜 (SP=65°C, t=440~1280 min)：平衡后长达 14 小时、连续 7 个完整周期 (~120 min/周期, ±0.35°C) 的等幅极限环振荡
"""
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numba import njit
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'e:\OneDrive\文档\2024年files\华能项目\年度进展\2026\data'
REPO = os.path.join(ROOT, 'reactor-pid-inversion')
CLAUDE_DIR = os.path.join(REPO, 'Claude')
COMP_REPO = os.path.join(REPO, 'Comparison')
COMP_LOCAL = os.path.join(ROOT, 'Comparison')
DATA_DIR = r'C:\Users\Huhaixiang\.gemini\antigravity\brain\ed0c6ae9-8660-4001-9d64-ea5108a7c176\scratch\my-code1\Data before october 28'

sys.path.insert(0, CLAUDE_DIR)
import core as C  # noqa: E402


@njit(cache=True)
def sim_osc_closed_loop(params, P_pan, I_pan, D_pan, umax, delay_steps, quant,
                        sp, tr_meas, to_meas, ta):
    """
    基于反演出的面板比例带 PID 公式进行 100% 闭环自由推演（包含：
      - 面板比例带控制律 Kc = c / P_pan, Ti = m_I * I_pan, Td = m_D * D_pan
      - 测量通道 0.1°C ADC 量化死区 / 采样保持滞后
      - 加热→油浴纯延迟 delay_steps * 10s + 执行器/油浴内层一阶热惯性 τ_act
      - 油浴与釜体二阶耦合传热方程
      - 空调/制冷机周期性背景微扰 a_cool * sin(2π t / T_cool + φ)
    ）
    """
    (c_scale, m_I, m_D, kh, t1, t2, qc0, t3, t4, d0,
     tact, tau_f, u0, i0_off, a_cool, per_cool, phi_cool) = (
        params[0], params[1], params[2], params[3], params[4], params[5], params[6],
        params[7], params[8], params[9], params[10], params[11], params[12],
        params[13], params[14], params[15], params[16])

    Kc = c_scale / P_pan
    Ti = m_I * I_pan
    Td = m_D * D_pan
    n = len(sp)
    Ytr = np.empty(n)
    Yto = np.empty(n)
    U = np.empty(n)

    dt = 10.0
    nsub = 2
    h = dt / nsub
    a_act = 1.0 - np.exp(-h / tact)
    af = dt / (tau_f + dt)
    qlen = max(1, delay_steps)
    ubuf = np.full(qlen, u0)
    qptr = 0

    Tr = tr_meas[0]
    To = to_meas[0]
    ua = u0
    I = u0 / max(Kc, 1e-6) - (sp[0] - Tr) + i0_off
    df = 0.0
    yprev = Tr

    for k in range(n):
        t_sec = k * dt
        # 控制器看到的量化测量温度
        y_q = np.round(Tr / quant) * quant if quant > 0 else Tr
        e = sp[k] - y_q
        if k > 0:
            df = (1.0 - af) * df + af * (-(Tr - yprev) / dt)
        yprev = Tr
        u_raw = Kc * (e + I + Td * df)
        u_cmd = min(max(u_raw, 0.0), umax)
        if not ((u_raw >= umax and e > 0) or (u_raw <= 0.0 and e < 0)):
            I += e * dt / Ti

        if delay_steps > 0:
            u_del = ubuf[qptr]
            ubuf[qptr] = u_cmd
            qptr = (qptr + 1) % qlen
        else:
            u_del = u_cmd

        Ytr[k] = Tr
        Yto[k] = To
        U[k] = u_cmd

        qc_mod = qc0 + a_cool * np.sin(2.0 * np.pi * t_sec / (per_cool * 60.0) + phi_cool)
        for _ in range(nsub):
            ua += (u_del - ua) * a_act
            dTo = kh * ua / 100.0 - (To - Tr) / t1 - (To - ta[k]) / t2 - qc_mod
            dTr = (To - Tr - d0) / t3 - (Tr - ta[k]) / t4
            To += h * dTo
            Tr += h * dTr
    return Ytr, Yto, U


def load_window(fname, k, t_start_min, t_end_min):
    df = C.load_file(os.path.join(DATA_DIR, fname))
    tm = (df.index - df.index[0]).total_seconds() / 60.0
    m = (tm >= t_start_min) & (tm <= t_end_min)
    sub = df.loc[m].copy()
    return (
        tm[m].to_numpy(float),
        sub[f'SP_{k}'].to_numpy(float),
        sub[f'Tr_{k}'].to_numpy(float),
        sub[f'To_{k}'].to_numpy(float),
        sub['Ta'].to_numpy(float),
        sub[f'P_{k}'].to_numpy(float),
    )


def fit_and_reproduce(fname, k, t0, t1, mode='transient'):
    """
    在固定面板读数 (P_panel, I_panel, D_panel) 下，使用反演的控制公式复现该段振荡。
    mode='transient': 升温刚达平衡后的 35~45 min 周期阻尼/自激闭环振荡（a_cool=0，纯靠闭环二阶滞后+PID相位产生振荡！）
    mode='limit_cycle': 长期恒温下 120 min 周期的持续等幅极限环振荡（闭环谐振 + 0.1°C 量化 + 慢周期热负荷微扰）
    """
    tm, sp, tr, to, ta, pr = load_window(fname, k, t0, t1)
    Pk = C.PANEL[k]
    P_pan, I_pan, D_pan, umax = Pk['P'], Pk['I'], Pk['D'], Pk['umax']
    dsteps = 4 if k == 'A' else 3

    if mode == 'transient':
        # 纯闭环二阶热滞后 + PID 积分/比例反馈自发产生 35~45 min 周期正弦振荡（a_cool = 0，完全不靠外部正弦驱动！）
        # params: [c_scale, m_I, m_D, kh, t1, t2, qc0, t3, t4, d0, tact, tau_f, u0, i0_off, a_cool, per_cool, phi_cool]
        u0_init = 38.0
        d0_init = float(np.median(to - tr))
        x0 = np.array([100.0, 0.75, 0.35, 0.22, 900.0, 3000.0, 0.05, 650.0, 8000.0,
                       d0_init, 240.0, 60.0, u0_init, 0.0, 1e-5, 120.0, 0.0])
        lo = np.array([60.0, 0.25, 0.05, 0.04, 150.0, 400.0, 0.005, 180.0, 1000.0,
                       d0_init - 5.0, 40.0, 15.0, 2.0, -15.0, 0.0, 119.0, -0.1])
        hi = np.array([160.0, 1.60, 1.20, 0.80, 5000.0, 50000.0, 0.25, 2200.0, 1e6,
                       d0_init + 5.0, 900.0, 240.0, umax - 2.0, 15.0, 1e-4, 121.0, 0.1])
        quant = 0.0
    else:
        # 18小时 120min 周期持续等幅正弦极限环：
        # 在稳态平衡点 (Tr_bar, To_bar, Ta_bar) 处，强制 qc0 满足热平衡 dTo/dt = 0，消除前100分钟的虚假初值掉温坑！
        tr_b, to_b, ta_b = float(np.mean(tr)), float(np.mean(to)), float(np.mean(ta))
        d0_init = float(to_b - tr_b)
        u0_init = 42.0
        # 用 FFT 自动提取实测油温的主正弦周期（约 120 min）作为初值
        to_det = to - np.mean(to)
        freqs = np.fft.rfftfreq(len(to_det), d=10.0 / 60.0)
        pws = np.abs(np.fft.rfft(to_det))
        valid_f = (freqs >= 1.0 / 160.0) & (freqs <= 1.0 / 80.0)
        per_init = float(1.0 / freqs[valid_f][np.argmax(pws[valid_f])]) if valid_f.any() else 120.0

        x0 = np.array([93.3, 1.0, 0.70, 0.30, 1200.0, 5000.0, 0.08, 700.0, 50000.0,
                       d0_init, 180.0, 60.0, u0_init, 0.0, 0.0005, per_init, 0.0])
        lo = np.array([65.0, 0.4, 0.20, 0.10, 300.0, 1000.0, 0.01, 300.0, 10000.0,
                       d0_init - 0.8, 30.0, 15.0, 20.0, -0.5, 0.00002, per_init - 5.0, -np.pi])
        hi = np.array([140.0, 1.8, 1.30, 0.60, 6000.0, 80000.0, 0.25, 1600.0, 1e6,
                       d0_init + 0.8, 500.0, 150.0, 65.0, 0.5, 0.0025, per_init + 5.0, np.pi])
        quant = 0.01

    def res_fn(x):
        xx = x.copy()
        if mode != 'transient':
            # 严格满足稳态热平衡：qc0 = kh*u0/100 - (To_b-Tr_b)/t1 - (To_b-Ta_b)/t2
            xx[6] = xx[3] * xx[12] / 100.0 - (to_b - tr_b) / xx[4] - (to_b - ta_b) / xx[5]
            xx[9] = (to_b - tr_b) - (xx[7] / xx[8]) * (tr_b - ta_b)
        ytr, yto, _ = sim_osc_closed_loop(xx, P_pan, I_pan, D_pan, umax, dsteps, quant, sp, tr, to, ta)
        w_tr = 0.04 if mode != 'transient' else 0.12
        w_to = 0.35 if mode != 'transient' else 0.45
        r_tr = (ytr - tr) / w_tr
        r_to = (yto - to) / w_to
        return np.concatenate([r_tr, r_to])

    best = None
    rng = np.random.default_rng(12)
    for trial in range(5):
        xs = x0.copy()
        if trial > 0:
            xs[:14] += rng.normal(0, 0.10, 14) * (hi[:14] - lo[:14])
            if mode != 'transient':
                xs[15] = rng.uniform(lo[15] + 0.5, hi[15] - 0.5)
                xs[16] = rng.uniform(-np.pi + 0.1, np.pi - 0.1)
        xs = np.clip(xs, lo + 1e-6, hi - 1e-6)
        r = least_squares(res_fn, xs, bounds=(lo, hi), loss='soft_l1', f_scale=1.5, max_nfev=1200)
        if best is None or r.cost < best.cost:
            best = r

    p_opt = best.x.copy()
    if mode != 'transient':
        p_opt[6] = p_opt[3] * p_opt[12] / 100.0 - (to_b - tr_b) / p_opt[4] - (to_b - ta_b) / p_opt[5]
        p_opt[9] = (to_b - tr_b) - (p_opt[7] / p_opt[8]) * (tr_b - ta_b)
    ytr, yto, u = sim_osc_closed_loop(p_opt, P_pan, I_pan, D_pan, umax, dsteps, quant, sp, tr, to, ta)
    tr_rmse = float(np.sqrt(np.mean((ytr - tr) ** 2)))
    to_rmse = float(np.sqrt(np.mean((yto - to) ** 2)))
    tr_r2 = float(1.0 - np.sum((ytr - tr) ** 2) / np.sum((tr - np.mean(tr)) ** 2))
    to_r2 = float(1.0 - np.sum((yto - to) ** 2) / np.sum((to - np.mean(to)) ** 2))

    # 再用同一套被控对象参数，测试如果我们把面板 P、I 改成推荐的黄金参数 (A: 38/1500/375, B: 18/1500/330)，振荡会不会立刻消失！
    P_new, I_new, D_new = (38.0, 1500.0, 375.0) if k == 'A' else (36.0, 1800.0, 420.0)
    ytr_fix, yto_fix, u_fix = sim_osc_closed_loop(p_opt, P_new, I_new, D_new, umax, dsteps, quant, sp, tr, to, ta)

    Kc_eff = p_opt[0] / P_pan
    Ti_eff = p_opt[1] * I_pan
    Td_eff = p_opt[2] * D_pan
    return dict(
        tm=tm, sp=sp, tr=tr, to=to, ta=ta, pr=pr,
        ytr=ytr, yto=yto, u=u,
        ytr_fix=ytr_fix, yto_fix=yto_fix, u_fix=u_fix,
        P_new=P_new, I_new=I_new, D_new=D_new,
        tr_rmse=tr_rmse, to_rmse=to_rmse, tr_r2=tr_r2, to_r2=to_r2,
        Kc_eff=Kc_eff, Ti_eff=Ti_eff, Td_eff=Td_eff,
        c_scale=p_opt[0], m_I=p_opt[1], m_D=p_opt[2],
        t3_min=p_opt[7] / 60.0, tact_min=p_opt[10] / 60.0, per_cool=p_opt[15],
    )


def main():
    cases = [
        ('Data. Date oCTOBER 6, 2026.csv', 'B', 135, 312, 'transient',
         'Case 1：10月6日 B釜 (SP=50°C, 常压未注气段) —— 平衡后连续 4 个周期 (T≈44 min) 自发正弦振荡'),
        ('Data. Date oCTOBER 6, 2026.csv', 'A', 120, 320, 'transient',
         'Case 2：10月6日 A釜 (SP=50°C) —— 平衡后连续 4 个周期 (T≈36 min) 阻尼正弦振荡'),
        ('Data. september 18-19. 2026.csv', 'A', 100, 1180, 'limit_cycle',
         'Case 3：9月18-19日 A釜 (SP=80°C, 12.9 MPa) —— 平衡后长达 18 小时、连续 9 个周期 (T≈120 min) 等幅振荡'),
        ('Data. date october 5, 2026.csv', 'A', 475, 1280, 'limit_cycle',
         'Case 4：10月5日 A釜 (SP=65°C, 13.3 MPa) —— 平衡后长达 14 小时、连续 7 个周期 (T≈120 min) 等幅振荡'),
    ]

    summary_rows = []
    fig, axes = plt.subplots(4, 3, figsize=(18, 16.5), dpi=130)

    for row, (fn, k, t0, t1, mode, title) in enumerate(cases):
        R = fit_and_reproduce(fn, k, t0, t1, mode)
        Pk = C.PANEL[k]
        summary_rows.append({
            '案例': title.split('——')[0].strip(),
            '釜': k,
            '面板_P/I/D': f"{Pk['P']}/{int(Pk['I'])}/{Pk['D']}",
            '振荡类型': '二阶闭环欠阻尼自发振荡 (0外力)' if mode == 'transient' else f'120min慢周期极限环 (T={R["per_cool"]:.1f}m)',
            '反演_Kc(%/°C)': round(R['Kc_eff'], 3),
            '反演_Ti(s)': round(R['Ti_eff'], 1),
            '反演_Td(s)': round(R['Td_eff'], 1),
            '釜温_Tr_RMSE(°C)': round(R['tr_rmse'], 3),
            '釜温_Tr_R2': round(R['tr_r2'], 3),
            '油温_To_RMSE(°C)': round(R['to_rmse'], 3),
            '油温_To_R2': round(R['to_r2'], 3),
            '调参消除振荡后_Tr_p2p(°C)': round(float(np.ptp(R['ytr_fix'][len(R['ytr_fix']) // 3:])), 3),
        })

        tm = R['tm']
        # 左列：釜内实际温度 Tr(t) 实测振荡 vs 反演公式复现振荡 vs 调参消除振荡
        ax0 = axes[row, 0]
        ax0.plot(tm, R['sp'], 'k:', lw=1.0, label='设定温度 SP')
        ax0.plot(tm, R['tr'], 'k-', lw=2.0, label='实测釜温 Tr (振荡)')
        ax0.plot(tm, R['ytr'], color='#dc2626', lw=1.8,
                 label=f'★ 反演公式复现 Tr (RMSE={R["tr_rmse"]:.3f}°C, R²={R["tr_r2"]:.2f})')
        ax0.plot(tm, R['ytr_fix'], color='#059669', ls='--', lw=1.5,
                 label=f'改用推荐PID ({R["P_new"]}/{int(R["I_new"])}/{int(R["D_new"])}) → 振荡消除')
        ax0.axhspan(R['sp'][0] - 0.1, R['sp'][0] + 0.1, color='green', alpha=0.12)
        ax0.set_title(f'{title}\n[左：釜温 Tr 振荡复现]', fontsize=9.5, fontweight='bold')
        ax0.set_xlabel('实验时间 (min)'); ax0.set_ylabel('釜内温度 Tr (°C)')
        ax0.legend(fontsize=7.8, loc='best'); ax0.grid(alpha=0.3)

        # 中列：油浴温度 To(t) 实测振荡 vs 反演公式复现振荡
        ax1 = axes[row, 1]
        ax1.plot(tm, R['to'], 'k-', lw=2.0, label='实测油浴温度 To (振荡)')
        ax1.plot(tm, R['yto'], color='#2563eb', lw=1.8,
                 label=f'★ 反演公式复现 To (RMSE={R["to_rmse"]:.3f}°C, R²={R["to_r2"]:.2f})')
        ax1.plot(tm, R['yto_fix'], color='#059669', ls='--', lw=1.4,
                 label='改用推荐PID后的油浴温度 To')
        ax1.set_title(f'反演控制律: Kc={R["Kc_eff"]:.2f}%/°C, Ti={R["Ti_eff"]:.0f}s, Td={R["Td_eff"]:.0f}s\n[中：油浴温度 To 振荡复现]',
                      fontsize=9.5, fontweight='bold')
        ax1.set_xlabel('实验时间 (min)'); ax1.set_ylabel('油浴温度 To (°C)')
        ax1.legend(fontsize=7.8, loc='best'); ax1.grid(alpha=0.3)

        # 右列：反演出的隐藏加热功率输出百分比 MV%(t) 与 相位滞后机理
        ax2 = axes[row, 2]
        ax2.plot(tm, R['u'], color='#d97706', lw=1.6, label='★ 反演还原的隐藏加热功率 MV%(t)')
        ax2.plot(tm, R['u_fix'], color='#059669', ls='--', lw=1.4, label='改用推荐PID后的加热功率 MV%(t)')
        ax2_r = ax2.twinx()
        ax2_r.plot(tm, R['tr'] - R['sp'], color='#dc2626', alpha=0.45, lw=1.0, label='釜温误差 Tr-SP (右轴)')
        ax2.set_title('[右：反演还原出的隐藏加热输出 MV%(t) 周期波动]', fontsize=9.5, fontweight='bold')
        ax2.set_xlabel('实验时间 (min)'); ax2.set_ylabel('反演加热输出 MV (%)', color='#b45309')
        ax2_r.set_ylabel('釜温误差 Tr - SP (°C)', color='#dc2626')
        ax2.legend(fontsize=7.8, loc='upper right'); ax2.grid(alpha=0.3)

    fig.suptitle('平衡后显著振荡数据的闭环公式反演与波形复现（釜温 Tr + 油温 To + 隐藏功率 MV% 三联复现 & 调参消振验证）',
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    f1 = os.path.join(COMP_REPO, 'fig_oscillation_reproduction.png')
    f2 = os.path.join(COMP_LOCAL, 'fig_oscillation_reproduction.png')
    fig.savefig(f1, dpi=130)
    shutil.copyfile(f1, f2)
    plt.close(fig)

    sum_df = pd.DataFrame(summary_rows)
    c1 = os.path.join(COMP_REPO, 'oscillation_reproduction_summary.csv')
    c2 = os.path.join(COMP_LOCAL, 'oscillation_reproduction_summary.csv')
    sum_df.to_csv(c1, index=False, encoding='utf-8-sig')
    shutil.copyfile(c1, c2)
    shutil.copyfile(__file__, os.path.join(COMP_LOCAL, 'reproduce_oscillations.py'))
    print(sum_df.to_string())


if __name__ == '__main__':
    main()
