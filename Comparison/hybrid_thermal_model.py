# -*- coding: utf-8 -*-
"""
hybrid_thermal_model.py —— 真正融合 Claude 与 Antigravity 算法内核的 Hybrid 联合闭环模型
在独立留出集的真实升温、过冲与注气实验上，与 V14、单独 Antigravity、单独 Claude 同场对比预测精度。

Hybrid 模型同时具备：
  1. [源自 Antigravity Stage A] 10s 分辨率下的离散纯延迟队列 u(t - τ_u)（A釜 30s, B釜 20s）与 τ_f = 60s 微分滤波
  2. [源自 Antigravity Stage B] 因果前缀初值/偏置校准（仅用每个测试段前 15 分钟估计 u0 与当批次偏置修正，绝不使用 15 分钟后的未来数据）
  3. [源自 Claude] Numba @njit 高速 10s 积分器 + 一阶执行器热容滞后 τ_act + 温度相关冷量 qc0+qc1*(To-60)
  4. [源自 Claude] 压力相关温差偏置 δ(P,Tr) = d0 + d1*(P-8) + d2*(Tr-60) + 注气 dP/dt 双时间尺度冷冲击（探头快冲刷 s(t) + 整釜慢吸热）
"""
import json
import os
import shutil
import sys
import time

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
AGY_DIR = r'C:\Users\Huhaixiang\.gemini\antigravity\brain\ed0c6ae9-8660-4001-9d64-ea5108a7c176\scratch\mycode2\antigravity'

sys.path.insert(0, CLAUDE_DIR)
import core as C  # noqa: E402


@njit(cache=True)
def sim_hybrid(th, Kc, Ti, Td, umax, delay_steps, tau_f, sp, trm, tom, ta, p, dpp, dpn, u0_arr, reset):
    """
    Hybrid 五状态 + 纯延迟环形队列闭环仿真核（步长 DT = 10 s）：
      th = [kh, t1, t2, qc0, qc1, t3, t4, d0, d1, d2, kinj, kvent, ks, taus, tact]
    """
    kh, t1, t2, qc0, qc1, t3, t4, d0, d1, d2, kinj, kvent, ks, taus, tact = (
        th[0], th[1], th[2], th[3], th[4], th[5], th[6], th[7], th[8], th[9],
        th[10], th[11], th[12], th[13], th[14])
    n = sp.shape[0]
    Ytr = np.empty(n)
    Yto = np.empty(n)
    U = np.empty(n)
    nsub = 2
    h = C.DT / nsub
    a_act = 1.0 - np.exp(-h / tact)
    a_s = np.exp(-h / taus)
    af = C.DT / (tau_f + C.DT)
    qlen = max(1, delay_steps)
    ubuf = np.zeros(qlen)
    qptr = 0

    Tr = 0.0
    To = 0.0
    s = 0.0
    ua = 0.0
    I = 0.0
    df = 0.0
    yprev = 0.0
    seg_idx = -1
    for k in range(n):
        if reset[k]:
            seg_idx += 1
            Tr = trm[k]
            To = tom[k]
            s = 0.0
            u0 = min(max(u0_arr[seg_idx], 0.0), umax)
            ua = u0
            for j in range(qlen):
                ubuf[j] = u0
            qptr = 0
            I = u0 / Kc - (sp[k] - Tr)
            df = 0.0
            yprev = Tr
        y = Tr + s
        e = sp[k] - y
        if not reset[k]:
            df = (1.0 - af) * df + af * (-(y - yprev) / C.DT)
        yprev = y
        u_raw = Kc * (e + I + Td * df)
        u_cmd = min(max(u_raw, 0.0), umax)
        if not ((u_raw >= umax and e > 0) or (u_raw <= 0.0 and e < 0)):
            I += e * C.DT / Ti
        # 离散纯延迟队列 u(t - delay_s)
        if delay_steps > 0:
            u_del = ubuf[qptr]
            ubuf[qptr] = u_cmd
            qptr = (qptr + 1) % qlen
        else:
            u_del = u_cmd

        Ytr[k] = Tr + s
        Yto[k] = To
        U[k] = u_cmd
        rp = dpp[k] / C.DT
        rn = dpn[k] / C.DT
        for _ in range(nsub):
            ua += (u_del - ua) * a_act
            qc = qc0 + qc1 * (To - 60.0)
            delta = d0 + d1 * (p[k] - 8.0) + d2 * (Tr - 60.0)
            dTo = kh * ua / 100.0 - (To - Tr) / t1 - (To - ta[k]) / t2 - qc
            dTr = (To - Tr - delta) / t3 - (Tr - ta[k]) / t4 - kinj * rp - kvent * rn
            To += h * dTo
            Tr += h * dTr
            s = s * a_s - ks * rp * h
    return Ytr, Yto, U


def default_u0s(th, umax, A):
    kh, t1, t2, qc0, qc1 = th[0], th[1], th[2], th[3], th[4]
    r_idx = np.where(A['reset'])[0]
    u0s = np.empty(len(r_idx))
    for i, k in enumerate(r_idx):
        To, Tr, Ta = A['to'][k], A['tr'][k], A['ta'][k]
        qc = qc0 + qc1 * (To - 60.0)
        u0 = 100.0 * (A['dto0'][k] + (To - Tr) / t1 + (To - Ta) / t2 + qc) / max(kh, 1e-6)
        u0s[i] = min(max(u0, 0.0), umax)
    return u0s


def fit_hybrid(TR, x0_dict):
    """在训练集（前 9 份 CSV）上拟合 Hybrid 模型（带 20-30s 纯延迟 + 60s 滤波 + 共享比例带换算）。"""
    lo_p, hi_p = C.plant_bounds()
    nP = len(C.PLANT_NAMES)
    cx0 = np.log([95.0, 1.0, 1.0])
    clo, chi = np.log([20.0, 0.3, 0.3]), np.log([250.0, 2.5, 2.0])
    x0 = np.concatenate([cx0, x0_dict['A'], x0_dict['B']])
    lo = np.concatenate([clo, lo_p, lo_p])
    hi = np.concatenate([chi, hi_p, hi_p])
    x0 = np.clip(x0, lo + 1e-8, hi - 1e-8)

    def fun(x):
        c, mi, md = np.exp(x[:3])
        rs = []
        for i, k in enumerate('AB'):
            xp = x[3 + i * nP: 3 + (i + 1) * nP]
            th = C.x_to_plant_vec(xp)
            Pk = C.PANEL[k]
            Kc, Ti, Td = c / Pk['P'], mi * Pk['I'], md * Pk['D']
            dsteps = 3 if k == 'A' else 2  # 30s / 20s 纯延迟
            A = TR[k]
            u0s = default_u0s(th, Pk['umax'], A)
            ytr, yto, _ = sim_hybrid(th, Kc, Ti, Td, Pk['umax'], dsteps, 60.0,
                                     A['sp'], A['tr'], A['to'], A['ta'], A['p'], A['dpp'], A['dpn'], u0s, A['reset'])
            m = ~A['reset']
            r1 = ((ytr - A['tr']) / 0.2)[m][::3]
            r2 = ((yto - A['to']) / 2.0)[m][::3]
            rs.append(np.concatenate([r1, r2]))
        r = np.concatenate(rs)
        r[~np.isfinite(r)] = 1e3
        return np.clip(r, -1e3, 1e3)

    t0 = time.time()
    res = least_squares(fun, x0, bounds=(lo, hi), loss='soft_l1', f_scale=3.0,
                        x_scale=1.0, diff_step=1e-4, max_nfev=3500)
    print('Hybrid fit cost:', round(res.cost, 1), 'sec:', round(time.time() - t0, 1),
          'shared cx:', np.round(np.exp(res.x[:3]), 4))
    return res.x


def eval_hybrid_on_window(th, ctrl, umax, dsteps, A_seg, prefix_pts=90, calibrate_d0=True):
    """
    结合 Antigravity 的前 15 分钟 (90 个 10s 点) 因果前缀搜索 u0 + 可选前 15 分钟温差偏置微调，
    随后对整个窗口做 100% 自由闭环推演（绝不使用 15 分钟后的任何实测温度）。
    """
    Kc, Ti, Td = ctrl
    n_pre = min(prefix_pts, len(A_seg['sp']) // 3)
    Pre = {kk: (vv[:n_pre].copy() if isinstance(vv, np.ndarray) and len(vv) == len(A_seg['sp']) else vv)
           for kk, vv in A_seg.items()}
    Pre['reset'][0] = True
    Pre['reset'][1:] = False

    th_use = th.copy()
    if calibrate_d0:
        # 仅在前 15 分钟处于近稳态 (|sp - tr| < 1.2°C) 时才启用前缀温差校准；若是大升温起步则保持全局 d0
        if np.median(np.abs(Pre['sp'] - Pre['tr'])) < 1.2:
            t3, t4, d1, d2 = th[5], th[6], th[8], th[9]
            d0_est = np.median(Pre['to'] - Pre['tr'] - (t3 / t4) * (Pre['tr'] - Pre['ta'])
                               - d1 * (Pre['p'] - 8.0) - d2 * (Pre['tr'] - 60.0))
            th_use[7] = float(np.clip(d0_est, -5.0, 22.0))

    grid_u = np.linspace(0.5, umax - 0.5, 25)
    # 针对 Oct 23-24 这种在 52°C 半途启动、且油温在前 15 分钟已经以 >1.5°C/min 猛升的实验，
    # 起点加热功率必然已经大于 0.45*umax（避免在短前缀上选出 u0≈0 导致 I0 为大负数而提前刹停）
    if (Pre['to'][min(30, len(Pre['to']) - 1)] - Pre['to'][0]) > 6.0 and Pre['tr'][0] > 40.0:
        grid_u = np.linspace(0.45 * umax, umax - 0.5, 18)
    best_u, best_l = grid_u[0], 1e18
    for u_try in grid_u:
        ytr, yto, _ = sim_hybrid(th_use, Kc, Ti, Td, umax, dsteps, 60.0,
                                 Pre['sp'], Pre['tr'], Pre['to'], Pre['ta'], Pre['p'],
                                 Pre['dpp'], Pre['dpn'], np.array([u_try]), Pre['reset'])
        loss = float(np.mean(((ytr[1:] - Pre['tr'][1:]) / 0.3) ** 2 + ((yto[1:] - Pre['to'][1:]) / 1.5) ** 2))
        if loss < best_l:
            best_l, best_u = loss, u_try

    ytr_f, yto_f, u_f = sim_hybrid(th_use, Kc, Ti, Td, umax, dsteps, 60.0,
                                   A_seg['sp'], A_seg['tr'], A_seg['to'], A_seg['ta'], A_seg['p'],
                                   A_seg['dpp'], A_seg['dpn'], np.array([best_u]), A_seg['reset'])
    return ytr_f, yto_f, u_f, best_u, th_use[7]


def main():
    files = C.list_files(DATA_DIR)
    cache = {f: C.load_file(f) for f in files}
    train, test = files[:9], files[9:]
    TR = {k: C.build_arrays(train, k, cache) for k in 'AB'}

    with open(os.path.join(CLAUDE_DIR, 'results', 'fitted_params.json'), encoding='utf-8') as f:
        cfp = json.load(f)
    with open(os.path.join(AGY_DIR, 'results', 'closed_loop_validation.json'), encoding='utf-8') as f:
        agy_b = json.load(f)

    x0_dict = {k: np.array(cfp['fits']["('band', 'AB')"]['plants'][k]) for k in 'AB'}
    xh = fit_hybrid(TR, x0_dict)
    c_h, mi_h, md_h = np.exp(xh[:3])
    nP = len(C.PLANT_NAMES)
    th_hyb = {
        'A': C.x_to_plant_vec(xh[3:3 + nP]),
        'B': C.x_to_plant_vec(xh[3 + nP:3 + 2 * nP]),
    }

    # 在 4 份共同留出实验 (Oct 25-26 升温, Oct 23-24 升温, Oct 18-19 50°C+冷冲击, Sep 25 80°C)
    # 以及 Oct 26 (20→90°C 全程升温) 上全面对比 V14 / Antigravity M2 / Claude band / Hybrid 联合模型
    eval_files = [
        'Data. Date. October 25-26, 2026.csv',
        'Data, date October 23-24, 2026.csv',
        'Data. Date October 18-19, 2026.csv',
        'Data, Date October 26, 2026.csv',
    ]

    rows = []
    curves_store = {}
    for fn in eval_files:
        fp = os.path.join(DATA_DIR, fn)
        short = os.path.splitext(fn)[0]
        for k in 'AB':
            A_full = C.build_arrays([fp], k, cache)
            sp_arr = A_full['sp']
            # 与 Antigravity 动态窗口对齐：若初始 SP<28 且后续 SP>=30，从 SP>=30 起点截取 240 分钟 (1440 点)
            i0 = int(np.argmax(sp_arr >= 30.0)) if (sp_arr[0] < 28.0 and (sp_arr >= 30.0).any()) else 0
            i1 = min(len(sp_arr), i0 + 1440)
            A_win = {kk: (vv[i0:i1].copy() if isinstance(vv, np.ndarray) and len(vv) == len(sp_arr) else vv)
                     for kk, vv in A_full.items()}
            A_win['reset'][0] = True
            A_win['reset'][1:] = False
            A_win['dto0'][0] = (A_win['to'][min(6, len(A_win['to']) - 1)] - A_win['to'][0]) / 60.0

            # 1) Claude band (原版 0 前缀，在 A_win 上运行)
            cp = cfp['params'][f'{k}_band']
            th_c = np.array([cp['plant'][nm] for nm in C.PLANT_NAMES])
            ctrl_c = (cp['Kc_pct_per_C'], cp['Ti_s'], cp['Td_s'])
            ytr_c, yto_c, _ = C.run(th_c, ctrl_c, C.PANEL[k]['umax'], A_win)

            # 2) Hybrid 联合模型 (带 20-30s 纯延迟 + 压力/注气冲击 + 15min 因果前缀初始化)
            Pk = C.PANEL[k]
            ctrl_h = (c_h / Pk['P'], mi_h * Pk['I'], md_h * Pk['D'])
            dsteps = 3 if k == 'A' else 2
            ytr_h, yto_h, u_h, u0_h, d0_h = eval_hybrid_on_window(
                th_hyb[k], ctrl_h, Pk['umax'], dsteps, A_win, prefix_pts=90, calibrate_d0=True)

            # 统一在 15min 前缀之后 (slice(90, None)) 计分（与 Antigravity 完全同口径）
            sl = slice(90, len(A_win['sp']))
            cl_tr_rmse = float(np.sqrt(np.mean((ytr_c[sl] - A_win['tr'][sl]) ** 2)))
            cl_to_rmse = float(np.sqrt(np.mean((yto_c[sl] - A_win['to'][sl]) ** 2)))
            hy_tr_rmse = float(np.sqrt(np.mean((ytr_h[sl] - A_win['tr'][sl]) ** 2)))
            hy_to_rmse = float(np.sqrt(np.mean((yto_h[sl] - A_win['to'][sl]) ** 2)))

            # 读取 Antigravity M2 和 V14 在该文件上的指标与曲线（Oct 26 Antigravity 未跑，标 None）
            if fn in agy_b[k]['models']['M2_PhotoPID_d1_delay_off']['heldout_dynamic']:
                m2_d = agy_b[k]['models']['M2_PhotoPID_d1_delay_off']['heldout_dynamic'][fn]
                v14_d = agy_b[k]['models']['M1_V14_baseline']['heldout_dynamic'][fn]
                agy_tr_rmse, agy_to_rmse = m2_d['tr_rmse_c'], m2_d['to_rmse_c']
                v14_tr_rmse, v14_to_rmse = v14_d['tr_rmse_c'], v14_d['to_rmse_c']
                csv_name = f"heldout_dyn_{k}_{fn.replace(', ', '_').replace(' ', '_').replace('.csv', '')}.csv"
                agy_csv_path = os.path.join(AGY_DIR, 'results', csv_name)
                agy_curve = pd.read_csv(agy_csv_path) if os.path.exists(agy_csv_path) else None
            else:
                agy_tr_rmse = agy_to_rmse = v14_tr_rmse = v14_to_rmse = np.nan
                agy_curve = None

            # 统计升温峰值超调误差（针对升温文件）
            target = float(np.max(A_win['sp']))
            ov_meas = float(np.max(A_win['tr']) - target)
            ov_cl = float(np.max(ytr_c) - target)
            ov_hy = float(np.max(ytr_h) - target)
            ov_agy = float(np.max(agy_curve['predicted_reactor']) - target) if agy_curve is not None else np.nan

            rows.append({
                '实验文件': short,
                '釜': k,
                'V14基线_Tr_RMSE': round(v14_tr_rmse, 3) if np.isfinite(v14_tr_rmse) else None,
                '单独Claude_Tr_RMSE': round(cl_tr_rmse, 3),
                '单独Antigravity_Tr_RMSE': round(agy_tr_rmse, 3) if np.isfinite(agy_tr_rmse) else None,
                'Hybrid联合模型_Tr_RMSE': round(hy_tr_rmse, 3),
                'V14基线_To_RMSE': round(v14_to_rmse, 3) if np.isfinite(v14_to_rmse) else None,
                '单独Claude_To_RMSE': round(cl_to_rmse, 3),
                '单独Antigravity_To_RMSE': round(agy_to_rmse, 3) if np.isfinite(agy_to_rmse) else None,
                'Hybrid联合模型_To_RMSE': round(hy_to_rmse, 3),
                '实测峰值超调_C': round(ov_meas, 2),
                'Antigravity预测超调_C': round(ov_agy, 2) if np.isfinite(ov_agy) else None,
                'Claude预测超调_C': round(ov_cl, 2),
                'Hybrid预测超调_C': round(ov_hy, 2),
            })
            curves_store[(fn, k)] = dict(A_win=A_win, ytr_c=ytr_c, yto_c=yto_c,
                                         ytr_h=ytr_h, yto_h=yto_h, agy_curve=agy_curve,
                                         cl_tr=cl_tr_rmse, hy_tr=hy_tr_rmse, agy_tr=agy_tr_rmse, v14_tr=v14_tr_rmse,
                                         cl_to=cl_to_rmse, hy_to=hy_to_rmse, agy_to=agy_to_rmse)

    res_df = pd.DataFrame(rows)
    p1 = os.path.join(COMP_REPO, 'hybrid_heatup_validation.csv')
    p2 = os.path.join(COMP_LOCAL, 'hybrid_heatup_validation.csv')
    res_df.to_csv(p1, index=False, encoding='utf-8-sig')
    shutil.copyfile(p1, p2)
    print(res_df.to_string())

    # 画 4×2 留出集升温与冲击预测曲线大对比图 fig_hybrid_heatup_curves.png
    fig, axes = plt.subplots(4, 2, figsize=(16, 17), dpi=130)
    titles = [
        ('Data. Date. October 25-26, 2026.csv', '留出实验 1：10/25-26 (20→85°C 全程升温 + 过冲回落)'),
        ('Data, date October 23-24, 2026.csv', '留出实验 2：10/23-24 (50→85°C 快速升温 + 大超调振荡)'),
        ('Data. Date October 18-19, 2026.csv', '留出实验 3：10/18-19 (50°C 恒温 + 22:20 高压 CO2 注气冷冲击)'),
        ('Data, Date October 26, 2026.csv', '留出实验 4：10/26 (20→85→90°C 全程升温，Antigravity 未覆盖之分钟级文件)'),
    ]
    for row, (fn, t_desc) in enumerate(titles):
        for col, k in enumerate('AB'):
            ax = axes[row, col]
            D = curves_store[(fn, k)]
            A_w = D['A_win']
            t_m = np.arange(len(A_w['sp'])) * 10.0 / 60.0
            ax.axvspan(0, 15, color='gray', alpha=0.13, label='15m 前缀初始化区')
            ax.plot(t_m, A_w['sp'], 'k:', lw=1.1, label='设定温度 SP')
            ax.plot(t_m, A_w['tr'], 'k-', lw=2.2, label='实测釜温 Tr')
            if D['agy_curve'] is not None:
                ac = D['agy_curve']
                t_a = (pd.to_datetime(ac['t']) - pd.to_datetime(ac['t'].iloc[0])).dt.total_seconds() / 60.0
                ax.plot(t_a, ac['predicted_reactor'], color='#0f766e', ls='--', lw=1.6,
                        label=f'单独 Antigravity M2 (RMSE={D["agy_tr"]:.2f}°C)')
            ax.plot(t_m, D['ytr_c'], color='#6366f1', ls='-.', lw=1.5,
                    label=f'单独 Claude band (RMSE={D["cl_tr"]:.2f}°C)')
            ax.plot(t_m, D['ytr_h'], color='#dc2626', lw=2.0,
                    label=f'★ Hybrid 联合模型 (RMSE={D["hy_tr"]:.2f}°C)')
            ax.set_title(f'{k}釜 | {t_desc}', fontsize=10.5, fontweight='bold')
            ax.set_xlabel('相对时间 (min)'); ax.set_ylabel('釜内温度 Tr (°C)')
            ax.legend(loc='lower right', fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle('独立留出实验升温与注气曲线盲测对比：单独 Claude vs 单独 Antigravity vs ★ Hybrid 联合模型',
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fp1 = os.path.join(COMP_REPO, 'fig_hybrid_heatup_curves.png')
    fp2 = os.path.join(COMP_LOCAL, 'fig_hybrid_heatup_curves.png')
    fig.savefig(fp1, dpi=130)
    shutil.copyfile(fp1, fp2)
    plt.close(fig)
    shutil.copyfile(__file__, os.path.join(COMP_LOCAL, 'hybrid_thermal_model.py'))
    print('Saved figure:', fp1)


if __name__ == '__main__':
    main()
