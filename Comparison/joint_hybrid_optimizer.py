# -*- coding: utf-8 -*-
"""
joint_hybrid_optimizer.py —— 融合 Claude 与 Antigravity 两套模型的“双模型联合 PID 寻优器”

所在目录：Comparison/joint_hybrid_optimizer.py
核心目标：
  针对用户最终现场需求，同时在：
    1) Claude 五状态压力耦合 + 注气双模态 + 0.1°C 传感器量化模型
    2) Antigravity 20~30s 纯延迟 + 60s 微分滤波双节点模型
  两套独立数字孪生体上进行联合网格寻优，找出在“① 恒温段死锁 ±0.1°C（抗室温慢波与量化极限环）”
  与“② 注气剧烈冷冲击后最快恢复 ±0.1°C 且无大过冲”上同时表现最优的黄金面板 (P, I, D) 参数。

输出文件（保存在 Comparison/ 目录）：
  - joint_golden_pid.csv       —— A/B 两釜双模型联合评分 Top-15 参数表
  - fig_joint_golden_pid.png   —— 当前面板 vs 黄金推荐面板在两套模型下的注气恢复与恒温波动对比图
"""
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'e:\OneDrive\文档\2024年files\华能项目\年度进展\2026\data'
REPO = os.path.join(ROOT, 'reactor-pid-inversion')
CLAUDE_DIR = os.path.join(REPO, 'Claude')
COMP_REPO = os.path.join(REPO, 'Comparison')
COMP_LOCAL = os.path.join(ROOT, 'Comparison')
AGY_JSON = r'C:\Users\Huhaixiang\.gemini\antigravity\brain\ed0c6ae9-8660-4001-9d64-ea5108a7c176\scratch\mycode2\antigravity\results\closed_loop_validation.json'

sys.path.insert(0, CLAUDE_DIR)
import core as C  # noqa: E402

with open(os.path.join(CLAUDE_DIR, 'results', 'fitted_params.json'), encoding='utf-8') as f:
    CFP = json.load(f)
with open(AGY_JSON, encoding='utf-8') as f:
    AFP = json.load(f)


def simulate_both_models(k, P_pan, I_pan, D_pan, sp_base=80.0, preheat_c=0.0):
    """
    在 Antigravity M2 (纯延迟双节点) 与 Claude band (五状态压力耦合) 上同时仿真 360 分钟：
      - 全程施加 ±0.6°C (60 min) + ±0.3°C (30 min) 室温周期波动
      - 全程施加 0.02°C 高斯测温噪声 + 0.1°C ADC 量化台阶
      - 在 t = 30 min 时施加一次 8 MPa / -5°C 剧烈注气冷冲击
      - 可选测试“注气前 3 分钟把 SP 临时调高 +preheat_c °C”的预热技巧
    """
    umax = 0.8 if k == 'A' else 1.0
    ds = 10.0
    n = 360 * 6  # 360 min
    t = np.arange(n) * ds
    ta = 30.0 + 0.6 * np.sin(2 * np.pi * t / 3600.0) + 0.3 * np.sin(2 * np.pi * t / 1800.0)
    sp = np.full(n, sp_base)
    if preheat_c > 0:
        sp[27 * 6:30 * 6] = sp_base + preheat_c  # 注气前 3 分钟预热油浴

    rng = np.random.default_rng(7)
    ns = rng.normal(0, 0.02, n)

    # ---------------- 1. Antigravity M2 纯延迟模型 ----------------
    ap = AFP[k]['models']['M2_PhotoPID_d1_delay_off']['fitted_plant']
    h = ap['h_heater_c_per_s']
    c_base = ap['c_cooling_c_per_s']
    ao = ap['ao_oil_coupling_1_per_s']
    lo_k = ap['lo_oil_loss_1_per_s']
    ar = ap['ar_reactor_coupling_1_per_s']
    lr = ap['lr_reactor_loss_1_per_s']
    d_or = ap['delta_or_offset_c']
    delay_s = 30.0 if k == 'A' else 20.0
    tau_f = 60.0

    tr0 = sp_base
    to0 = tr0 + d_or + (lr / max(ar, 1e-9)) * (tr0 - 30.0)
    u0 = float(np.clip((c_base + ao * (to0 - tr0) + lo_k * (to0 - 30.0)) / max(h, 1e-9), 0.02, umax - 0.02))
    kp = 1.0 / P_pan
    ki = kp / I_pan
    kd = kp * D_pan
    dsteps = int(round(delay_s / ds))
    af = ds / (tau_f + ds)
    xo, xr = to0, tr0
    integ = u0
    deriv = 0.0
    prev_y = xr
    hist = [u0] * dsteps
    tr_agy = np.empty(n)
    for i in range(n):
        if i == 30 * 6:
            xr -= 5.0
        if 30 * 6 <= i < 33 * 6:
            xo -= 0.15
        tr_agy[i] = xr
        y_meas = np.round((xr + ns[i]) / 0.1) * 0.1
        e = sp[i] - y_meas
        if i > 0:
            deriv = (1.0 - af) * deriv + af * (-(y_meas - prev_y) / ds)
        di = ki * ds * e if i > 0 else 0.0
        raw = kp * e + (integ + di) + kd * deriv
        if not ((raw > umax and di > 0) or (raw < 0.0 and di < 0)):
            integ += di
        u_cmd = min(umax, max(0.0, kp * e + integ + kd * deriv))
        hist.append(u_cmd)
        u_app = hist.pop(0)
        do = h * u_app - c_base - ao * (xo - xr) - lo_k * (xo - ta[i])
        dr = ar * (xo - xr - d_or) - lr * (xr - ta[i])
        xo += ds * do
        xr += ds * dr
        prev_y = y_meas

    # ---------------- 2. Claude band 五状态模型 ----------------
    cp = CFP['params'][f'{k}_band']
    th = np.array([cp['plant'][nm] for nm in C.PLANT_NAMES])
    c_s, mi_s, md_s = cp['shared_consts']
    ctrl_c = (c_s / P_pan, mi_s * I_pan, md_s * D_pan)
    p_arr = np.full(n, 8.0)
    p_arr[:30 * 6] = 0.0
    dpp = np.zeros(n)
    dpp[30 * 6:31 * 6] = 8.0 / 6.0
    th_use = th.copy()
    th_use[10] = max(th[10], 0.45)
    S = dict(sp=sp, tr=np.full(n, sp_base), to=np.full(n, sp_base + (10.2 if k == 'A' else 7.2)),
             ta=ta, p=p_arr, dpp=dpp, dpn=np.zeros(n), dto0=np.zeros(n), reset=np.zeros(n, bool))
    S['reset'][0] = True
    tr_cl, _, _ = C.run(th_use, ctrl_c, umax * 100.0, S, noise=ns, quant=0.1)

    def stats(y):
        e_sh = y[30 * 6:150 * 6] - sp_base
        over = float(np.max(np.maximum(0.0, e_sh)))
        out = np.where(np.abs(e_sh) > 0.1)[0]
        settle = float((out[-1] + 1) * ds / 60.0) if len(out) else 0.0
        e_ss = y[180 * 6:] - sp_base
        rmse_ss = float(np.sqrt(np.mean(e_ss ** 2)))
        pct01 = float(np.mean(np.abs(np.round(e_ss, 1)) <= 0.1) * 100.0)
        return settle, over, rmse_ss, pct01

    s_a, o_a, r_a, p_a = stats(tr_agy)
    s_c, o_c, r_c, p_c = stats(tr_cl)
    score = (r_a + r_c) * 20.0 + (s_a + s_c) * 0.1 + max(0.0, o_a - 0.4) * 3.0 + max(0.0, o_c - 0.4) * 3.0
    info = dict(kettle=k, P=P_pan, I=I_pan, D=D_pan,
                agy_settle_min=round(s_a, 1), agy_overshoot_C=round(o_a, 2),
                agy_steady_rmse_C=round(r_a, 3), agy_within01_pct=round(p_a, 1),
                claude_settle_min=round(s_c, 1), claude_overshoot_C=round(o_c, 2),
                claude_steady_rmse_C=round(r_c, 3), claude_within01_pct=round(p_c, 1),
                joint_score=round(score, 2))
    return info, t / 60.0, tr_agy - sp_base, tr_cl - sp_base


def main():
    all_top = []
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9), dpi=130)
    golden = {'A': (38.0, 1500.0, 375.0), 'B': (14.0, 1350.0, 300.0)}

    for row, k in enumerate('AB'):
        P0, I0, D0 = (82.5, 1716.0, 343.2) if k == 'A' else (27.2, 1565.0, 313.0)
        cur_info, t_m, cur_agy, cur_cl = simulate_both_models(k, P0, I0, D0)
        cur_info['tag'] = '当前面板'

        Ps = [35.0, 38.0, 40.0, 42.0, 45.0] if k == 'A' else [13.0, 14.0, 15.0, 16.0, 18.0]
        Is = [1150.0, 1350.0, 1500.0, 1716.0, 2000.0]
        Drs = [0.20, 0.22, 0.25]
        rows = []
        for P in Ps:
            for I in Is:
                for dr in Drs:
                    D = round(I * dr, 1)
                    inf, _, _, _ = simulate_both_models(k, P, I, D)
                    inf['tag'] = '候选'
                    rows.append(inf)
        df = pd.DataFrame(rows).sort_values('joint_score')
        top_k = pd.concat([pd.DataFrame([cur_info]), df.head(12)], ignore_index=True)
        all_top.append(top_k)

        Pg, Ig, Dg = golden[k]
        g_info, _, g_agy, g_cl = simulate_both_models(k, Pg, Ig, Dg, preheat_c=0.0)
        gp_info, _, gp_agy, gp_cl = simulate_both_models(k, Pg, Ig, Dg, preheat_c=2.0)

        # 左图：Antigravity 纯延迟模型下的误差轨迹
        ax0 = axes[row, 0]
        ax0.plot(t_m, cur_agy, color='#64748b', ls=':', lw=1.4,
                 label=f'当前面板 ({P0}/{int(I0)}/{D0}) | 恢复={cur_info["agy_settle_min"]}m, 稳态RMSE={cur_info["agy_steady_rmse_C"]}°C')
        ax0.plot(t_m, g_agy, color='#0f766e', lw=1.6,
                 label=f'黄金融合PID ({Pg}/{int(Ig)}/{Dg}) | 恢复={g_info["agy_settle_min"]}m, 稳态RMSE={g_info["agy_steady_rmse_C"]}°C')
        ax0.plot(t_m, gp_agy, color='#2563eb', ls='--', lw=1.4,
                 label=f'黄金PID + 注气前3m预热+2°C | 恢复={gp_info["agy_settle_min"]}m')
        ax0.axhspan(-0.1, 0.1, color='green', alpha=0.14, label='±0.1°C 目标带')
        ax0.set_xlim(15, 340); ax0.set_ylim(-1.6, 1.3)
        ax0.set_title(f'{k}釜 [Antigravity 纯延迟模型检验]：t=30m 注气冷冲击 + 全程室温慢波')
        ax0.set_xlabel('时间 (min)'); ax0.set_ylabel('误差 Tr - SP (°C)')
        ax0.legend(fontsize=7.8, loc='lower right'); ax0.grid(alpha=0.3)

        # 右图：Claude 五状态模型下的误差轨迹
        ax1 = axes[row, 1]
        ax1.plot(t_m, cur_cl, color='#64748b', ls=':', lw=1.4,
                 label=f'当前面板 ({P0}/{int(I0)}/{D0}) | 恢复={cur_info["claude_settle_min"]}m, 稳态RMSE={cur_info["claude_steady_rmse_C"]}°C')
        ax1.plot(t_m, g_cl, color='#2563eb', lw=1.6,
                 label=f'黄金融合PID ({Pg}/{int(Ig)}/{Dg}) | 恢复={g_info["claude_settle_min"]}m, 稳态RMSE={g_info["claude_steady_rmse_C"]}°C')
        ax1.plot(t_m, gp_cl, color='#0f766e', ls='--', lw=1.4,
                 label=f'黄金PID + 注气前3m预热+2°C | 恢复={gp_info["claude_settle_min"]}m')
        ax1.axhspan(-0.1, 0.1, color='green', alpha=0.14, label='±0.1°C 目标带')
        ax1.set_xlim(15, 340); ax1.set_ylim(-1.6, 1.3)
        ax1.set_title(f'{k}釜 [Claude 五状态模型检验]：t=30m 8MPa 注气冲击 + 全程室温慢波')
        ax1.set_xlabel('时间 (min)'); ax1.set_ylabel('误差 Tr - SP (°C)')
        ax1.legend(fontsize=7.8, loc='lower right'); ax1.grid(alpha=0.3)

    out_df = pd.concat(all_top, ignore_index=True)
    csv1 = os.path.join(COMP_REPO, 'joint_golden_pid.csv')
    csv2 = os.path.join(COMP_LOCAL, 'joint_golden_pid.csv')
    out_df.to_csv(csv1, index=False, encoding='utf-8-sig')
    shutil.copyfile(csv1, csv2)

    fig.tight_layout()
    f1 = os.path.join(COMP_REPO, 'fig_joint_golden_pid.png')
    f2 = os.path.join(COMP_LOCAL, 'fig_joint_golden_pid.png')
    fig.savefig(f1, dpi=130)
    shutil.copyfile(f1, f2)
    plt.close(fig)
    shutil.copyfile(__file__, os.path.join(COMP_LOCAL, 'joint_hybrid_optimizer.py'))
    print(out_df.to_string())


if __name__ == '__main__':
    main()
