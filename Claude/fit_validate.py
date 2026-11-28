# -*- coding: utf-8 -*-
"""
fit_validate.py —— 目标 1：控制规律反演 + 传热动力学辨识 + 独立留出验证

用法： python fit_validate.py <数据目录> [结果目录]

流程
 1. 15 份 CSV 按开始时间排序；前 9 份（9/18–10/7）训练，后 6 份（10/18–10/26）完全留出。
 2. 在训练集上拟合 4 种“控制规律假设”，每种都同时辨识油浴/釜内传热模型：
      nominal : Kc=100/P(P 为比例带 °C)、Ti=I 秒、Td=D 秒 —— 面板读数直接代入，不拟合控制器
      band    : Kc=c/P, Ti=mi*I, Td=md*D，c/mi/md 由 A、B 两釜共享（两釜联合拟合）
      gain    : Kc=c*P, Ti=mi*I, Td=md*D，同样两釜共享
      free    : 每个釜 Kc、Ti、Td 完全自由（上限参照）
    MV% 不可测：执行器绝对尺度靠“升温阶段输出饱和在上限(80%/100%)”这一已知约束锚定。
 3. 在留出集上做“自由闭环回放”：只给 SP、室温、压力（注气事件），模型自己算 MV、油温、釜温，
    不使用留出集的任何中途实测温度修正，与简单基线比较。
 4. 额外的“逆向”交叉检验：用辨识出的油浴方程由实测油温反推 MV(t)，再对实测误差做 PID 回归。
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

import core as C

STRIDE = 3
W_TR, W_TO = 0.2, 2.0
N_TRAIN = 9
N_RESTART = 3
MODES = ['nominal', 'band', 'gain', 'free']


def residual_one(xp, ctrl, k, A):
    th = C.x_to_plant_vec(xp)
    if not np.all(np.isfinite(th)) or ctrl[0] <= 0:
        return None
    ytr, yto, _ = C.run(th, ctrl, C.PANEL[k]['umax'], A)
    m = ~A['reset']
    r1 = ((ytr - A['tr']) / W_TR)[m][::STRIDE]
    r2 = ((yto - A['to']) / W_TO)[m][::STRIDE]
    r = np.concatenate([r1, r2])
    r[~np.isfinite(r)] = 1e3
    return np.clip(r, -1e3, 1e3)


def fit(mode, kettles, data, x0_plants, cx0=None):
    """kettles: ['A'] / ['B'] / ['A','B']；返回 dict"""
    lo_p, hi_p = C.plant_bounds()
    nP = len(C.PLANT_NAMES)
    ncx = 0 if mode == 'nominal' else 3
    if mode == 'free':
        Pk = C.PANEL[kettles[0]]
        cx0 = np.log([100.0 / Pk['P'], Pk['I'], Pk['D']]) if cx0 is None else cx0
        clo, chi = np.log([1e-3, 30, 1.0]), np.log([1e3, 1e5, 1e4])
    elif mode == 'band':
        cx0 = np.log([100.0, 1.0, 1.0]) if cx0 is None else cx0
        clo, chi = np.log([1e-1, 1e-2, 1e-3]), np.log([1e5, 1e2, 1e2])
    elif mode == 'gain':
        cx0 = np.log([100.0 / 27.2 / 27.2, 1.0, 1.0]) if cx0 is None else cx0
        clo, chi = np.log([1e-5, 1e-2, 1e-3]), np.log([1e2, 1e2, 1e2])
    else:
        cx0, clo, chi = np.array([]), np.array([]), np.array([])
    x0 = np.concatenate([cx0] + [x0_plants[k] for k in kettles])
    lo = np.concatenate([clo] + [lo_p] * len(kettles))
    hi = np.concatenate([chi] + [hi_p] * len(kettles))
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)

    def fun(x):
        cx = x[:ncx]
        rs = []
        for i, k in enumerate(kettles):
            xp = x[ncx + i * nP: ncx + (i + 1) * nP]
            r = residual_one(xp, C.ctrl_from(mode, cx, k), k, data[k])
            if r is None:
                return np.full(sum(len(data[kk]['sp']) for kk in kettles), 1e3)
            rs.append(r)
        return np.concatenate(rs)

    t0 = time.time()
    best = None
    rng = np.random.default_rng(1)
    starts = [x0]
    for _ in range(N_RESTART):  # 多起点：在对象参数上做随机扰动（对数参数 ±0.5，线性参数 ±20% 区间）
        xs = x0.copy()
        span = hi - lo
        xs[ncx:] += rng.normal(0, 1, len(xs) - ncx) * np.minimum(0.5, 0.1 * span[ncx:])
        starts.append(np.clip(xs, lo + 1e-9, hi - 1e-9))
    nfev = 0
    for xs in starts:
        res = least_squares(fun, xs, bounds=(lo, hi), loss='soft_l1', f_scale=3.0,
                            x_scale=1.0, diff_step=1e-4, ftol=1e-10, xtol=1e-10, gtol=1e-10,
                            max_nfev=150 * len(x0))
        nfev += res.nfev
        if best is None or res.cost < best.cost:
            best = res
    res = best
    out = dict(mode=mode, kettles=kettles, cx=res.x[:ncx].tolist(), cost=float(res.cost),
               nfev=int(nfev), sec=time.time() - t0, plants={})
    for i, k in enumerate(kettles):
        out['plants'][k] = res.x[ncx + i * nP: ncx + (i + 1) * nP].tolist()
    return out


def _fit_job(args):
    return fit(*args)


# ----------------------------------------------------------------------------- 评估
def event_mask(A, win=360):
    n = len(A['sp'])
    ev = np.zeros(n, bool)
    dsp = np.abs(np.diff(A['sp'], prepend=A['sp'][0])) > 0.01
    trig = np.where((dsp | (A['dpp'] > 0.1) | (A['dpn'] > 0.1)) & ~A['reset'])[0]
    seg_id = np.cumsum(A['reset'])
    for i in trig:
        j = min(n, i + win)
        ev[i:j] |= seg_id[i:j] == seg_id[i]
    ev |= np.abs(A['sp'] - A['tr']) > 0.3
    return ev


def rmse(x):
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else np.nan


def evaluate(A, ytr, yto, to_off):
    m = ~A['reset']
    ev = event_mask(A) & m
    st = (~event_mask(A)) & m
    b_tr = A['sp']
    b_to = A['sp'] + to_off
    out = {}
    for name, mm in [('all', m), ('event', ev), ('steady', st)]:
        out[name] = dict(
            n_min=float(mm.sum() * C.DT / 60),
            rmse_Tr_model=rmse((ytr - A['tr'])[mm]), rmse_Tr_baseSP=rmse((b_tr - A['tr'])[mm]),
            rmse_To_model=rmse((yto - A['to'])[mm]), rmse_To_baseOffset=rmse((b_to - A['to'])[mm]))
    return out


def plot_compare(A, sims, k, fname, title, file_list):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    fids = np.unique(A['fid'])
    fig, ax = plt.subplots(3 * len(fids), 1, figsize=(15, 3.2 * 3 * len(fids)))
    ax = np.atleast_1d(ax)
    for j, fi in enumerate(fids):
        m = A['fid'] == fi
        t = pd.to_datetime(A['time'][m])
        a0, a1, a2 = ax[3 * j], ax[3 * j + 1], ax[3 * j + 2]
        a0.plot(t, A['sp'][m], 'k--', lw=1, label='SP')
        a0.plot(t, A['tr'][m], 'r', lw=1.2, label='Tr 实测')
        a1.plot(t, A['to'][m], 'b', lw=1.2, label='To 实测')
        for nm, (ytr, yto, u) in sims.items():
            a0.plot(t, ytr[m], lw=1, label=f'Tr 模型[{nm}]')
            a1.plot(t, yto[m], lw=1, label=f'To 模型[{nm}]')
            a2.plot(t, u[m], lw=1, label=f'MV% 反演[{nm}]')
        a2b = a2.twinx()
        a2b.plot(t, A['p'][m], 'gray', lw=0.8)
        a2b.set_ylabel('P MPa')
        a0.set_title(f'{title} | {k}釜 | {C.short_name(file_list[int(fi)])}')
        lo_, hi_ = np.nanmin(A['sp'][m]) - 3, np.nanmax(A['sp'][m]) + 3
        a0.set_ylim(lo_, hi_)
        for a in (a0, a1, a2):
            a.grid(alpha=.3)
            a.legend(fontsize=7, loc='lower right')
        a2.set_ylabel('MV %')
    fig.tight_layout()
    fig.savefig(fname, dpi=70)
    plt.close(fig)


# ----------------------------------------------------------------------------- 逆向回归
def inverse_regression(A, th, k):
    """由实测油温反推 MV(t)，再在“稳态调节段”对 PID 结构做线性回归。"""
    kh, t1, t2, qc0, qc1, t3, t4, d0, d1, d2, kinj, kvent, ks, taus, tact = th
    seg = np.cumsum(A['reset'])
    rows = []
    for sid in np.unique(seg):
        m = np.where(seg == sid)[0]
        if len(m) < 400:
            continue
        to, tr, ta, sp = A['to'][m], A['tr'][m], A['ta'][m], A['sp'][m]
        dto = savgol_filter(to, 61, 2, deriv=1, delta=C.DT)
        u_inv = 100 * (dto + (to - tr) / t1 + (to - ta) / t2 + qc0 + qc1 * (to - 60)) / kh
        u_inv = u_inv + tact * savgol_filter(u_inv, 61, 2, deriv=1, delta=C.DT)
        e = sp - savgol_filter(tr, 31, 2)
        dtr = savgol_filter(tr, 61, 2, deriv=1, delta=C.DT)
        # 调节段：|e|<0.5 已持续 30 min 之后，且没有注气事件
        good = np.abs(sp - tr) < 0.5
        run_ = np.convolve(good, np.ones(180), 'full')[:len(good)] >= 180
        if run_.sum() < 360:
            continue
        i0 = np.argmax(run_)
        ie = np.cumsum(e[i0:]) * C.DT
        quiet = (A['dpp'][m][i0:] < 0.05) & (A['dpn'][m][i0:] < 0.05)
        quiet = np.convolve(~quiet, np.ones(180), 'full')[:len(quiet)] == 0
        sel = quiet & (u_inv[i0:] > 2) & (u_inv[i0:] < C.PANEL[k]['umax'] - 2)
        for j in np.where(sel)[0][::3]:
            rows.append((sid, u_inv[i0 + j], e[i0 + j], ie[j], -dtr[i0 + j]))
    if len(rows) < 100:
        return None
    R = np.array(rows)
    sids = np.unique(R[:, 0])
    X = np.column_stack([R[:, 2], R[:, 3], R[:, 4]] + [(R[:, 0] == s).astype(float) for s in sids])
    coef, *_ = np.linalg.lstsq(X, R[:, 1], rcond=None)
    pred = X @ coef
    a, b, c = coef[:3]
    r2 = 1 - np.sum((R[:, 1] - pred) ** 2) / np.sum((R[:, 1] - R[:, 1].mean()) ** 2)
    # 块自助法估计不确定度
    rng = np.random.default_rng(0)
    boots = []
    blk = 200
    nb = len(R) // blk
    for _ in range(200):
        idx = np.concatenate([np.arange(i * blk, (i + 1) * blk) for i in rng.integers(0, nb, nb)])
        cb, *_ = np.linalg.lstsq(X[idx], R[idx, 1], rcond=None)
        boots.append(cb[:3])
    boots = np.array(boots)
    Kc_b = boots[:, 0]
    Ti_b = boots[:, 0] / np.where(boots[:, 1] > 0, boots[:, 1], np.nan)
    return dict(n=len(R), Kc=float(a), Ti=float(a / b) if b > 0 else None, Td=float(c / a) if a != 0 else None,
                R2=float(r2), Kc_CI90=np.nanpercentile(Kc_b, [5, 95]).tolist(),
                Ti_CI90=np.nanpercentile(Ti_b, [5, 95]).tolist())


# ----------------------------------------------------------------------------- 升温事件指标
def heatup_events(A, ytr, file_list):
    """每个有效段若开始时釜温比最终目标低 >15°C，视为一次升温事件；比较超调与到达时间。"""
    out = []
    seg = np.cumsum(A['reset'])
    for sid in np.unique(seg):
        m = np.where(seg == sid)[0]
        sp, tr, ym = A['sp'][m], A['tr'][m], ytr[m]
        i_top = int(np.argmax(sp[:min(len(sp), 1440)]))
        target = sp[i_top]
        if target - tr[0] < 15:
            continue
        w = slice(0, min(len(m), i_top + 1080))

        def t_reach(y):
            idx = np.where(y[w] >= target - 0.5)[0]
            return float(idx[0] * C.DT / 60) if len(idx) else np.nan

        out.append(dict(file=C.short_name(file_list[int(A['fid'][m[0]])]), target=float(target),
                        overshoot_meas=float(np.max(tr[w]) - target), overshoot_model=float(np.max(ym[w]) - target),
                        t_reach_meas_min=t_reach(tr), t_reach_model_min=t_reach(ym),
                        tpeak_meas_min=float(np.argmax(tr[w]) * C.DT / 60),
                        tpeak_model_min=float(np.argmax(ym[w]) * C.DT / 60)))
    return out


# ----------------------------------------------------------------------------- 留一文件交叉验证
def fit_all_seq(TR):
    x0 = {k: C.plant_to_x(C.PLANT_INIT[k]) for k in 'AB'}
    fits = {('nominal', k): fit('nominal', [k], TR, x0) for k in 'AB'}
    xn = {k: np.array(fits[('nominal', k)]['plants'][k]) for k in 'AB'}
    for k in 'AB':
        fits[('free', k)] = fit('free', [k], TR, xn)
    fits[('band', 'AB')] = fit('band', ['A', 'B'], TR, xn)
    fits[('gain', 'AB')] = fit('gain', ['A', 'B'], TR, xn)
    return fits


def get_fit(fits, mode, k):
    return fits[(mode, k)] if mode in ('nominal', 'free') else fits[(mode, 'AB')]


def lofo_fold(args):
    files, i_out, data_dir = args
    cache = {f: C.load_file(f) for f in files}
    train = [f for j, f in enumerate(files) if j != i_out]
    test = [files[i_out]]
    TR = {k: C.build_arrays(train, k, cache) for k in 'AB'}
    TE = {k: C.build_arrays(test, k, cache) for k in 'AB'}
    fits = fit_all_seq(TR)
    rows, evs = [], []
    for k in 'AB':
        st = ~event_mask(TR[k])
        to_off = float(np.nanmedian((TR[k]['to'] - TR[k]['sp'])[st]))
        for mode in MODES:
            fr = get_fit(fits, mode, k)
            th = C.x_to_plant_vec(np.array(fr['plants'][k]))
            ctrl = C.ctrl_from(mode, np.array(fr['cx']), k)
            sim = C.run(th, ctrl, C.PANEL[k]['umax'], TE[k])
            ev = evaluate(TE[k], sim[0], sim[1], to_off)
            for part, d in ev.items():
                rows.append(dict(fold=C.short_name(files[i_out]), kettle=k, model=mode, part=part,
                                 Kc=ctrl[0], Ti=ctrl[1], Td=ctrl[2], train_cost=fr['cost'], **d))
            for e in heatup_events(TE[k], sim[0], test):
                evs.append(dict(kettle=k, model=mode, **e))
    return rows, evs


# ----------------------------------------------------------------------------- 主程序
def main(data_dir, out_dir, do_lofo=True):
    os.makedirs(out_dir, exist_ok=True)
    files = C.list_files(data_dir)
    cache = {f: C.load_file(f) for f in files}
    train, test = files[:N_TRAIN], files[N_TRAIN:]
    TR = {k: C.build_arrays(train, k, cache) for k in 'AB'}
    TE = {k: C.build_arrays(test, k, cache) for k in 'AB'}
    manifest = dict(train=[C.short_name(f) for f in train], test=[C.short_name(f) for f in test],
                    train_minutes={k: len(TR[k]['sp']) * C.DT / 60 for k in 'AB'},
                    test_minutes={k: len(TE[k]['sp']) * C.DT / 60 for k in 'AB'})
    print(json.dumps(manifest, ensure_ascii=False, indent=1))

    x0 = {k: C.plant_to_x(C.PLANT_INIT[k]) for k in 'AB'}
    # 第 1 轮：nominal（逐釜），得到较好的被控对象初值
    with ProcessPoolExecutor(2) as ex:
        r = list(ex.map(_fit_job, [('nominal', [k], TR, x0) for k in 'AB']))
    fits = {('nominal', k): rr for k, rr in zip('AB', r)}
    xn = {k: np.array(fits[('nominal', k)]['plants'][k]) for k in 'AB'}
    for k in 'AB':
        print('nominal', k, fits[('nominal', k)]['cost'], fits[('nominal', k)]['sec'])
    # 第 2 轮：free(A), free(B), band(AB), gain(AB)
    jobs = [('free', ['A'], TR, xn), ('free', ['B'], TR, xn), ('band', ['A', 'B'], TR, xn),
            ('gain', ['A', 'B'], TR, xn)]
    with ProcessPoolExecutor(4) as ex:
        r = list(ex.map(_fit_job, jobs))
    fits[('free', 'A')], fits[('free', 'B')], fits[('band', 'AB')], fits[('gain', 'AB')] = r
    for kk, v in fits.items():
        print(kk, 'cost', round(v['cost'], 1), 'sec', round(v['sec']), 'cx', np.round(np.exp(v['cx']), 4))

    # 训练集 To-SP 平均偏移（基线用）
    to_off = {}
    for k in 'AB':
        st = ~event_mask(TR[k])
        to_off[k] = float(np.nanmedian((TR[k]['to'] - TR[k]['sp'])[st]))

    def model_list(k):
        return [('nominal', fits[('nominal', k)]), ('band', fits[('band', 'AB')]),
                ('gain', fits[('gain', 'AB')]), ('free', fits[('free', k)])]

    results, params = [], {}
    sims_te = {k: {} for k in 'AB'}
    sims_tr = {k: {} for k in 'AB'}
    for k in 'AB':
        for name, fr in model_list(k):
            th = C.x_to_plant_vec(np.array(fr['plants'][k]))
            ctrl = C.ctrl_from(name, np.array(fr['cx']), k)
            params[f'{k}_{name}'] = dict(Kc_pct_per_C=ctrl[0], Ti_s=ctrl[1], Td_s=ctrl[2],
                                         shared_consts=np.exp(fr['cx']).tolist(),
                                         plant=dict(zip(C.PLANT_NAMES, th.tolist())),
                                         train_cost=fr['cost'])
            for split, A, store in [('train', TR[k], sims_tr), ('test', TE[k], sims_te)]:
                sim = C.run(th, ctrl, C.PANEL[k]['umax'], A)
                store[k][name] = sim
                ev = evaluate(A, sim[0], sim[1], to_off[k])
                for part, d in ev.items():
                    results.append(dict(kettle=k, model=name, split=split, part=part, **d))
                # 逐文件（留出集）
                if split == 'test':
                    for fi in np.unique(A['fid']):
                        m = A['fid'] == fi
                        sub = {kk: (v[m] if isinstance(v, np.ndarray) and v.shape[:1] == m.shape else v)
                               for kk, v in A.items()}
                        e2 = evaluate(sub, sim[0][m], sim[1][m], to_off[k])
                        for part, d in e2.items():
                            results.append(dict(kettle=k, model=name, split='test:' + C.short_name(test[int(fi)]),
                                                part=part, **d))
    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(out_dir, 'metrics.csv'), index=False, encoding='utf-8-sig')
    with open(os.path.join(out_dir, 'fitted_params.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(manifest=manifest, to_offset_baseline=to_off, params=params,
                       fits={str(kk): v for kk, v in fits.items()}), f, ensure_ascii=False, indent=1)
    summ = res_df[res_df.split.isin(['train', 'test'])].round(3)
    print(summ.to_string())

    # 逆向回归交叉检验（用 free 拟合的被控对象；分别在训练、留出集上做）
    inv = {}
    for k in 'AB':
        th = C.x_to_plant_vec(np.array(fits[('free', k)]['plants'][k]))
        inv[k] = dict(train=inverse_regression(TR[k], th, k), test=inverse_regression(TE[k], th, k))
    print(json.dumps(inv, indent=1))
    with open(os.path.join(out_dir, 'inverse_regression.json'), 'w', encoding='utf-8') as f:
        json.dump(inv, f, ensure_ascii=False, indent=1)

    # 图
    for k in 'AB':
        sel = {n: sims_te[k][n] for n in ['nominal', 'band', 'free']}
        plot_compare(TE[k], sel, k, os.path.join(out_dir, f'holdout_{k}.png'), '留出集自由闭环回放', test)
        sel = {n: sims_tr[k][n] for n in ['nominal', 'band', 'free']}
        plot_compare(TR[k], sel, k, os.path.join(out_dir, f'train_{k}.png'), '训练集回放', train)
    # 反演的 MV 序列（band 模型，1 分钟）
    for split, D_, S_, fl in [('train', TR, sims_tr, train), ('test', TE, sims_te, test)]:
        for k in 'AB':
            A = D_[k]
            ytr, yto, u = S_[k]['band']
            df = pd.DataFrame(dict(time=pd.to_datetime(A['time']).astype(str), file=[C.short_name(fl[int(i)]) for i in A['fid']],
                                   SP=A['sp'], Tr_meas=A['tr'], To_meas=A['to'], Ta=A['ta'], P=A['p'],
                                   Tr_model=ytr, To_model=yto, MV_pct_model=u))
            df.iloc[::6].round(3).to_csv(os.path.join(out_dir, f'mv_reconstruction_{split}_{k}.csv'),
                                         index=False, encoding='utf-8-sig')
    # 留出集升温事件
    evs = []
    for k in 'AB':
        for mode in MODES:
            evs += [dict(kettle=k, model=mode, **e) for e in heatup_events(TE[k], sims_te[k][mode][0], test)]
    pd.DataFrame(evs).round(2).to_csv(os.path.join(out_dir, 'holdout_heatup_events.csv'), index=False,
                                      encoding='utf-8-sig')
    print(pd.DataFrame(evs).round(2).to_string())

    if do_lofo:
        t0 = time.time()
        with ProcessPoolExecutor(8) as ex:
            r = list(ex.map(lofo_fold, [(files, i, data_dir) for i in range(len(files))]))
        rows = [x for a, _ in r for x in a]
        evs = [x for _, b in r for x in b]
        L = pd.DataFrame(rows)
        L.to_csv(os.path.join(out_dir, 'lofo_metrics.csv'), index=False, encoding='utf-8-sig')
        pd.DataFrame(evs).to_csv(os.path.join(out_dir, 'lofo_heatup_events.csv'), index=False, encoding='utf-8-sig')
        print('LOFO sec', time.time() - t0)
        agg = L.groupby(['kettle', 'model', 'part'])[['rmse_Tr_model', 'rmse_Tr_baseSP', 'rmse_To_model',
                                                      'rmse_To_baseOffset']].median().round(3)
        print(agg.to_string())
        print(L[L.part == 'all'].groupby(['kettle', 'model'])[['Kc', 'Ti', 'Td']].describe().round(2).to_string())


if __name__ == '__main__':
    data_dir = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), 'results')
    main(data_dir, out_dir)
