# -*- coding: utf-8 -*-
"""
core.py —— 数据读取、分段、灰箱热模型 + PID 控制器闭环仿真（纯离线）

模型（每个釜独立一套参数）：
  控制器（假设为位置式 PID，误差 e = SP - Tr_meas，微分作用于测量值并带一阶滤波，
          输出钳位到 [0, 输出功率上限]，条件积分抗饱和）：
      u_raw = Kc * ( e + I + Td * dD ),   dI/dt = e / Ti
  执行器：加热功率一阶滞后  dua/dt = (u - ua)/tact
  油浴： dTo/dt = kh*ua/100 - (To-Tr)/t1 - (To-Ta)/t2 - qc(To)
          qc(To) = qc0 + qc1*(To-60)    —— 制冷机/固定散热项（常开制冷的等效）
  釜内： dTr/dt = (To - Tr - delta)/t3 - (Tr-Ta)/t4 - kinj*dP+/dt - kvent*dP-/dt
          delta = d0 + d1*(P-8) + d2*(Tr-60)  —— 传感器安装位置/压力相关的等效偏置
  测温探头局部冷冲击（注气时冷气流直接冲刷探头）：
          ds/dt = -s/taus - ks*dP+/dt,   Tr_meas = Tr + s
"""
import glob
import os

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:  # 没有 numba 也能跑，只是慢
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

DT = 10.0  # 统一采样步长 s
PANEL = {  # 面板照片读数（2026-10-28 拍摄）
    'A': dict(P=82.5, I=1716.0, D=343.2, umax=80.0),
    'B': dict(P=27.2, I=1565.0, D=313.0, umax=100.0),
}

PLANT_NAMES = ['kh', 't1', 't2', 'qc0', 'qc1', 't3', 't4', 'd0', 'd1', 'd2',
               'kinj', 'kvent', 'ks', 'taus', 'tact']
LOG_PARAMS = {'kh', 't1', 't2', 't3', 't4', 'ks', 'taus', 'tact'}
PLANT_BOUNDS = {
    'kh': (1e-3, 2.0), 't1': (30, 1e6), 't2': (60, 1e7), 'qc0': (-0.1, 0.3),
    'qc1': (-0.01, 0.01), 't3': (30, 1e6), 't4': (60, 1e7), 'd0': (-20, 30),
    'd1': (-3, 3), 'd2': (-1, 1), 'kinj': (-5, 30), 'kvent': (-5, 30),
    'ks': (1e-3, 60), 'taus': (10, 3000), 'tact': (10, 3000),
}
PLANT_INIT = {
    'A': dict(kh=0.06, t1=1500, t2=4000, qc0=0.01, qc1=0.0, t3=900, t4=6000,
              d0=8.0, d1=0.0, d2=0.0, kinj=0.5, kvent=0.0, ks=1.0, taus=60, tact=60),
    'B': dict(kh=0.06, t1=1500, t2=4000, qc0=0.01, qc1=0.0, t3=900, t4=6000,
              d0=2.0, d1=0.0, d2=0.0, kinj=0.5, kvent=0.0, ks=3.0, taus=60, tact=60),
}


# ----------------------------------------------------------------------------- 数据
def load_file(path):
    d = pd.read_csv(path, encoding='gb18030')
    t = pd.to_datetime(d['MCGS_TIME'])
    num = d.drop(columns=['MCGS_TIME']).apply(pd.to_numeric, errors='coerce')
    num.index = t
    for c in num.columns:  # 0 读数（掉线/未启动）视为缺测（压力、转速、设定除外）
        if ('实际温度' in c) or ('油浴温度' in c) or c == '室温':
            num.loc[num[c] <= 0.5, c] = np.nan
    g = num.groupby(level=0).mean().sort_index()
    g = g.resample('10s').mean().interpolate(limit=12, limit_area='inside')
    out = pd.DataFrame(index=g.index)
    for k in 'AB':
        out['SP_' + k] = g[k + '釜设定温度']
        out['Tr_' + k] = g[k + '釜实际温度']
        out['To_' + k] = g[k + '釜油浴温度']
        out['P_' + k] = g[k + '釜压力']
    out['Ta'] = g['室温'].rolling(31, center=True, min_periods=1).median()
    return out


def list_files(data_dir):
    files = glob.glob(os.path.join(data_dir, '*.csv'))
    starts = []
    for f in files:
        t0 = pd.to_datetime(pd.read_csv(f, encoding='gb18030', nrows=1)['MCGS_TIME'].iloc[0])
        starts.append((t0, f))
    return [f for _, f in sorted(starts)]


def short_name(f):
    return os.path.splitext(os.path.basename(f))[0]


def kettle_segments(df, k, min_len=360):
    """返回该釜有效连续段（索引 slice 列表）。有效：SP>=20 且各温度/压力读数合理。"""
    sp, tr, to, ta, p = (df[c].values for c in ['SP_' + k, 'Tr_' + k, 'To_' + k, 'Ta', 'P_' + k])
    ok = (np.isfinite(sp) & np.isfinite(tr) & np.isfinite(to) & np.isfinite(ta) & np.isfinite(p)
          & (sp >= 20) & (tr > 5) & (tr < 150) & (to > 5) & (to < 170) & (ta > 5) & (ta < 50) & (p >= -0.2))
    segs, i, n = [], 0, len(ok)
    while i < n:
        if ok[i]:
            j = i
            while j < n and ok[j]:
                j += 1
            if j - i >= min_len:
                segs.append(slice(i, j))
            i = j
        else:
            i += 1
    return segs


def build_arrays(file_list, k, cache):
    """把多个文件中该釜的有效段拼接成一组数组；reset 标记每段起点。"""
    cols = {n: [] for n in ['sp', 'tr', 'to', 'ta', 'p', 'dpp', 'dpn', 'dto0', 'reset', 'fid', 'time']}
    for fi, f in enumerate(file_list):
        df = cache[f]
        for s in kettle_segments(df, k):
            d = df.iloc[s]
            p = d['P_' + k].values
            dp = np.diff(p, append=p[-1])
            to = d['To_' + k].values
            dto0 = np.zeros(len(d))
            dto0[0] = (to[min(6, len(to) - 1)] - to[0]) / (DT * min(6, len(to) - 1))
            r = np.zeros(len(d), dtype=np.bool_)
            r[0] = True
            for n_, v in [('sp', d['SP_' + k].values), ('tr', d['Tr_' + k].values), ('to', to),
                          ('ta', d['Ta'].values), ('p', p), ('dpp', np.clip(dp - 0.03, 0, None)),
                          ('dpn', np.clip(-dp - 0.03, 0, None)), ('dto0', dto0), ('reset', r),
                          ('fid', np.full(len(d), fi)), ('time', d.index.values)]:
                cols[n_].append(v)
    out = {n: (np.concatenate(v) if v else np.array([])) for n, v in cols.items()}
    for n in ['sp', 'tr', 'to', 'ta', 'p', 'dpp', 'dpn', 'dto0']:
        out[n] = out[n].astype(np.float64)
    return out


# ----------------------------------------------------------------------------- 参数
def plant_to_x(pd_):
    return np.array([np.log(pd_[n]) if n in LOG_PARAMS else pd_[n] for n in PLANT_NAMES])


def x_to_plant_vec(x):
    return np.array([np.exp(x[i]) if n in LOG_PARAMS else x[i] for i, n in enumerate(PLANT_NAMES)])


def plant_bounds():
    lo = [np.log(PLANT_BOUNDS[n][0]) if n in LOG_PARAMS else PLANT_BOUNDS[n][0] for n in PLANT_NAMES]
    hi = [np.log(PLANT_BOUNDS[n][1]) if n in LOG_PARAMS else PLANT_BOUNDS[n][1] for n in PLANT_NAMES]
    return np.array(lo), np.array(hi)


# ----------------------------------------------------------------------------- 仿真
@njit(cache=True)
def simulate(th, Kc, Ti, Td, umax, sp, trm, tom, ta, p, dpp, dpn, dto0, reset, noise, quant):
    kh, t1, t2, qc0, qc1, t3, t4, d0, d1, d2, kinj, kvent, ks, taus, tact = (
        th[0], th[1], th[2], th[3], th[4], th[5], th[6], th[7], th[8], th[9], th[10], th[11],
        th[12], th[13], th[14])
    n = sp.shape[0]
    Ytr = np.empty(n)
    Yto = np.empty(n)
    U = np.empty(n)
    nsub = 2
    h = DT / nsub
    a_act = 1.0 - np.exp(-h / tact)
    a_s = np.exp(-h / taus)
    Nf = 8.0
    Tr = 0.0
    To = 0.0
    s = 0.0
    ua = 0.0
    I = 0.0
    df = 0.0
    yprev = 0.0
    for k in range(n):
        if reset[k]:
            Tr = trm[k]
            To = tom[k]
            s = 0.0
            qc = qc0 + qc1 * (To - 60.0)
            u0 = 100.0 * (dto0[k] + (To - Tr) / t1 + (To - ta[k]) / t2 + qc) / kh
            u0 = min(max(u0, 0.0), umax)
            ua = u0
            I = u0 / Kc - (sp[k] - Tr)
            df = 0.0
            yprev = Tr
        y = Tr + s + noise[k]
        if quant > 0:
            y = np.round(y / quant) * quant
        e = sp[k] - y
        # 微分（作用于测量值，一阶滤波 Td/N）
        if Td > 0:
            af = DT / (Td / Nf + DT)
            df = df + af * (-(y - yprev) / DT - df)
        yprev = y
        u_raw = Kc * (e + I + Td * df)
        u = min(max(u_raw, 0.0), umax)
        if not ((u_raw >= umax and e > 0) or (u_raw <= 0.0 and e < 0)):
            I += e * DT / Ti
        Ytr[k] = Tr + s
        Yto[k] = To
        U[k] = u
        rp = dpp[k] / DT
        rn = dpn[k] / DT
        for _ in range(nsub):
            ua += (u - ua) * a_act
            qc = qc0 + qc1 * (To - 60.0)
            delta = d0 + d1 * (p[k] - 8.0) + d2 * (Tr - 60.0)
            dTo = kh * ua / 100.0 - (To - Tr) / t1 - (To - ta[k]) / t2 - qc
            dTr = (To - Tr - delta) / t3 - (Tr - ta[k]) / t4 - kinj * rp - kvent * rn
            To += h * dTo
            Tr += h * dTr
            s = s * a_s - ks * rp * h
    return Ytr, Yto, U


def run(th_vec, ctrl, umax, A, noise=None, quant=0.0):
    Kc, Ti, Td = ctrl
    n = len(A['sp'])
    if noise is None:
        noise = np.zeros(n)
    return simulate(th_vec, Kc, Ti, Td, umax, A['sp'], A['tr'], A['to'], A['ta'], A['p'],
                    A['dpp'], A['dpn'], A['dto0'], A['reset'], noise, quant)


def ctrl_from(mode, cx, k):
    P, I, D = PANEL[k]['P'], PANEL[k]['I'], PANEL[k]['D']
    if mode == 'nominal':      # P=比例带(°C), I/D=秒
        return 100.0 / P, I, D
    if mode == 'free':
        return tuple(np.exp(cx))
    c, mi, md = np.exp(cx)
    if mode == 'band':         # Kc = c/P
        return c / P, mi * I, md * D
    if mode == 'gain':         # Kc = c*P
        return c * P, mi * I, md * D
    raise ValueError(mode)
