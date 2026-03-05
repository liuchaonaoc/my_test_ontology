"""
HST Pipeline Skills (Tools)
============================
每个函数是一个独立的 Skill，由 OpenClaw Agent 根据 LLM 的 tool_calls 决策来调度。
所有数据来自 MAST 下载的真实 HST FITS 图像，不使用任何模拟数据。
"""
import os
import threading
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.stats import SigmaClip, sigma_clipped_stats
from astropy.table import Table
from photutils.detection import DAOStarFinder
from photutils.aperture import (CircularAperture, CircularAnnulus,
                                aperture_photometry, ApertureStats)
from photutils.background import Background2D, MedianBackground

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE = os.path.join(_PROJECT_ROOT, "workspace")


# ---------------------------------------------------------------------------
# Skill 1: 从 MAST 下载真实 HST 数据
# ---------------------------------------------------------------------------

def download_hst_data(target: str, instrument: str, filter_name: str) -> str:
    """
    从 MAST 档案馆下载真实 HST FITS 图像。
    优先级：DRZ/DRC（drizzle合并）> FLC（CTE矫正）> FLT（标定图像）。
    不使用任何模拟数据——若 MAST 查询失败或目标不存在，直接返回错误信息。
    """
    os.makedirs(WORKSPACE, exist_ok=True)
    fits_path = os.path.join(WORKSPACE, f"{target}_{filter_name}.fits")

    if os.path.exists(fits_path):
        size_mb = os.path.getsize(fits_path) / 1e6
        return f"数据文件已存在（{size_mb:.1f} MB），跳过下载：{fits_path}"

    from astroquery.mast import Observations

    # ── 第一步：查询 MAST（daemon 线程 + 60s 超时，避免永久卡住）──────────
    _obs   = [None]
    _qerr  = [None]

    def _query_worker():
        try:
            tbl = Observations.query_object(target, radius="3 arcmin")
            mask = ((tbl['obs_collection'] == 'HST') &
                    (tbl['filters']         == filter_name) &
                    (tbl['dataproduct_type']== 'image'))
            _obs[0] = tbl[mask]
        except Exception as e:
            _qerr[0] = e

    print(f"  [MAST] 查询：{target} / {instrument} / {filter_name}（超时 60s）...")
    qt = threading.Thread(target=_query_worker, daemon=True)
    qt.start()
    qt.join(timeout=60)

    if qt.is_alive():
        return ("错误：MAST 查询超时（>60s）。\n"
                "请检查网络连接，或确认代理设置（参见 run.sh 启动脚本）。")
    if _qerr[0]:
        return f"错误：MAST 查询失败 — {_qerr[0]}"

    obs_hst = _obs[0]
    if obs_hst is None or len(obs_hst) == 0:
        return (f"错误：MAST 上未找到 {target} 的 {filter_name} 波段 HST 数据。\n"
                f"提示：目标名称区分大小写，滤镜名称需大写（如 F814W）。\n"
                f"可在 https://mast.stsci.edu/ 手动确认该目标的可用观测。")

    print(f"  [MAST] 找到 {len(obs_hst)} 条观测记录，获取产品列表...")

    # ── 第二步：获取产品列表并筛选科学 FITS ────────────────────────────────
    try:
        products = Observations.get_product_list(obs_hst[:5])
    except Exception as e:
        return f"错误：获取产品列表失败 — {e}"

    sci = Observations.filter_products(
        products, productType=['SCIENCE'], extension='fits', mrp_only=False
    )
    if len(sci) == 0:
        return "错误：未找到可下载的科学 FITS 产品。"

    # 按文件后缀确定优先级：DRZ > DRC > FLC > FLT > 其他
    fnames = np.array(sci['productFilename'])
    to_dl  = None
    ftype  = None
    for suffix, label in [('_drz.fits', 'DRZ'), ('_drc.fits', 'DRC'),
                           ('_flc.fits', 'FLC'), ('_flt.fits', 'FLT')]:
        hit = np.array([fn.endswith(suffix) for fn in fnames])
        if hit.any():
            to_dl = sci[hit][:1]
            ftype = label
            break
    if to_dl is None:
        to_dl = sci[:1]
        ftype = 'OTHER'

    fname   = to_dl['productFilename'][0]
    sz_col  = 'size' if 'size' in to_dl.colnames else None
    sz_mb   = (to_dl[sz_col][0] / 1e6) if sz_col else 0
    print(f"  [MAST] 下载 {ftype}：{fname}（≈{sz_mb:.0f} MB）— 请稍候...")

    # ── 第三步：下载（直接在主线程，astroquery 会显示进度条）───────────────
    try:
        dl_dir   = os.path.join(WORKSPACE, "mast_dl")
        manifest = Observations.download_products(to_dl, download_dir=dl_dir)
    except Exception as e:
        return f"错误：文件下载失败 — {e}"

    if manifest is None or len(manifest) == 0:
        return "错误：下载 manifest 为空，文件可能未正常传输。"

    dl_path     = manifest['Local Path'][0]
    actual_mb   = os.path.getsize(dl_path) / 1e6
    shutil.move(dl_path, fits_path)

    # 读取基本信息供用户参考
    try:
        with fits.open(fits_path, memmap=True) as hdul:
            sci_hdu  = next((h for h in hdul
                             if hasattr(h, 'data') and h.data is not None
                             and h.data.ndim == 2
                             and h.header.get('EXTNAME', '') == 'SCI'), None)
            if sci_hdu is None:
                sci_hdu = next((h for h in hdul
                                if hasattr(h, 'data') and h.data is not None
                                and h.data.ndim == 2), None)
            shape_str = (f"{sci_hdu.data.shape[1]}×{sci_hdu.data.shape[0]}"
                         if sci_hdu is not None else "未知")
            exptime   = (hdul[0].header.get('EXPTIME') or
                         (sci_hdu.header.get('EXPTIME') if sci_hdu else None) or 0)
    except Exception:
        shape_str, exptime = "未知", 0

    return (f"下载成功（{ftype}）：{fits_path}\n"
            f"  文件大小：{actual_mb:.1f} MB  |  图像尺寸：{shape_str} 像素"
            f"  |  曝光时间：{exptime:.0f}s")


# ---------------------------------------------------------------------------
# Skill 2: 孔径测光（真实天文图像，含背景估算与本地背景减除）
# ---------------------------------------------------------------------------

def run_photometry(target: str, filter_name: str, zp: float) -> str:
    """
    对 MAST 下载的真实 HST FITS 图像执行完整孔径测光流程：
      1. 读取 SCI 扩展全幅图像，获取 EXPTIME 和 BUNIT
      2. Background2D 估算并减去二维背景（64×64 方块中值）
      3. DAOStarFinder 源检测（5σ 阈值）
      4. 4 像素圆形孔径测光 + 8-12 像素环形孔径本地背景减除
      5. 按 BUNIT 判断是否需要 /EXPTIME 换算为计数率（e⁻/s）
      6. 应用 VEGAMAG 零点计算星等
    zp 必须从本体论中查找，不可猜测。
    """
    fits_path = os.path.join(WORKSPACE, f"{target}_{filter_name}.fits")
    if not os.path.exists(fits_path):
        return (f"错误：找不到 {fits_path}。\n"
                f"请先调用 download_hst_data(target='{target}', "
                f"instrument=..., filter_name='{filter_name}') 下载数据。")

    # ── 读取 SCI 扩展 ───────────────────────────────────────────────────────
    print(f"  [测光] 读取 {fits_path} ...")
    data     = None
    exptime  = 1.0
    bunit    = ''
    with fits.open(fits_path, memmap=False) as hdul:
        pri_hdr = hdul[0].header
        for hdu in hdul:
            if (not hasattr(hdu, 'data') or hdu.data is None
                    or hdu.data.ndim != 2):
                continue
            extname = hdu.header.get('EXTNAME', '').upper()
            if extname == 'SCI' or data is None:
                data    = hdu.data.astype(np.float64)
                bunit   = hdu.header.get('BUNIT', '').upper().replace(' ', '')
                exptime = float(hdu.header.get('EXPTIME',
                                pri_hdr.get('EXPTIME', 1.0)) or 1.0)
                if extname == 'SCI':
                    break

    if data is None:
        return f"错误：{fits_path} 中未找到二维图像数据（非标准 FITS 结构）。"

    nrows, ncols = data.shape
    print(f"  [测光] 图像 {ncols}×{nrows} px  |  BUNIT={bunit or '未知'}"
          f"  |  EXPTIME={exptime:.1f}s")

    # 替换 NaN/Inf 为 0（损坏像素、CTE 尾迹区域等）
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    # ── 二维背景估算（Background2D）────────────────────────────────────────
    print(f"  [测光] 估算二维背景...")
    box = max(16, min(64, nrows // 10, ncols // 10))
    try:
        bkg     = Background2D(data, (box, box), filter_size=(3, 3),
                               bkg_estimator=MedianBackground(),
                               sigma_clip=SigmaClip(sigma=3.0))
        data_sub = data - bkg.background
        sky_rms  = float(bkg.background_rms_median)
    except Exception as e:
        print(f"  [测光] Background2D 失败（{e}），改用全局统计...")
        _, sky_med, sky_rms = sigma_clipped_stats(data, sigma=3.0)
        data_sub = data - sky_med

    # ── 源检测（DAOStarFinder, 5σ）────────────────────────────────────────
    print(f"  [测光] 源检测（阈值 5σ = {5*sky_rms:.2f} ADU）...")
    daofind = DAOStarFinder(fwhm=3.0, threshold=5.0 * sky_rms)
    sources = daofind(data_sub)

    if sources is None or len(sources) == 0:
        return ("未检测到星源。可能原因：\n"
                "  • 图像背景扣除过度（检查 BUNIT 和 EXPTIME）\n"
                "  • 曝光时间极短导致源太暗\n"
                "  • 图像为纯背景天区")

    n_detected = len(sources)
    print(f"  [测光] 检测到 {n_detected} 个候选源，执行孔径测光...")

    positions = np.transpose((np.array(sources['xcentroid']),
                               np.array(sources['ycentroid'])))

    # ── 孔径测光 + 环形孔径本地背景减除 ────────────────────────────────────
    APER_R  = 4.0    # 目标孔径半径（像素）
    ANN_RIN = 8.0    # 背景环内径
    ANN_ROUT= 12.0   # 背景环外径

    apertures = CircularAperture(positions, r=APER_R)
    annuli    = CircularAnnulus(positions, r_in=ANN_RIN, r_out=ANN_ROUT)

    phot      = aperture_photometry(data_sub, apertures)
    bkg_stats = ApertureStats(data_sub, annuli,
                              sigma_clip=SigmaClip(sigma=3.0))

    aper_sum  = np.array(phot['aperture_sum'], dtype=float)
    local_bkg = np.where(np.isfinite(bkg_stats.median),
                         bkg_stats.median * apertures.area, 0.0)
    net_flux  = aper_sum - local_bkg          # 背景减除后净通量（ADU 或 e⁻）

    # ── 通量 → 计数率（e⁻/s）→ 星等 ─────────────────────────────────────
    # DRZ/DRC: BUNIT 通常为 'ELECTRONS/S' 或 'CPS'，已是计数率，exptime 不再除
    # FLT/FLC: BUNIT 通常为 'ELECTRONS'，需除以 EXPTIME
    is_rate = any(x in bunit for x in
                  ('ELECTRON/S', 'ELECTRONS/S', 'E/S', 'CPS', 'COUNTS/S',
                   'COUNT/S', 'DN/S'))
    if is_rate or exptime <= 1.0:
        count_rate = net_flux
    else:
        count_rate = net_flux / exptime

    valid = count_rate > 0
    mag   = np.full(len(count_rate), np.nan)
    mag[valid] = -2.5 * np.log10(count_rate[valid]) + zp

    # 信噪比估算（用孔径内总 ADU / 背景噪声）
    noise = np.sqrt(np.abs(aper_sum) + np.abs(local_bkg) + 1e-9)
    snr   = np.where(valid, net_flux / noise, 0.0)

    # ── 输出星表 ───────────────────────────────────────────────────────────
    mask_valid = (np.isfinite(mag) & (mag > 5) & (mag < 40) & (snr > 3))
    out = Table({
        'id':         np.array(sources['id'])[mask_valid],
        'xcenter':    np.array(phot['xcenter'],      dtype=float)[mask_valid],
        'ycenter':    np.array(phot['ycenter'],      dtype=float)[mask_valid],
        'net_flux':   net_flux[mask_valid],
        'count_rate': count_rate[mask_valid],
        'snr':        snr[mask_valid],
        'mag':        mag[mask_valid],
    })

    csv_path = os.path.join(WORKSPACE, f"{target}_{filter_name}_catalog.csv")
    out.write(csv_path, format='csv', overwrite=True)

    rate_label = "（计数率，已为 e⁻/s）" if is_rate else f"（÷ EXPTIME {exptime:.0f}s）"
    return (f"测光完成：检测到 {n_detected} 个候选源，"
            f"有效星源（SNR>3，5<mag<40）{len(out)} 颗{rate_label}。\n"
            f"  ZP={zp}（VEGAMAG）  |  孔径 r={APER_R}px  |  背景环 {ANN_RIN}–{ANN_ROUT}px\n"
            f"  星表保存至：{csv_path}")


# ---------------------------------------------------------------------------
# Skill 3: 单波段星等分布直方图
# ---------------------------------------------------------------------------

def plot_magnitude_distribution(target: str, filter_name: str) -> str:
    """
    读取测光星表，绘制星等分布直方图并保存为 PNG。
    """
    csv_path = os.path.join(WORKSPACE, f"{target}_{filter_name}_catalog.csv")
    if not os.path.exists(csv_path):
        return f"错误：找不到星表 {csv_path}，请先执行测光。"

    table = Table.read(csv_path, format='csv')
    mags = np.array(table['mag'])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(mags, bins=20, color='royalblue', edgecolor='black', alpha=0.85)
    ax.set_title(f"{target}  —  {filter_name}  Magnitude Distribution", fontsize=13, pad=10)
    ax.set_xlabel(f"{filter_name}  Magnitude (mag)", fontsize=11)
    ax.set_ylabel("Star Count", fontsize=11)
    ax.invert_xaxis()  # 天文惯例：星等越大越暗，x 轴反转
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()

    out_path = os.path.join(WORKSPACE, f"{target}_{filter_name}_mag_dist.png")
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()
    return f"星等分布图已保存：{out_path}（{len(mags)} 颗星）"


# ---------------------------------------------------------------------------
# Skill 4: 颜色-星等图 (Color-Magnitude Diagram, CMD)
# ---------------------------------------------------------------------------

def plot_color_magnitude_diagram(target: str, blue_filter: str, red_filter: str) -> str:
    """
    交叉匹配两波段测光星表，绘制颜色-星等图（CMD）。
    若两个星表均含 RA/Dec 列（已经过 compute_astrometry），则使用天球坐标匹配；
    否则退化为像素坐标匹配（容限 3 像素），并给出建议。
    blue_filter - red_filter 为颜色横坐标，red_filter 星等为纵坐标（亮星在上）。
    """
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    blue_csv = os.path.join(WORKSPACE, f"{target}_{blue_filter}_catalog.csv")
    red_csv  = os.path.join(WORKSPACE, f"{target}_{red_filter}_catalog.csv")

    if not os.path.exists(blue_csv):
        return f"错误：缺少 {blue_filter} 波段星表，请先对该波段执行测光。"
    if not os.path.exists(red_csv):
        return f"错误：缺少 {red_filter} 波段星表，请先对该波段执行测光。"

    blue_t = Table.read(blue_csv, format='csv')
    red_t  = Table.read(red_csv,  format='csv')
    b_mag  = np.array(blue_t['mag'], dtype=float)
    r_mag  = np.array(red_t['mag'],  dtype=float)

    # ── 策略选择：天球坐标 vs 像素坐标 ──────────────────────────────────
    has_sky = ('ra' in blue_t.colnames and 'dec' in blue_t.colnames and
               'ra' in red_t.colnames  and 'dec' in red_t.colnames)

    if has_sky:
        # 天球坐标最近邻匹配（vectorized，SkyCoord.match_to_catalog_sky）
        MATCH_ARCSEC = 1.0
        blue_coords = SkyCoord(ra =np.array(blue_t['ra'],  dtype=float) * u.deg,
                               dec=np.array(blue_t['dec'], dtype=float) * u.deg)
        red_coords  = SkyCoord(ra =np.array(red_t['ra'],   dtype=float) * u.deg,
                               dec=np.array(red_t['dec'],  dtype=float) * u.deg)

        idx, sep2d, _ = blue_coords.match_to_catalog_sky(red_coords)
        within = sep2d.arcsec < MATCH_ARCSEC

        matched_b = b_mag[within]
        matched_r = r_mag[idx[within]]
        match_method = f"天球坐标匹配（容差 {MATCH_ARCSEC}\"）"
    else:
        # 像素坐标最近邻匹配（逐源循环，容限 3px）
        bx = np.array(blue_t['xcenter'], dtype=float)
        by = np.array(blue_t['ycenter'], dtype=float)
        rx = np.array(red_t['xcenter'],  dtype=float)
        ry = np.array(red_t['ycenter'],  dtype=float)

        matched_b, matched_r = [], []
        for i in range(len(bx)):
            dists = np.sqrt((rx - bx[i])**2 + (ry - by[i])**2)
            j = int(np.argmin(dists))
            if dists[j] <= 3.0:
                matched_b.append(b_mag[i])
                matched_r.append(r_mag[j])
        matched_b = np.array(matched_b)
        matched_r = np.array(matched_r)
        match_method = "像素坐标匹配（容差 3px，建议先运行 compute_astrometry 获取 RA/Dec）"

    if len(matched_b) < 5:
        return (f"交叉匹配到的星源数量不足（{len(matched_b)} 颗），无法绘制 CMD。\n"
                f"  匹配方式：{match_method}\n"
                f"  建议：若两幅图像指向略有偏移，请先运行 compute_astrometry 后重试。")

    color = matched_b - matched_r
    mag   = matched_r

    # 4σ 剪裁异常值
    color_med, color_std = np.median(color), np.std(color)
    mag_med,   mag_std   = np.median(mag),   np.std(mag)
    good  = ((np.abs(color - color_med) < 4 * color_std) &
             (np.abs(mag   - mag_med)   < 4 * mag_std))
    color, mag = color[good], mag[good]

    fig, ax = plt.subplots(figsize=(7, 9))
    sc = ax.scatter(color, mag, s=6, alpha=0.65, c=color,
                    cmap='coolwarm', linewidths=0,
                    vmin=np.percentile(color, 5),
                    vmax=np.percentile(color, 95))
    plt.colorbar(sc, ax=ax, label=f"{blue_filter} − {red_filter}")
    ax.set_title(f"{target}  Color-Magnitude Diagram\n"
                 f"({blue_filter} − {red_filter}  vs  {red_filter})", fontsize=13, pad=10)
    ax.set_xlabel(f"{blue_filter} − {red_filter}  (Color Index)", fontsize=11)
    ax.set_ylabel(f"{red_filter}  Magnitude", fontsize=11)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.25, linestyle='--')
    # 标注匹配方式
    ax.text(0.02, 0.02, match_method, transform=ax.transAxes,
            fontsize=7, color='gray', va='bottom')
    plt.tight_layout()

    out_path = os.path.join(WORKSPACE, f"{target}_CMD_{blue_filter}_{red_filter}.png")
    plt.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close()
    return (f"颜色-星等图（CMD）已保存：{out_path}\n"
            f"  {match_method}\n"
            f"  匹配到 {len(matched_b)} 颗星，有效绘制 {len(color)} 颗")


# ---------------------------------------------------------------------------
# Skill 6: 天体测量——WCS 转换像素→RA/Dec，更新星表，生成天区分布图
# ---------------------------------------------------------------------------

def compute_astrometry(target: str, filter_name: str) -> str:
    """
    从 HST FITS 文件的 SCI 扩展头信息中提取 WCS，将测光星表的像素坐标
    转换为赤经（RA）/ 赤纬（Dec），就地更新 CSV 星表，并生成两张图：
      - 天区分布图：RA/Dec 散点图，按星等着色
      - 检测源叠加图：在原始图像上叠加圆圈标注每个探测到的天体
    此函数需在 run_photometry 之后调用；compute_astrometry 完成后，
    plot_color_magnitude_diagram 将自动使用天球坐标匹配。
    """
    import warnings
    from astropy.wcs import WCS, FITSFixedWarning
    from astropy.visualization import ZScaleInterval

    fits_path = os.path.join(WORKSPACE, f"{target}_{filter_name}.fits")
    csv_path  = os.path.join(WORKSPACE, f"{target}_{filter_name}_catalog.csv")

    if not os.path.exists(fits_path):
        return f"错误：找不到 {fits_path}，请先下载数据。"
    if not os.path.exists(csv_path):
        return f"错误：找不到星表 {csv_path}，请先执行测光（run_photometry）。"

    # ── 读取 SCI 扩展及其 WCS ─────────────────────────────────────────────
    wcs      = None
    img_data = None
    with fits.open(fits_path, memmap=True) as hdul:
        for hdu in hdul:
            if (not hasattr(hdu, 'data') or hdu.data is None
                    or hdu.data.ndim != 2):
                continue
            extname = hdu.header.get('EXTNAME', '').upper()
            if extname == 'SCI' or img_data is None:
                img_data = hdu.data.astype(np.float32)
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', FITSFixedWarning)
                        candidate = WCS(hdu.header, naxis=2)
                    # 只接受有真实天区指向的 WCS（CRVAL 非零）
                    crval1 = hdu.header.get('CRVAL1', 0.0)
                    crval2 = hdu.header.get('CRVAL2', 0.0)
                    if abs(crval1) > 0.001 or abs(crval2) > 0.001:
                        wcs = candidate
                except Exception:
                    pass
                if extname == 'SCI':
                    break

    if wcs is None:
        return ("错误：FITS 文件中未找到有效的 WCS 天体测量信息。\n"
                "  HST 真实数据（FLC/FLT/DRZ）均含有 WCS；若文件来源不明，\n"
                "  请确认 SCI 扩展头信息包含 CRVAL1/CRVAL2 关键字。")

    # ── 像素 → RA/Dec ─────────────────────────────────────────────────────
    catalog = Table.read(csv_path, format='csv')
    x = np.array(catalog['xcenter'], dtype=float)
    y = np.array(catalog['ycenter'], dtype=float)

    sky = wcs.pixel_to_world(x, y)
    ra  = sky.ra.deg
    dec = sky.dec.deg

    catalog['ra']  = np.round(ra,  8)
    catalog['dec'] = np.round(dec, 8)
    catalog.write(csv_path, format='csv', overwrite=True)

    # 场中心及视场大小
    ra_cen  = float(np.median(ra))
    dec_cen = float(np.median(dec))
    fov_ra  = (ra.max()  - ra.min())  * 3600   # arcsec
    fov_dec = (dec.max() - dec.min()) * 3600

    # ── 图 1：天区 RA/Dec 分布图（按星等着色）────────────────────────────
    mags = np.array(catalog['mag'], dtype=float)
    fig1, ax1 = plt.subplots(figsize=(9, 7))
    sc = ax1.scatter(ra, dec, s=8, alpha=0.7, c=mags,
                     cmap='RdYlBu', linewidths=0,
                     vmin=np.percentile(mags, 5),
                     vmax=np.percentile(mags, 95))
    cb = plt.colorbar(sc, ax=ax1)
    cb.set_label(f'{filter_name} Magnitude (VEGAMAG)', fontsize=10)
    ax1.set_xlabel('R.A. (deg)',  fontsize=11)
    ax1.set_ylabel('Dec. (deg)', fontsize=11)
    ax1.set_title(f'{target} — {filter_name}\n'
                  f'Astrometric Source Map  ({len(catalog)} sources)\n'
                  f'Center: RA={ra_cen:.4f}°  Dec={dec_cen:+.4f}°  '
                  f'FoV ≈ {fov_ra:.0f}″×{fov_dec:.0f}″', fontsize=11)
    ax1.invert_xaxis()   # RA 向左增大
    ax1.grid(True, alpha=0.3, linestyle='--')

    # 标注最亮的 10 颗星的 RA/Dec
    bright_idx = np.argsort(mags)[:10]
    for i in bright_idx:
        ax1.annotate(
            f"({ra[i]:.3f}, {dec[i]:+.3f})",
            xy=(ra[i], dec[i]),
            xytext=(4, 4), textcoords='offset points',
            fontsize=6, color='navy', alpha=0.85
        )

    plt.tight_layout()
    sky_path = os.path.join(WORKSPACE, f"{target}_{filter_name}_skymap.png")
    plt.savefig(sky_path, dpi=130, bbox_inches='tight')
    plt.close()

    # ── 图 2：图像叠加图（ZScale 拉伸 + 圆圈标注）────────────────────────
    interval   = ZScaleInterval(contrast=0.25)
    vmin, vmax = interval.get_limits(img_data)
    img_disp   = np.clip(img_data, vmin, vmax)

    # 大图降采样显示（避免内存过大）
    step = max(1, img_data.shape[0] // 1500, img_data.shape[1] // 1500)
    img_thumb = img_disp[::step, ::step]

    fig2, ax2 = plt.subplots(figsize=(10, 7))
    ax2.imshow(img_thumb, cmap='gray', origin='lower',
               extent=[0, img_data.shape[1], 0, img_data.shape[0]],
               interpolation='bilinear', aspect='auto')

    # 圆圈标注探测到的星（按星等分级大小）
    mag_norm = (mags - mags.min()) / ((mags.max() - mags.min()) + 1e-9)
    radii    = 6 + (1 - mag_norm) * 12   # 亮星圆圈更大
    for xi, yi, r_circ in zip(x, y, radii):
        circle = plt.Circle((xi, yi), r_circ, color='lime',
                             fill=False, linewidth=0.4, alpha=0.6)
        ax2.add_patch(circle)

    ax2.set_xlim(0, img_data.shape[1])
    ax2.set_ylim(0, img_data.shape[0])
    ax2.set_title(f'{target} — {filter_name}  |  Source Detection Overlay\n'
                  f'{len(catalog)} sources  |  ZScale display', fontsize=11)

    # 添加 RA/Dec 坐标轴（通过 WCS tick 手动绘制）
    ax2.set_xlabel('X (pixel)', fontsize=10)
    ax2.set_ylabel('Y (pixel)', fontsize=10)

    # 在图角标注视场中心坐标
    ax2.text(0.01, 0.99,
             f'Center: RA {ra_cen:.4f}°  Dec {dec_cen:+.4f}°\n'
             f'FoV ≈ {fov_ra:.0f}″ × {fov_dec:.0f}″',
             transform=ax2.transAxes, fontsize=8,
             va='top', color='white',
             bbox=dict(boxstyle='round,pad=0.3', fc='black', alpha=0.55))

    plt.tight_layout()
    overlay_path = os.path.join(WORKSPACE, f"{target}_{filter_name}_overlay.png")
    plt.savefig(overlay_path, dpi=130, bbox_inches='tight')
    plt.close()

    return (f"天体测量完成：{len(catalog)} 颗星已标注 RA/Dec，星表已更新。\n"
            f"  视场中心：RA={ra_cen:.6f}°  Dec={dec_cen:+.6f}°\n"
            f"  视场大小：ΔRA≈{fov_ra:.1f}\"  ΔDec≈{fov_dec:.1f}\"\n"
            f"  天区分布图：{sky_path}\n"
            f"  源检测叠加图：{overlay_path}")


# ---------------------------------------------------------------------------
# Skill 5: 在本地打开图片
# ---------------------------------------------------------------------------

def open_image(keyword: str = "") -> str:
    """
    在系统默认图片查看器中打开 workspace 里的 PNG 图片。
    keyword 支持模糊匹配：空字符串或 'all' 时列出并打开全部图片；
    否则按关键词（大小写不敏感）匹配文件名。
    """
    import subprocess
    import glob

    # 列出 workspace 下所有 PNG
    all_pngs = sorted(glob.glob(os.path.join(WORKSPACE, "*.png")))
    if not all_pngs:
        return f"workspace 目录中还没有任何图片，请先生成图表。（路径：{WORKSPACE}）"

    # 关键词匹配
    kw = keyword.strip().lower()
    if kw in ("", "all", "全部", "所有"):
        targets = all_pngs
    else:
        # 中文别名映射，方便自然语言触发
        _alias = {
            "cmd": "cmd", "颜色星等图": "cmd", "颜色-星等图": "cmd",
            "color": "cmd", "色等图": "cmd",
            "星等分布": "mag_dist", "分布图": "mag_dist",
            "直方图": "mag_dist", "histogram": "mag_dist",
            "天区图": "skymap", "天区分布图": "skymap", "坐标图": "skymap",
            "astrometry": "skymap", "天体测量图": "skymap",
            "叠加图": "overlay", "检测图": "overlay", "标注图": "overlay",
            "overlay": "overlay", "detection": "overlay",
        }
        kw = _alias.get(kw, kw)
        targets = [p for p in all_pngs if kw in os.path.basename(p).lower()]

    if not targets:
        names = [os.path.basename(p) for p in all_pngs]
        return (f"未找到匹配 '{keyword}' 的图片。\n"
                f"workspace 中现有图片：\n" +
                "\n".join(f"  • {n}" for n in names))

    # 检测显示环境（headless 服务器无法弹窗）
    display = os.environ.get("DISPLAY", "") or os.environ.get("WAYLAND_DISPLAY", "")
    if not display:
        names = [os.path.basename(p) for p in targets]
        return (f"当前终端没有图形显示环境（DISPLAY 未设置），无法弹出图片窗口。\n"
                f"匹配到的图片文件路径：\n" +
                "\n".join(f"  {p}" for p in targets) +
                "\n请在带有桌面环境的终端中运行，或用文件管理器手动打开上述路径。")

    # 按优先级尝试的查看器命令列表（xdg-open 优先，其次常见查看器）
    _viewers = ["xdg-open", "eog", "feh", "display", "gimp"]

    opened, failed = [], []
    for path in targets:
        launched = False
        for viewer in _viewers:
            try:
                subprocess.Popen([viewer, path],
                                 stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
                opened.append(os.path.basename(path))
                launched = True
                break
            except FileNotFoundError:
                continue   # 该查看器不存在，尝试下一个
        if not launched:
            failed.append(os.path.basename(path))

    msg = f"已打开 {len(opened)} 张图片：" + "、".join(opened)
    if failed:
        msg += f"\n无法打开（未找到可用查看器）：" + "、".join(failed)
    return msg
