# -*- coding: utf-8 -*-
"""
KLAM21-K — 여주분지 DE·KR 대응비교 재현 스크립트 (v5.1)
=======================================================
KOSAE 논문의 정정 Table 9(계절별 냉기층 깊이 H·배수풍 v의 DE↔KR 변화)를
실제 시뮬레이션으로 재현한다. α(계절 열손실 조정)와 한국형 담수논 효과를 격리:

  8회(4계절 × {DE, KR}) 전부 수치·지형 동일 고정. DE↔KR 차이는 오직
    (1) Pmax : DE=30 W/m² (전 계절),  KR=α·30  [α(수원, v4.0.0): 봄1.00 여름0.73 가을0.95 겨울1.08]
    (2) 논(210) a : DE=0.80(독일엔 담수논 범주 없음 → 일반 농경지),
                    KR=담수기(여름)0.17 / 비담수기0.83
  → 관측된 ΔH, Δv는 α + 담수논 재분류만의 순수 효과.

코어: klam21_korea.core.klam21_model (v5.1: 비물리 임시장치 3개 제거 + τ_ent 옵션).
τ_ent(--tau-ent, 기본 0.30 h)로 단일층 폐쇄 → 절대 H를 현실적 크기로 유지.
--tau-ent 0 이면 순수 충실 코어(엔트레인먼트 없음, 원 KLAM_21 Eq.1).

사용:
  python reproduction/run_yeoju_paired.py \
      --dem <DEM(ArcInfo Grid 폴더 또는 .tif)> \
      --landcover <환경부 중분류 래스터(.tif/.img) 또는 .shp> [--lc-field 코드필드] \
      [--res 90] [--hours 8] [--tau-ent 0.30] [--out results]

의존성: numpy, rasterio, scipy  (shapefile 입력 시 geopandas)
데이터: 국가 DEM(EPSG:5179/5186), 환경부 중분류 토지피복(여주). PROVENANCE.md 참조.
"""
import argparse, os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from klam21_korea.core.klam21_model import KLAM21Korea, Grid, TerrainData

ALPHA = {'spring': 1.00, 'summer': 0.73, 'autumn': 0.95, 'winter': 1.08}  # v4.0.0 (수원)
PMAX_REF = 30.0
PADDY_WET = {'spring': False, 'summer': True, 'autumn': False, 'winter': False}

# 내부 클래스 → (a, z0)  ─ core/landcover_mapping.py (v4.0.0)와 일치
A_Z0 = {
    'open': (1.00, 0.05), 'farmland': (0.80, 0.10), 'forest': (0.56, 1.0),
    'suburban': (0.45, 0.5), 'residential': (0.28, 0.8), 'dense': (0.05, 2.0),
    'sealed': (0.10, 0.01), 'water': (0.00, 0.001),
    'paddy_wet': (0.17, 0.001), 'paddy_dry': (0.83, 0.05), 'wetland': (0.10, 0.05),
}
# 환경부 중분류 → 내부 클래스 (논 210은 계절 분기)
LC2CLASS = {
    110:'residential',120:'dense',130:'dense',140:'suburban',150:'sealed',160:'residential',
    210:'PADDY',220:'farmland',230:'sealed',240:'farmland',250:'farmland',
    310:'forest',320:'forest',330:'forest',410:'open',420:'open',
    510:'wetland',520:'water',610:'open',620:'sealed',710:'water',720:'water',
}
DOMAIN_5186 = dict(xmin=233130, xmax=277770, ymin=502980, ymax=544800)  # 여주 도메인
FIXED_ENV = dict(name='fixed', T0=288.0, DT0=3.0, H0=10.0, f_mean=1/3, beta=5/12,
                 K_h=30.0, K_E=50.0, gravity_factor=1.5, regional_wind_factor=0.5)


def load_rasters(dem_path, lc_path, res, lc_field=None):
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    dst_crs = 'EPSG:5186'; d = DOMAIN_5186
    W = int(round((d['xmax']-d['xmin'])/res)); H = int(round((d['ymax']-d['ymin'])/res))
    dst_t = from_origin(d['xmin'], d['ymax'], res, res)
    with rasterio.open(dem_path) as s:
        dem = np.zeros((H, W), 'float32')
        reproject(rasterio.band(s,1), dem, src_transform=s.transform, src_crs=s.crs,
                  dst_transform=dst_t, dst_crs=dst_crs, resampling=Resampling.bilinear)
    dem = np.where(np.isfinite(dem), dem, np.nanmin(dem[np.isfinite(dem)]))
    if lc_path.lower().endswith(('.shp', '.gpkg')):
        import geopandas as gpd
        from rasterio.features import rasterize
        gdf = gpd.read_file(lc_path).to_crs(dst_crs)
        lc = rasterize(((g, int(v)) for g, v in zip(gdf.geometry, gdf[lc_field])),
                       out_shape=(H, W), transform=dst_t, fill=0, dtype='int32')
    else:
        with rasterio.open(lc_path) as s:
            lc = np.zeros((H, W), 'int32')
            reproject(rasterio.band(s,1), lc, src_transform=s.transform, src_crs=s.crs,
                      dst_transform=dst_t, dst_crs=dst_crs, resampling=Resampling.nearest)
    return dem, lc, res


def fill_nodata_nearest(lc):
    """미분류(0) 셀을 최근접 유효분류로 채우고 valid_mask 반환(도메인 모서리 커버리지 밖 처리)."""
    from scipy import ndimage
    valid = (lc != 0)
    if valid.all():
        return lc.copy(), valid
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return lc[tuple(idx)], valid


def build_arrays(lc, season, env):
    a = np.full(lc.shape, 1.0, 'float64'); z0 = np.full(lc.shape, 0.05, 'float64')
    for code, cls in LC2CLASS.items():
        m = (lc == code)
        if not m.any():
            continue
        if cls == 'PADDY':
            av, zv = (A_Z0['farmland'] if env == 'DE'
                      else (A_Z0['paddy_wet'] if PADDY_WET[season] else A_Z0['paddy_dry']))
        else:
            av, zv = A_Z0[cls]
        a[m] = av; z0[m] = zv
    return a, z0


def run_one(dem, a, z0, season, env, dx, hours, tau_ent):
    Pmax = PMAX_REF if env == 'DE' else ALPHA[season]*PMAX_REF
    env_p = dict(FIXED_ENV);
    if tau_ent and tau_ent > 0:
        env_p['tau_ent'] = tau_ent*3600.0
    terr = TerrainData(h0=dem.astype('float64'), land_use=np.zeros_like(dem),
                       z0=z0.copy(), P=a*PMAX_REF)
    grid = Grid(nx=dem.shape[1], ny=dem.shape[0], dx=dx)
    season_d = {'name': season, 'P_MAX': Pmax, 'DT0': FIXED_ENV['DT0'], 'T0': FIXED_ENV['T0']}
    m = KLAM21Korea(grid, terr, season=season_d, env_profile=env_p, verbose=False)
    r = m.run(hours*3600, output_interval=hours*3600)[-1]
    return r['H'], r['wind_speed_avg'], Pmax   # v = 냉기층 층평균 풍속


def zonal(lc, dH, valid):
    groups = {'paddy':[210],'forest':[310,320,330],'urban':[110,120,130,140,160],
              'upland':[220,240,250],'water':[510,520,710,720]}
    return {k: round(float(np.mean(dH[np.isin(lc,v)&valid])),3)
            for k,v in groups.items() if (np.isin(lc,v)&valid).any()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dem', required=True); ap.add_argument('--landcover', required=True)
    ap.add_argument('--lc-field', default=None); ap.add_argument('--res', type=float, default=90.0)
    ap.add_argument('--hours', type=float, default=8.0)
    ap.add_argument('--tau-ent', type=float, default=0.30, help='엔트레인먼트 시간규모 [h]; 0=미적용(충실 코어)')
    ap.add_argument('--out', default='results')
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)

    dem, lc, dx = load_rasters(args.dem, args.landcover, args.res, args.lc_field)
    lc_f, valid = fill_nodata_nearest(lc)
    print(f"[grid] {dem.shape[1]}x{dem.shape[0]} dx={dx} valid {100*valid.mean():.1f}% "
          f"elev {dem.min():.0f}~{dem.max():.0f} m  tau_ent={args.tau_ent} h")
    rows = []
    for season in ['spring','summer','autumn','winter']:
        c = {}
        for env in ['DE','KR']:
            a, z0 = build_arrays(lc_f, season, env)
            H, V, Pmax = run_one(dem, a, z0, season, env, dx, args.hours, args.tau_ent)
            c[env] = dict(H=H, V=V, Pmax=Pmax)
            np.save(os.path.join(args.out, f"H_{season}_{env}.npy"), H)
        Hde, Hkr = float(np.mean(c['DE']['H'][valid])), float(np.mean(c['KR']['H'][valid]))
        Vde, Vkr = float(np.mean(c['DE']['V'][valid])), float(np.mean(c['KR']['V'][valid]))
        rows.append(dict(season=season, Pmax_KR=round(c['KR']['Pmax'],2),
            H_DE=round(Hde,2), H_KR=round(Hkr,2), dH_pct=round(100*(Hkr/Hde-1),1),
            v_DE=round(Vde,3), v_KR=round(Vkr,3), dv_pct=round(100*(Vkr/Vde-1),1),
            zonal_dH=zonal(lc, c['KR']['H']-c['DE']['H'], valid)))
        print(f"  {season:6}: H {Hde:.2f}->{Hkr:.2f} m  dH={rows[-1]['dH_pct']:+.1f}%  dv={rows[-1]['dv_pct']:+.1f}%")
    json.dump({'meta':{'res':args.res,'hours':args.hours,'tau_ent_h':args.tau_ent,
               'alpha':'Suwon v4.0.0','v':'layer-mean'},'rows':rows},
              open(os.path.join(args.out,'paired_results.json'),'w',encoding='utf-8'),
              ensure_ascii=False, indent=2)
    md = ["| Season | Pmax(W/m2) | H_DE(m) | H_KR(m) | dH(%) | v_DE | v_KR | dv(%) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['season']} | {r['Pmax_KR']:.1f} | {r['H_DE']} | {r['H_KR']} | "
                  f"{r['dH_pct']:+.1f} | {r['v_DE']} | {r['v_KR']} | {r['dv_pct']:+.1f} |")
    open(os.path.join(args.out,'table9.md'),'w',encoding='utf-8').write("\n".join(md))
    print("\n".join(md))


if __name__ == '__main__':
    main()
