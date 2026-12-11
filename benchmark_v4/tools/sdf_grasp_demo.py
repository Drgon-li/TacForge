"""Publish the V4.1 SDF grasp review from two native Newton captures."""

import argparse
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from benchmark_v4.tools.cad_view import PadView
import numpy as np

from benchmark_v4.data.io import file_hash, publish_bytes, publish_json
from benchmark_v4.data.provenance import uuid7
from benchmark_v4.data.sensor_contract import taxel_uv_m
from benchmark_v4.observations.sdf_grasp import estimate
from benchmark_v4.paths import owned_output


def render(out, data, result, cfg, scale):
    mg = cfg['mass_kg']*cfg['gravity_mps2']
    t, poses = data['time_s'], data['pose']
    raw, sdf = data['native_on_ball_N'], result['shear_world_N']
    summed_native = np.sum(raw,axis=(1,2))[:,2]
    summed_est = np.sum(sdf,axis=(1,2))[:,2]
    uv, points = 1000*taxel_uv_m(), 1000*result['query_uv_m']
    expected_shape = (128,160,2,2)
    xs = points[:,0].reshape(expected_shape).transpose(0,2,1,3).reshape(256,320)[:,0]
    ys = points[:,1].reshape(expected_shape).transpose(0,2,1,3).reshape(256,320)[0]
    depths = result['depth_m']
    basis = data['pad_basis_world']
    fig = plt.figure(figsize=(13,7.4),dpi=100)
    outer = fig.add_gridspec(2,3,height_ratios=[2.65,1.05],left=.065,right=.96,
                             top=.86,bottom=.16,hspace=.35,wspace=.30)
    scene, left, right = [fig.add_subplot(outer[0,i]) for i in range(3)]
    curve = fig.add_subplot(outer[1,:])
    fig.suptitle(f'Universa80  /  SDF grasp readout  /  {cfg["mass_kg"]*1000:.0f} g sphere',
                 x=.065,ha='left',fontweight='bold',fontsize=17)
    status = fig.text(.065,.9,'',fontfamily='monospace',fontsize=10,color='#34475a')
    view = PadView(True, (420, 400))
    def assembly(i):
        pads = [(poses[i,j+1,:3], basis[j]) for j in range(2)]
        return view.frame(pads, [('sphere', poses[i,0], [cfg['radius_m']])])
    scene.set_title('Universa80 two-pad grasp')
    scene.axis('off')
    assembly_image = scene.imshow(assembly(0))
    depth_images, arrows = [], []
    for i,ax in enumerate((left,right)):
        im = ax.imshow(np.zeros((320,256)),origin='lower',extent=(xs[0],xs[-1],ys[0],ys[-1]),
                       cmap='Blues',norm=Normalize(0,scale['depth_mm']),interpolation='nearest')
        ax.scatter(*uv.T,s=9,color='#536f7f',alpha=.65)
        arrow = ax.quiver(*uv.T,np.zeros(80),np.zeros(80),np.zeros(80),
                          angles='xy',scale_units='xy',scale=1.,cmap='plasma',
                          clim=(0,scale['shear_N']),width=.017,
                          edgecolor='#382231',linewidth=.30)
        ax.set(xlim=(-10,10),ylim=(-12.5,12.5),title=f'{"Left" if i==0 else "Right"} pad   |   +v up',
               xlabel='Local u (mm)',ylabel='Local v (mm)')
        depth_images.append(im)
        arrows.append(arrow)
    cb = fig.colorbar(depth_images[1],ax=[left,right],shrink=.85,pad=.03)
    cb.set_label('SDF depth (mm)')
    curve.axhline(mg,color='#929ca9',linestyle=':',label='Weight')
    curve.plot(t,summed_native,color='#16818c',linewidth=2.2,label='Newton native +Z')
    curve.plot(t,summed_est,color='#b65236',linestyle='--',linewidth=1.7,label='SDF estimated +Z')
    curve.fill_between(cfg['hold_s'],0,mg*1.3,color='#c9d1d8',alpha=.23)
    curve.set(xlim=(0,t[-1]),ylim=(-.025,max(.29,mg*1.4)),ylabel='Upward force (N)',xlabel='Simulation time (s)')
    curve.legend(loc='upper left',ncols=3,fontsize=9)
    cursor = curve.axvline(0.,color='#364b67',linewidth=1.)
    fig.text(.44,.080,'Arrow direction shows pad force on the ball. Common color scale',
             fontsize=9,color='#34475a')
    bar_axis = fig.add_axes([.458,.053,.28,.012])
    cbar = fig.colorbar(arrows[0],cax=bar_axis,orientation='horizontal')
    cbar.set_label('Tangential magnitude (N/taxel)',fontsize=8)
    cbar.ax.tick_params(labelsize=8)

    with subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgba','-s','1300x740',
                           '-r','24','-i','-','-an','-c:v','libx264','-threads','2','-pix_fmt','yuv420p',
                           '-movflags','+faststart',str(out)],stdin=subprocess.PIPE) as enc:
        for i in range(0,len(t),4):
            cursor.set_xdata([t[i],t[i]])
            assembly_image.set_data(assembly(i))
            for j in range(2):
                heat = depths[i,j].reshape(expected_shape).transpose(0,2,1,3).reshape(256,320).T
                depth_images[j].set_data(1000*heat)
                local = sdf[i,j]@basis[j]
                mag = np.linalg.norm(local[:,:2],axis=1)
                normalized = np.divide(local[:,:2],mag[:,None],out=np.zeros_like(local[:,:2]),
                                       where=mag[:,None]>1e-9)
                vector = normalized*(1.75*np.clip(mag[:,None]/scale['shear_N'],0,1)**.45)
                arrows[j].set_UVC(vector[:,0],vector[:,1],np.ma.masked_where(~(mag>1e-9),mag))
            e = f'{summed_est[i]:+.3f} N' if np.isfinite(summed_est[i]) else '   unavailable'
            status.set_text(f'{t[i]:4.2f} s    {result["mode"][i].replace("_"," "):17s}'
                            f'    Newton {summed_native[i]:+.3f} N    SDF {e}')
            fig.canvas.draw()
            enc.stdin.write(fig.canvas.buffer_rgba())
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError(f'ffmpeg failed for {out}')
    plt.close(fig)


def review(data, result, cfg):
    t = data['time_s']
    hold = (t >= cfg['hold_s'][0]) & (t < cfg['hold_s'][1])
    native = data['native_on_ball_N'][hold].sum(axis=2)[:,:,2]
    estimated = result['shear_world_N'][hold].sum(axis=2)[:,:,2]
    mg = cfg['mass_kg']*cfg['gravity_mps2']
    reference = np.linalg.norm(data['floor_on_ball_N'][hold],axis=1)
    sticking = result['mode'][hold]=='sticking'
    supported = reference.max() < 1e-5
    if not supported or not sticking.all():
        raise ValueError(f'Hold gate failed: floor {reference.max():.5g}, modes {np.unique(result["mode"][hold],return_counts=True)}')
    residual = np.abs(estimated.sum(axis=1)-native.sum(axis=1))
    native_err = np.abs(native.sum(axis=1)-mg)
    if max(np.percentile(residual,95),np.percentile(native_err,95)) > max(.01*mg,1e-5):
        raise ValueError('Hold force deviates from Newton or actual weight by more than 1% at p95')
    air = data['pose'][:,0,2] > cfg['radius_m']+.001
    slip = (t>2.03) & air & (result['mode']=='sliding')
    if not slip.any() or np.linalg.norm(data['floor_on_ball_N'][-1]) < .9*mg:
        raise ValueError('Failed to observe release slip and return to floor')
    onsets = np.flatnonzero(slip)
    upper = np.percentile(result['phase_times_s'][hold],95,axis=0)*1000
    return dict(weight_N=mg, hold_frames=int(hold.sum()), hold_sticking_frames=int(sticking.sum()),
        hold_object_rise_mm=float(1000*(np.median(data['pose'][hold,0,2])-np.median(data['pose'][(t>=.40)&(t<.55),0,2]))),
        hold_drift_z_um=float((data['pose'][hold,0,2].max()-data['pose'][hold,0,2].min())*1e6),
        native_vertical_per_pad_N=native.mean(axis=0).tolist(),
        sdf_vertical_per_pad_N=estimated.mean(axis=0).tolist(),
        native_weight_error_p95_N=float(np.percentile(native_err,95)),
        sdf_native_fz_error_p95_N=float(np.percentile(residual,95)),
        max_floor_hold_N=float(reference.max()), observed_sliding_at_s=float(t[onsets[0]]),
        hold_ms_p50=(np.median(result['phase_times_s'][hold],axis=0)*1000).tolist(),
        hold_ms_p95=upper.tolist(), max_hold_slip_mm_s=float(result['peak_reference_slip_speed_mps'][hold].max()*1000),
        timing_columns=['two_pad_SDF_geometry','stick_or_slide_solve','total_observation'],
        cad_setup_s=result['cad_setup_s'], state_counts=dict(zip(*[a.tolist() for a in np.unique(result['mode'],return_counts=True)])))


def publish(source, out):
    out.mkdir(parents=True)
    datasets = []
    for target in ('10g','22g'):
        base = source/target
        cfg = json.loads((base/'capture.json').read_text())
        with np.load(base/'capture.npz',allow_pickle=False) as d:
            data = dict(d)
        np.testing.assert_allclose(np.diff(data['time_s']),1./cfg['native_hz'],rtol=0.,atol=1e-12)
        result = estimate(data,cfg)
        metrics = review(data,result,cfg)
        print(target,metrics,flush=True)
        datasets.append((target,data,result,cfg,metrics))

    scale = dict(depth_mm=max(np.max(row[2]['depth_m'])*1000 for row in datasets),
                 shear_N=max(np.nanmax(np.linalg.norm(row[2]['shear_world_N'],axis=-1)) for row in datasets))
    for target,data,result,cfg,metrics in datasets:
        case = out/target
        case.mkdir()
        render(case/'demo.mp4',data,result,cfg,scale)
        np.savez_compressed(case/'sdf_observations.npz',time_s=data['time_s'], **result)
        publish_json(case/'report.json',dict(
            uuid=uuid7(),parent_uuid=cfg['uuid'],native=cfg, metrics=metrics, video_scale=scale,
            coupling_mode='observation_only', normal_load_source='actual applied axial jaw drive at the native step',
            force_units='N', force_convention='world xyz, force of pad on sphere',
            static_method='minimum weighted tangential force under known wrench balance and circular Coulomb limits',
            moving_method='Coulomb sliding on the reference rigid CAD witness; no torsional point-moment channel',
            validity='NaN shear for unresolved equilibrium and floor-supported frames, not zero; mode stores reason',
            hashes={str(path.name):file_hash(path) for path in
                    (source/target/'capture.npz',source/target/'capture.json',case/'demo.mp4',case/'sdf_observations.npz')},
            source_hashes={'publisher':file_hash(Path(__file__)),
                           'observer':file_hash(Path(__file__).resolve().parents[1]/'observations/sdf_grasp.py')}))
    videos=''.join(
        f'<section><h2>{key} · 重力 {row["weight_N"]:.3f} N</h2>'
        f'<p>停稳段每指向上力：Newton {row["native_vertical_per_pad_N"][0]:.3f} / '
        f'{row["native_vertical_per_pad_N"][1]:.3f} N，SDF {row["sdf_vertical_per_pad_N"][0]:.3f} / '
        f'{row["sdf_vertical_per_pad_N"][1]:.3f} N。<a href="{key}/report.json">数值报告</a></p>'
        f'<video controls preload="metadata" src="{key}/demo.mp4" width="100%"></video></section>'
        for key,_,_,_,row in datasets)
    page='''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>V4.1 SDF 静摩擦夹球</title><style>
body{max-width:1100px;margin:36px auto;padding:0 20px;background:#f1f5f8;color:#142f42;font:16px/1.6 system-ui,sans-serif}
section{margin:30px 0;padding:14px 20px 20px;background:white;border:1px solid #d6dfe7;border-radius:10px}
h1,h2,p{margin:.45em 0}a{color:#1c617c}
</style><h1>V4.1 SDF 静摩擦夹球</h1><p>两颗球外形相同。左图是 Newton 推进的抓取，蓝色是 SDF 接触深度，箭头是两片 80 点阵列上的估计切向力。两段视频使用相同色标。</p>
<p>先夹紧、提起，停住后看向上的箭头。随后松夹，较重的球先滑落。底部曲线对比两指向上合力。左右垫各 80 点，箭头表示垫对球的作用力。</p><p>这是观测侧估计。已知球质量和实际夹爪驱动力，SDF 根据接触几何估计分布。球的运动和原生反力由弹簧小球动力学推进。</p>'''
    publish_bytes(out/'index.html',(page+videos+'</html>').encode())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    publish(args.source,owned_output(args.output))


if __name__=='__main__':
    main()
