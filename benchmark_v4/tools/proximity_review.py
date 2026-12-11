"""Verify the world-space ray segments independently, then render the saved episode."""
import argparse
import json
from pathlib import Path
import subprocess
from shutil import copyfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from benchmark_v4.data.io import file_hash, publish_json
from benchmark_v4.tools.cad_view import PadView
from benchmark_v4.data.sensor_contract import sensor_definition


def verify(data, meta):
    t, sites, pose = (data[k] for k in ('time_s','sites_pad_m','pad_pose_world_xyzw'))
    center, dist, hits = (data[k] for k in ('center_world_m','distance_m','hit_mask'))
    radius, limit = float(data['radius_m']), float(data['max_range_m'])
    np.testing.assert_array_equal(sites, sensor_definition()['layout']['surface_xyz_m'])
    np.testing.assert_allclose(t, np.arange(1201)/200, rtol=0, atol=1e-14)
    if dist.shape!=(len(t),80) or hits.shape!=dist.shape or hits.dtype!=bool:
        raise ValueError('Unexpected array layout')
    np.testing.assert_array_equal(np.isfinite(dist), hits)
    if not np.isnan(dist[~hits]).all():
        raise ValueError('A missed ray must carry NaN')
    rotation=Rotation.from_quat(pose[3:])
    origins=rotation.apply(sites)+pose[:3]
    normal=rotation.apply([0.,0.,1.])
    # For every finite ray segment, find its closest point to the centre.
    # Bisect from the ray origin to that point to find the first occupied point.
    offset=origins[None,:,:]-center[:,None,:]
    upper=np.clip(-offset@normal,0.,limit)
    def inside(s):
        return np.linalg.norm(offset+s[:,:,None]*normal,axis=2)<=radius
    ref_hit=inside(upper)
    np.testing.assert_array_equal(hits,ref_hit)
    lower=np.zeros_like(upper)
    if inside(lower).any():
        raise ValueError('Sphere touched a ray origin')
    for _ in range(44):
        mid=(upper+lower)*.5
        occupied=inside(mid)
        upper=np.where(occupied,mid,upper)
        lower=np.where(occupied,lower,mid)
    error=float(abs(upper[hits]-dist[hits]).max())
    hold=(t>=2.)&(t<=3.)
    np.testing.assert_array_equal(hits[hold],np.broadcast_to(hits[hold][0],hits[hold].shape))
    hold_values=dist[hold][:,hits[hold][0]]
    hold_span=float(np.ptp(hold_values,axis=0).max())
    hold_error=float(abs(dist[hold,33]-.002).max())
    if not np.isfinite(hold_error) or hold_error>1e-6 or hold_span>1e-7 or error>1e-8:
        raise ValueError('Hold gap, static jitter or independent range check failed')
    sweep=(t>=3.)&(t<=4.6)
    closest=np.argmin(np.where(hits,dist,np.inf),axis=1)
    series=closest[sweep]
    ordered=series[np.r_[True,np.diff(series)!=0]].tolist()
    if ordered!=list(range(33,39)) or hits[t<=.4].any() or hits[t>=5.85].any():
        raise ValueError(f'Unexpected sweep or out-of-range response: {ordered}')
    local=rotation.inv().apply(center-pose[:3])
    min_clearance=float(np.min(local[:,2])-radius-sites[:,2].max())
    if min_clearance<=0:
        raise ValueError('Sphere crossed the highest sensing terrace')
    return dict(raw_sha256=meta['array_sha256'],frames=len(t), rays_tested=int(dist.size), hits=int(hits.sum()),
                hit_mask_mismatches=0, max_bisection_error_m=error,hold_gap_m=float(dist[hold,33].mean()),
                hold_gap_max_error_m=hold_error,hold_max_channel_span_m=hold_span,sweep_nearest_channels=ordered,
                min_gap_above_highest_terrace_m=min_clearance,
                max_position_tracking_error_m=float(np.linalg.norm(local-data['command_center_pad_m'],axis=1).max()),
                passed=True)


def render(data, out):
    from matplotlib import colormaps, font_manager
    sz=(1280,720)
    fontfile=font_manager.findfont('DejaVu Sans')
    fonts={n:ImageFont.truetype(fontfile,n) for n in (15,18,21,24,32)}
    def label(draw,xy,s,n=18,color='#20354a'):
        draw.text(xy,s,font=fonts[n],fill=color)
    surface=np.asarray(data['sites_pad_m'])*1000
    rot=Rotation.from_quat(data['pad_pose_world_xyzw'][3:])
    centers=rot.inv().apply(data['center_world_m']-data['pad_pose_world_xyzw'][:3])*1000
    distances=data['distance_m']*1000
    t=data['time_s']
    view = PadView(False, (586, 322))
    corner = (35, 158)
    def proj(point_mm):
        return tuple(np.rint(view.project(point_mm / 1000.)[:2] + corner).astype(int))
    bg=Image.new('RGB',sz,'#f3f6f7'); canvas=ImageDraw.Draw(bg)
    label(canvas,(34,14),'Universa80   /   Proximity',32)
    label(canvas,(866,30),'Newton CPU     /     200 Hz     /     80 rays',18)
    canvas.rounded_rectangle((24,79,634,496),12,fill='white')
    canvas.rounded_rectangle((650,79,1256,496),12,fill='white')
    label(canvas,(44,91),'Sphere and reference CAD',21)
    label(canvas,(675,91),'Forward gap per taxel',21)
    cmap=colormaps['viridis_r']
    def colour(mm):
        return tuple(int(255*v) for v in cmap(np.clip(mm/20,0.,1.))[:3])
    for j in range(180):
        canvas.line((1010+j,242,1010+j,258),fill=colour(20*j/179))
    label(canvas,(1008,264),'0',15);label(canvas,(1140,264),'20 mm',15)
    canvas.rectangle((1010,305,1032,327),fill='#dce2e5')
    label(canvas,(1042,303),'No hit',18)
    canvas.rounded_rectangle((24,511,1256,700),12,fill='white')
    label(canvas,(44,519),'Nearest valid gap  (mm)',21)
    def plot(ti,di):
        return (int(88+1115*ti/6),int(657-4.1*di))
    for mm in (0,10,20):
        y=plot(0,mm)[1]; canvas.line((88,y,1203,y),fill='#dde4e7');label(canvas,(48,y-9),str(mm),15)
    for sec in range(7):
        x=plot(sec,0)[0]; label(canvas,(x-4,665),str(sec)+' s',15)
    nearest=np.min(np.where(np.isfinite(distances),distances,np.inf),axis=1)
    for i in range(1,len(t)):
        if np.isfinite(nearest[i-1:i+1]).all():
            canvas.line((plot(t[i-1],nearest[i-1]),plot(t[i],nearest[i])),fill='#177a78',width=3)
    path=out/'proximity.mp4'
    encoder=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
        '-r','25','-i','-','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    try:
        # 6.0 s at real time, sample every eighth native frame.
        for i in range(0,len(t)-1,8):
            img=bg.copy();draw=ImageDraw.Draw(img); hit=data['hit_mask'][i]
            phase=('Approach' if t[i]<2 else 'Stationary' if t[i]<3 else 'Lateral sweep' if t[i]<4.6
                   else 'Stationary' if t[i]<4.95 else 'Retract')
            label(draw,(44,128),f'{t[i]:.2f} s    {phase}',18)
            sphere = ('sphere', np.r_[centers[i]/1000., 0., 0., 0., 1.], [float(data['radius_m'])])
            assembly = view.frame([(np.zeros(3), np.eye(3))], [sphere])
            img.paste(Image.fromarray(assembly), corner)
            for p,d in zip(surface[hit],distances[i,hit]):
                draw.line([proj(p), proj(p+[0,0,d])], fill='#16a091', width=2)
            for idx,val in enumerate(distances[i]):
                row,col=divmod(idx,8);x=703+col*33;y=140+(9-row)*32
                draw.rounded_rectangle((x,y,x+29,y+28),4,fill=colour(val) if hit[idx] else '#dce2e5')
            label(draw,(689,461),'+u to right    /    +v upwards',15)
            label(draw,(1008,147),f'{hit.sum()} / 80 hit',24)
            value=f'{nearest[i]:.2f} mm' if hit.any() else 'Out of range'
            label(draw,(1008,189),value,21)
            x=plot(t[i],0)[0];draw.line((x,563,x,658),fill='#c16d29',width=2)
            if hit.any():
                x,y=plot(t[i],nearest[i]);draw.ellipse((x-4,y-4,x+4,y+4),fill='#c16d29')
            if i==800:
                img.save(out/'preview.png')
            encoder.stdin.write(img.tobytes())
    finally:
        encoder.stdin.close()
        if encoder.wait()!=0:
            raise RuntimeError('ffmpeg encoding failed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture',type=Path)
    p.add_argument('output',type=Path)
    cfg=p.parse_args()
    meta=json.loads((cfg.capture/'capture.json').read_text())
    path=cfg.capture/'episode.npz'
    if file_hash(path)!=meta['array_sha256']:
        raise ValueError('Changed episode')
    with np.load(path,allow_pickle=False) as data:
        metrics=verify(data,meta)
        cfg.output.mkdir(parents=True,exist_ok=False)
        render(data,cfg.output)
    metrics['video_sha256']=file_hash(cfg.output/'proximity.mp4')
    publish_json(cfg.output/'validation.json',metrics)

    copyfile(path, cfg.output/'episode.npz')
    copyfile(cfg.capture/'capture.json', cfg.output/'capture.json')
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Universa80 接近觉</title>
<style>body{{max-width:980px;margin:2.5rem auto;padding:0 1rem;font:16px/1.65 system-ui;color:#20354a}}video{{width:100%;background:#eef2f3}}a{{color:#106d75}}h1{{line-height:1.2}}</style>
<h1>Universa80 单球接近觉</h1>
<p>球靠近指垫，在第 33 号触元正上方保持 1 秒，随后横扫并撤离。左图按 Newton 实际位姿绘制，右图为 80 个触元沿外法向的首次命中距离。灰色表示 20 mm 量程内未命中。</p>
<video controls playsinline preload="metadata" poster="preview.png" src="proximity.mp4"></video>
<p>停驻读数 {metrics['hold_gap_m']*1000:.5f} mm，全部命中触元的最大静止波动 {metrics['hold_max_channel_span_m']*1000:g} mm。
横扫最近通道依次为 33、34、35、36、37、38（从 0 编号）。下方曲线取每帧最近有效触元，会随采样位置及 CAD 凸纹高度轻微变化。</p>
<p>6 秒轨迹共 {metrics['frames']} 个采样时刻（含初态），每秒 200 帧。世界坐标系的独立线段检查与解析法在 {metrics['rays_tested']:,} 次查询上的命中判定一致。数值为仿真几何距离。</p>
<p><a href="proximity.mp4">视频</a> · <a href="episode.npz">距离、命中掩码与位姿</a> · <a href="validation.json">验收指标</a> · <a href="capture.json">运行配置</a></p></html>"""
    (cfg.output/'index.html').write_text(page, encoding='utf-8')
