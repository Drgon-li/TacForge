"""Render Universa80 CAD and synchronized force data from the published examples."""
import argparse
import json
from functools import lru_cache
from pathlib import Path
import subprocess

from matplotlib import colormaps, font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from benchmark_v4.paths import ROOT
from benchmark_v4.tools.cad_view import PadView
from benchmark_v4.v41 import Episode


METHODS = dict(rigid="Rigid multi-box", spring_balls="Spring balls", flex="FEM",
               hydroelastic="Hydroelastic", sdf="SDF patch", elastic="Finite-layer kernel")
ACTIONS = dict(diagonal="Translation reversal", yaw="Rotation reversal", grasp="Two-finger grasp")
INK = '#17313a'
TEAL = '#187f79'
MUTED = '#486169'
SIZE = (1200, 704)
STEP = 4
FPS = 25


@lru_cache(maxsize=24)
def font(size, bold=False):
    style = font_manager.FontProperties(family='DejaVu Sans',weight='bold' if bold else 'normal')
    return ImageFont.truetype(font_manager.findfont(style),size)


def text(draw, xy, value, size=17, fill=INK, bold=False):
    draw.text(xy,str(value),font=font(size,bold),fill=fill)


def sample(row):
    episodes = [Episode(ROOT.parent / p) for p in row['pads']]
    with np.load(ROOT.parent / row['motion'],allow_pickle=False) as source:
        motion = {k:source[k] for k in source.files}
    for episode in episodes:
        if episode.metadata['source_uuid'] != str(motion['source_uuid']):
            raise ValueError('Pose and force must share the same source')
        np.testing.assert_array_equal(episode.arrays['time_s'],motion['time_s'])
    return episodes,motion


def resultant(a):
    return a['force_uvn_N'].sum(1)+a['outside_force_uvn_N']


def trace(action,kind,arrays):
    if kind=='normal':
        return 'Total compression (N)', sum(-resultant(a)[:,2] for a in arrays)
    if action=='grasp':
        return 'Object support along world Z (N)', sum(-(resultant(a)@a['basis_world'].T)[:,2] for a in arrays)
    a,=arrays
    if action=='yaw':
        moment = a.get('estimated_yaw_moment_Nm')
        if moment is None:
            moment = a['source_wrench_uvn'][:,5]
        return 'Yaw moment (mN·m)', 1000*moment
    return 'Shear along drive direction (N)',resultant(a)[:,:2].sum(1)/np.sqrt(2)


def color_table(kind):
    vals=colormaps['magma' if kind=='tangent' else 'viridis'](np.linspace(.12,.95,256))[:,:3]
    return [tuple(c) for c in np.uint8(255*vals)]


def draw_array(draw,force,valid,center,pitch,kind,limit,lut):
    for j,(f,v) in enumerate(zip(force,valid)):
        x=center[0]+(j%8-3.5)*pitch
        y=center[1]-(j//8-4.5)*pitch
        if not v.all():
            draw.text((x-4,y-8),'×',font=font(13),fill='#626a73')
            continue
        shear=np.hypot(*f[:2])
        amp=max(-f[2],0) if kind=='normal' else shear
        level=min(amp/limit,1.)
        color=lut[round(255*level)] if amp>1e-10 else '#dae1e2'
        if kind=='normal':
            r=pitch*.36
            draw.rounded_rectangle((x-r,y-r,x+r,y+r),radius=3,fill=color)
        else:
            draw.ellipse((x-2,y-2,x+2,y+2),fill='#bdcbcd')
            if shear<=1e-10:
                continue
            u,vv=f[0]/shear,-f[1]/shear
            length=pitch*.82*np.sqrt(level)
            tip=np.array([x,y])+length*.68*np.array([u,vv])
            tail=tip-length*np.array([u,vv])
            draw.line([tuple(tail),tuple(tip)],fill=color,width=3)
            shoulder=tip-min(length*.5,6.)*np.array([u,vv])
            wings=min(length*.3,3.8)*np.array([-vv,u])
            draw.polygon([tuple(tip),tuple(shoulder+wings),tuple(shoulder-wings)],fill=color)


def render(row, output, preview=False):
    episodes,motion=sample(row)
    arrays=[e.arrays for e in episodes]
    grasp=row['action']=='grasp'
    view=PadView(grasp)
    obj=str(motion['geometry'])
    t=motion['time_s']
    output.mkdir(parents=True,exist_ok=True)
    for kind in ('normal','tangent'):
        limit=(.45 if kind=='normal' else .08) if grasp else (.025 if kind=='normal' else .015)
        lut=color_table(kind)
        caption,curve=trace(row['action'],kind,arrays)
        base=Image.new('RGB',SIZE,'#f1f5f4')
        d=ImageDraw.Draw(base)
        text(d,(30,16),'Universa80',31,bold=True)
        text(d,(250,26),f"{METHODS[row['method']]}   /   {ACTIONS[row['action']]}",21)
        text(d,(900,27),'Solver force' if row['semantics']=='native' else 'Estimated force',18,MUTED)
        d.rounded_rectangle((24,79,592,522),12,fill='white')
        d.rounded_rectangle((606,79,1176,522),12,fill='white')
        text(d,(42,93),'Assembly and grasped sphere' if grasp else 'Assembly and probe',20,bold=True)
        text(d,(625,93),'Normal compression' if kind=='normal' else 'Tangential force on pad',20,bold=True)
        centers=[(762,304),(1022,304)] if grasp else [(885,303)]
        pitch=26 if grasp else 28
        for n,(x,y) in enumerate(centers):
            text(d,(x-70,136),('Left pad' if n==0 else 'Right pad') if grasp else 'Sensing surface',15,MUTED)
        text(d,(632,464),'+u right   /   +v up',15,MUTED)
        for j in range(160):d.line((851+j,472,851+j,482),fill=lut[255*j//159])
        text(d,(846,486),'0',13,MUTED)
        text(d,(981,486),f'{1000*limit:g} mN / taxel',13,MUTED)
        d.rounded_rectangle((24,538,1176,687),12,fill='white')
        text(d,(42,551),caption,17,bold=True)
        ylo=min(0.,curve.min());yhi=max(0.,curve.max());margin=max((yhi-ylo)*.08,1e-6)
        ylo-=margin;yhi+=margin
        xs=115+np.arange(len(t))/(len(t)-1)*1025
        ys=648-(curve-ylo)/(yhi-ylo)*66
        for val in (ylo,0.,yhi):
            y=648-(val-ylo)/(yhi-ylo)*66
            d.line((113,y,1140,y),fill='#e7ecec')
        text(d,(43,579),f'{yhi:.3g}',14,MUTED);text(d,(43,636),f'{ylo:.3g}',14,MUTED)
        d.line(list(zip(xs,ys)),fill=TEAL,width=2)
        text(d,(112,656),'0 s',14,MUTED);text(d,(1097,656),f'{t[-1]:.2f} s',14,MUTED)
        indices=np.arange(0,len(t),STEP)
        if preview:
            indices=[indices[len(indices)//2]]
        else:
            path=output/(kind+'.mp4')
            encoder=subprocess.Popen(['ffmpeg','-hide_banner','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                '-s','1200x704','-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','veryfast','-threads','2',
                '-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
        try:
            for i in indices:
                pads=[(a['origin_world_m'][i] if grasp else np.zeros(3),a['basis_world']) for a in arrays]
                scene=view.frame(pads,[(obj,motion['object_pose_world_xyzw'][i],motion['size_m'])])
                frame=base.copy();frame.paste(Image.fromarray(scene),(33,126));draw=ImageDraw.Draw(frame)
                text(draw,(47,138),f'{t[i]:.3f} s',18,MUTED)
                for c,a in zip(centers,arrays):
                    draw_array(draw,a['force_uvn_N'][i],a['valid'][i],c,pitch,kind,limit,lut)
                x,y=xs[i],ys[i]
                draw.line((x,578,x,650),fill='#5f7173')
                draw.ellipse((x-3,y-3,x+3,y+3),fill=TEAL)
                text(draw,(900,549),f'{curve[i]:+.4f}',18,TEAL)
                if preview:
                    frame.save(output/(kind+'.png'))
                else:
                    encoder.stdin.write(frame.tobytes())
        finally:
            if not preview:
                encoder.stdin.close()
                if encoder.wait():raise RuntimeError('FFmpeg encoding failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method',choices=METHODS)
    parser.add_argument('action',choices=ACTIONS)
    parser.add_argument('output',type=Path)
    opt=parser.parse_args()
    rows=json.loads((ROOT.parent/'examples/samples.json').read_text())
    row,=[r for r in rows if r['method']==opt.method and r['action']==opt.action]
    if opt.output.exists():raise FileExistsError(opt.output)
    render(row,opt.output)
