"""Build a self-contained, static Universa80 review scene. Never step physics."""
import base64
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from benchmark_v4.paths import ROOT
from benchmark_v4.data.sensor_contract import sensor_definition
from benchmark_v4.data.sensor_asset import mesh_triangles, validate_asset


def review_images(output, definition):
    """CPU z-buffer views of the same CAD; no browser, Kit, or force images."""
    from PIL import Image, ImageDraw, ImageFont
    fonts = [Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'), Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')]
    font = next(p for p in fonts if p.is_file())
    titlefont, labelfont, smallfont = [ImageFont.truetype(str(font), n) for n in (30, 17, 22)]
    unit = lambda a: np.asarray(a, float) / np.linalg.norm(a)
    light, fill = unit([.5, -.4, 1]), unit([-.6, .3, .7])
    sources = {name: mesh_triangles(definition, name) * 1000 for name in ('housing', 'silicone')}
    surface = np.asarray(definition['layout']['surface_xyz_m']) * 1000
    names = []
    for filename, title, direction, up, shift, numbered in [
        ('overview.png', 'Universa80 · 外壳与硅胶', [1., -1.2, 1.2], [0, 0, 1], 0., False),
        ('taxels80.png', 'Universa80 · 原始通道编号 1–80', [0, 0, 1.], [0, 1., 0], 0., True),
        ('exploded.png', 'Universa80 · 分解装配（仅显示）', [1., -1.2, 1.2], [0, 0, 1], 12., False)]:
        zaxis = unit(direction);xaxis = unit(np.cross(up, zaxis));yaxis = np.cross(zaxis, xaxis)
        basis = np.array([xaxis, yaxis, zaxis]).T
        triangles = {k: (v + [0, 0, shift if k == 'silicone' else 0]) @ basis for k, v in sources.items()}
        vertices = np.concatenate([v.reshape(-1, 3) for v in triangles.values()])
        lo, hi = vertices[:, :2].min(0), vertices[:, :2].max(0)
        width, height = 1400, 1050
        scale = min((width-200)/(hi[0]-lo[0]), (height-210)/(hi[1]-lo[1]))
        middle = (lo+hi)/2
        def project(a):
            return np.stack([(a[..., 0]-middle[0])*scale+width/2, -(a[..., 1]-middle[1])*scale+height/2, a[..., 2]], axis=-1)
        depth = np.full((height, width), -np.inf)
        image = np.full((height, width, 3), [228, 235, 242], dtype=np.uint8)
        for name in ('housing', 'silicone'):
            world = sources[name]
            n = np.cross(world[:, 1]-world[:, 0], world[:, 2]-world[:, 0])
            n /= np.linalg.norm(n, axis=1)[:, None]
            shade = .46 + .42*np.maximum(n@light, 0) + .2*np.maximum(n@fill, 0)
            colors = np.clip(np.asarray(definition['meshes'][name]['display_material']['base_color_rgb'])[None, :] * shade[:, None]*255, 0, 255).astype(np.uint8)
            for tri, color in zip(project(triangles[name]), colors):
                x0, y0 = np.maximum(np.floor(tri[:, :2].min(0)).astype(int), [0, 0])
                x1, y1 = np.minimum(np.ceil(tri[:, :2].max(0)).astype(int), [width-1, height-1])
                if x0 > x1 or y0 > y1:
                    continue
                e, f = tri[1]-tri[0], tri[2]-tri[0]
                det = e[0]*f[1]-e[1]*f[0]
                if abs(det) < 1e-10:
                    continue
                yy, xx = np.mgrid[y0:y1+1, x0:x1+1]
                dx, dy = xx+.5-tri[0, 0], yy+.5-tri[0, 1]
                s, t = (dx*f[1]-dy*f[0])/det, (e[0]*dy-e[1]*dx)/det
                d = tri[0, 2]+s*e[2]+t*f[2]
                view = depth[y0:y1+1, x0:x1+1]
                mask = (s >= -1e-9) & (t >= -1e-9) & (s+t <= 1+1e-9) & (d > view)
                view[mask] = d[mask]
                image[y0:y1+1, x0:x1+1][mask] = color
        im = Image.fromarray(image)
        draw = ImageDraw.Draw(im)
        projected = project((surface+[0, 0, shift+.1]) @ basis)
        for i, p in enumerate(projected if filename != "overview.png" else []):
            x, y = int(round(p[0])), int(round(p[1]))
            if not (0 <= x < width and 0 <= y < height) or p[2] < depth[y, x]-.15:
                continue
            draw.ellipse((x-5, y-5, x+5, y+5), fill='#1ad985', outline='#064e32', width=1)
            if numbered:
                text = str(i+1)
                draw.text((x, y-10), text, font=labelfont, fill='#123a38', anchor='mb', stroke_width=2, stroke_fill='#e7fff5')
        draw.rectangle((0, 0, width, 75), fill='#12273a')
        draw.text((34, 20), title, font=titlefont, fill='white')
        note = '实际 CAD 装配；绿色仅为点位，不是压力。' if not numbered else 'u →  /  v ↑；编号=raw ID+1，原始顺序不变。'
        if filename == 'overview.png':
            note = 'Universa80 外壳与硅胶装配。'
        if shift:
            note = '硅胶与标记沿法向抬高 12 mm，用于装配检查；不是物理形变。'
        draw.rectangle((0, height-85, width, height), fill='white')
        draw.text((34, height-68), note, font=smallfont, fill='#23465b')
        draw.text((34, height-36), '静态 CAD 与 80 点布局，长度单位为毫米。', font=labelfont, fill='#526a7c')
        im.save(output/filename)
        names.append(filename)
    return dict(renderer='CPU triangle z-buffer + PIL; actual source CAD, no geometry replacement', files=names, physics_steps=0)


def write_usd(path, definition):
    from pxr import Usd, UsdGeom, UsdShade, UsdLux, Sdf, Gf, Vt
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Xform.Define(stage, '/World/Universa80')
    stage.GetRootLayer().customLayerData = dict(sensor_id='universa80', scope='static asset review; no physics or force samples',
        channel_order='Universa80 channel IDs 0..79', default_camera='/World/Cameras/Overview')
    for name in ('housing', 'silicone'):
        triangles = mesh_triangles(definition, name)
        points, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
        mesh = UsdGeom.Mesh.Define(stage, '/World/Universa80/' + name.title())
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr([3] * len(triangles))
        mesh.CreateFaceVertexIndicesAttr(inverse.tolist())
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(False)
        style = definition['meshes'][name]['display_material']
        color = Gf.Vec3f(*style['base_color_rgb'])
        mesh.CreateDisplayColorAttr([color])
        material = UsdShade.Material.Define(stage, '/World/Universa80/Looks/' + name.title())
        shader = UsdShade.Shader.Define(stage, str(material.GetPath()) + '/PreviewSurface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(style['metallic'])
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(style['roughness'])
        shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(1.)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        mesh.GetPrim().CreateAttribute('tacforge:sourceSHA256', Sdf.ValueTypeNames.String).Set(definition['meshes'][name]['sha256'])
    p = np.asarray(definition['layout']['surface_xyz_m']).copy()
    p[:, 2] += definition['display']['taxel_marker_offset_m']
    taxels = UsdGeom.Points.Define(stage, '/World/Universa80/TaxelGuides')
    taxels.CreatePurposeAttr(UsdGeom.Tokens.guide)
    taxels.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    taxels.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p.astype(np.float32)))
    taxels.CreateWidthsAttr([definition['display']['taxel_marker_diameter_m']] * 80)
    taxels.CreateDisplayColorAttr([Gf.Vec3f(.3, 1., .65)])
    UsdGeom.PrimvarsAPI(taxels).CreatePrimvar('raw_id', Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.vertex).Set(list(range(80)))
    taxels.GetPrim().CreateAttribute('tacforge:semantics', Sdf.ValueTypeNames.String).Set('display markers, not collision shapes or measured force')
    # The USD remains static and contains no PhysX or Newton dynamics ownership.
    for name, eye, target, up in [
        ('Overview', (.055, -.055, .065), (0., .008, -.003), (0., 0., 1.)),
        ('Top', (0., .009, .11), (0., .009, 0.), (0., 1., 0.)),
        ('Side', (.09, .006, .016), (0., .006, -.003), (0., 0., 1.))]:
        camera = UsdGeom.Camera.Define(stage, '/World/Cameras/' + name)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.0001, 10.))
        camera.CreateFocalLengthAttr(35.)
        camera.CreateHorizontalApertureAttr(32.)
        camera.CreateVerticalApertureAttr(28.)
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up)).GetInverse())
    light = UsdLux.DomeLight.Define(stage, '/World/Lighting/Ambient')
    light.CreateIntensityAttr(600.)
    key = UsdLux.DistantLight.Define(stage, '/World/Lighting/Key')
    key.CreateIntensityAttr(1800.)
    key.AddRotateXYZOp().Set(Gf.Vec3f(25, -35, -20))
    stage.GetRootLayer().Save()
    reopened = Usd.Stage.Open(str(path))
    assert UsdGeom.GetStageMetersPerUnit(reopened) == 1.
    assert UsdGeom.GetStageUpAxis(reopened) == 'Z'
    assert len(UsdGeom.Points(reopened.GetPrimAtPath('/World/Universa80/TaxelGuides')).GetPointsAttr().Get()) == 80
    max_error = 0.
    for name in ('housing', 'silicone'):
        mesh = UsdGeom.Mesh(reopened.GetPrimAtPath('/World/Universa80/' + name.title()))
        points = np.asarray(mesh.GetPointsAttr().Get())
        ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        expected = mesh_triangles(definition, name)
        error = float(abs(points[ids].reshape(-1, 3, 3) - expected).max())
        assert error < 5e-9
        max_error = max(error, max_error)
    schemas = [s for prim in reopened.Traverse() for s in prim.GetAppliedSchemas() if 'Physics' in s or 'Physx' in s]
    assert not schemas
    return dict(passed=True, file=path.name, format='USD crate; self-contained geometry and materials',
                max_vertex_roundtrip_error_m=max_error, meters_per_unit=1., up_axis='Z', channels=80,
                physics_schemas=schemas, loaded_by='pxr.Usd.Stage.Open; Isaac/Kit viewport not launched', physics_steps=0)


def build(output, usd=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    definition = sensor_definition()
    report = validate_asset(definition)
    report['usd'] = write_usd(output / 'scene.usdc', definition) if usd else dict(passed=False, reason='explicitly skipped by caller')
    report['static_views'] = review_images(output, definition)
    payload = {}
    for name in ('housing', 'silicone'):
        entry = definition['meshes'][name]
        payload[name] = base64.b64encode((ROOT / 'assets/universa' / entry['file']).read_bytes()).decode()
    template = Path(__file__).with_name('sensor_review.html').read_text()
    html = template.replace('__SENSOR_DEFINITION__', json.dumps(definition, ensure_ascii=False)).replace('__STL_PAYLOAD__', json.dumps(payload))
    assert '__SENSOR_DEFINITION__' not in html and '__STL_PAYLOAD__' not in html
    (output / 'index.html').write_text(html)
    with (output / 'taxels80.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['channel_1based', 'raw_id_0based', 'row_0based', 'column_0based', 'u_mm', 'v_mm', 'reference_surface_n_mm'])
        for i, xyz in enumerate(definition['layout']['surface_xyz_m']):
            writer.writerow([i + 1, i, i // 8, i % 8, *[round(v * 1000, 9) for v in xyz]])
    report.update(schema='tacforge.universa80_asset_review.v1', default_sensor='universa80',
                  sensor_definition_sha256=hashlib.sha256((ROOT / 'assets/universa/sensor.json').read_bytes()).hexdigest(),
                  stage='Universa80 reference geometry and channel layout',
                  viewer='offline WebGL using actual source STL triangles; no CDN, fetch, physics or synthetic tactile arrays')
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}
    report['files'] = files
    (output / 'validation.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    return dict(output=str(output.resolve()), html=str((output / 'index.html').resolve()), usd=report['usd'],
                asset_geometry_passed=report['passed'], physics_steps=0)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser();parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--without-usd', action='store_true', help='explicit browser-only build for an interpreter without pxr')
    args = parser.parse_args()
    from benchmark_v4.paths import owned_output
    print(json.dumps(build(owned_output(args.output), usd=not args.without_usd), ensure_ascii=False))
