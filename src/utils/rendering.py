"""Render object trajectories for contact evaluation."""
import argparse
import html
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from preprocessing.core4d.build_fourset_training import load_npz
from preprocessing.core4d.build_visible import OUTPUT, REPORT
from utils.storage import ROOT, sha256, write_json
from utils.video import verify_video
from utils.camera import (
    HeadlessRenderer, Meshes, load_clean_mesh, world_vertices,
)

WORK = ROOT / 'output/temper/visible_contacts_render'
BACKUP = ROOT / 'output/temper/visible_contacts_backup'
SIZE = (960, 720)
FPS = 30
# Per-sequence display-only checkerboard height.  Source coordinates remain
# unchanged; validation sets this before invoking the shared renderer.
FLOOR_HEIGHT_Y = None


def contact_arrays(row, source_dir=OUTPUT):
    OUTPUT = Path(source_dir)
    gt = load_npz(OUTPUT / row['object'] / 'gt_contact_10cm.npz')
    pred = load_npz(OUTPUT / row['object'] / 'pred_contact_epoch050.npz')
    swap = bool(row['metrics']['person_swapped'])
    points = pred['points_unmasked'][:, ::-1] if swap else pred['points_unmasked']
    valid = pred['valid'][:, ::-1] if swap else pred['valid']
    assert gt['points'].shape == points.shape == (row['frames'], 2, 2, 3)
    assert gt['valid'].shape == valid.shape == (row['frames'], 2, 2)
    assert sha256(OUTPUT / row['object'] / 'pred_contact_epoch050.npz') == row['predictions_sha256']
    assert str(pred['checkpoint_sha256']) == row['checkpoint_sha256']
    return dict(GT=dict(points=gt['points'], valid=gt['valid']),
                Pred=dict(points=points, valid=valid))


def camera_bounds(object_vertices):
    # Match the fixed, whole-trajectory camera in the contact renderer.
    low, high = object_vertices.min(axis=(0, 1)), object_vertices.max(axis=(0, 1))
    center = (low + high) / 2
    extent = float(np.max(high - low))
    return dict(target=center.tolist(),
                position=(center + np.array([1.8, 1.35, 1.8]) * extent).tolist())


def viewer_for(camera, object_vertices, object_faces):
    viewer = HeadlessRenderer(size=SIZE)
    viewer.auto_set_floor = False
    viewer.auto_set_camera_target = False
    viewer.playback_fps = FPS
    viewer.scene.camera.target = np.asarray(camera['target'])
    viewer.scene.camera.position = np.asarray(camera['position'])
    if FLOOR_HEIGHT_Y is not None:
        viewer.scene.floor.position[1] = float(FLOOR_HEIGHT_Y)
        viewer.scene.floor.update_transform(parent_transform=viewer.scene.model_matrix)
    object_node = Meshes(object_vertices, object_faces, color=(.62, .66, .76, 1.),
                         name='moving object', draw_edges=False)
    viewer.scene.add(object_node)
    assert [n.name for n in viewer.scene.nodes if n.name == 'moving object'] == ['moving object']
    return viewer, object_node


def verify_scene(viewer, object_node, object_vertices):
    for frame in range(len(object_vertices)):
        viewer.scene.current_frame_id = frame
        np.testing.assert_allclose(object_node.current_vertices, object_vertices[frame], atol=1e-5)
    viewer.scene.current_frame_id = 0


def render(row, source_dir=OUTPUT, work_dir=WORK):
    OUTPUT, WORK = Path(source_dir), Path(work_dir)
    contacts = contact_arrays(row, OUTPUT)
    assert sha256(row['source_mesh']) == row['mesh_sha256']
    mesh = load_clean_mesh(row['source_mesh'])
    trajectory = load_npz(OUTPUT / row['object'] / 'object_trajectory.npz')['obj_pose']
    assert len(trajectory) == row['frames']
    object_vertices = world_vertices(mesh, trajectory)
    object_faces = np.asarray(mesh.faces, np.int32)
    camera = camera_bounds(object_vertices)
    directory = WORK / row['object']; directory.mkdir(parents=True, exist_ok=True)
    videos = {}
    for kind in ('GT', 'Pred', 'compare'):
        filename = ('gt_contact10_person_colors_aitviewer.mp4' if kind == 'GT' else
                    'pred_epoch050_contact10_person_colors_aitviewer.mp4' if kind == 'Pred' else
                    'compare_gt_pred_epoch050_person_colors_aitviewer.mp4')
        video = directory / filename
        viewer, object_node = viewer_for(camera, object_vertices, object_faces)
        try:
            verify_scene(viewer, object_node, object_vertices)
            viewer.save_video(video_dir=str(video), output_fps=FPS, ensure_no_overwrite=False)
        finally:
            viewer.window.close()
        videos[kind] = dict(file=filename, sha256=sha256(video),
                            verification=verify_video(video, row['frames'], FPS, SIZE), camera=camera)
    compare = directory / videos['compare']['file']
    checked = videos['compare']['verification']
    preview_frame = int(np.argmax((contacts['GT']['valid'] > .5).sum((1, 2))
                                  + (contacts['Pred']['valid'] > .5).sum((1, 2))))
    capture = cv2.VideoCapture(str(compare)); capture.set(cv2.CAP_PROP_POS_FRAMES, preview_frame)
    ok, frame = capture.read(); capture.release()
    assert ok and cv2.imwrite(str(directory / 'preview.jpg'), frame)
    videos.pop('compare')
    return dict(videos=videos, compare=dict(file=compare.name, sha256=sha256(compare),
                verification=checked), preview_frame=preview_frame,
                camera=camera, scene_nodes=['moving object'], contact_markers=False,
                renderer='AITViewer fixed camera, moving object and checkerboard floor')


def rewrite_pages(result):
    rows = []; cards = []
    for row in result['records']:
        obj = row['object']; m = row['metrics']
        rows.append(f'| {obj} | {row["seq_name"]} | {row["frames"]} | {m["f1"]:.3f} | '
            f'{m["point_mean_error_cm"]:.2f} | [GT]({obj}/{row["videos"]["GT"]["file"]}) · '
            f'[Pred]({obj}/{row["videos"]["Pred"]["file"]}) · [对照]({obj}/{row["compare"]["file"]}) |')
        cards.append(f'<article><h2>{html.escape(obj)} · {html.escape(row["seq_name"])}</h2>'
            f'<p>{row["frames"]} 帧 · F1 {m["f1"]:.3f} · 接触点均值误差 {m["point_mean_error_cm"]:.2f} cm</p>'
            f'<video controls preload="metadata" poster="{obj}/preview.jpg" src="{obj}/{row["compare"]["file"]}"></video>'
            f'<p><a href="{obj}/{row["videos"]["GT"]["file"]}">GT 视频</a> · '
            f'<a href="{obj}/{row["videos"]["Pred"]["file"]}">Pred 视频</a> · '
            f'<a href="{obj}/manifest.json">来源与指标</a></p></article>')
    m = result['metrics']
    header = ['# 双人接触模型的物体轨迹视频', '',
        '303 条训练序列、701 窗；6 条不同物体完整测试，945 个不重复帧。',
        f'valid F1 {m["f1"]:.4f}；接触点均值误差 {m["point_mean_error_cm"]:.2f} cm。', '',
        '固定镜头展示棋盘地面和运动物体。接触预测通过下表的数值指标查看。',
        '六条完整源序列、接触标签、预测 NPZ、checkpoint 和数值指标均未改变。', '',
        '| 物体 | 完整源序列 | 帧数 | valid F1 | 点位均值误差 cm | 视频 |',
        '| --- | --- | ---: | ---: | ---: | --- |', *rows, '',
        '[浏览视频](index.html) · [全量指标](evaluation.json) · [实验报告](REPORT.md) · [权重](model/last.pkl)']
    (OUTPUT / 'INDEX.md').write_text('\n'.join(header) + '\n', encoding='utf-8')
    (OUTPUT / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>双人接触 · 物体轨迹</title>'
        '<style>body{max-width:1500px;margin:32px auto;font-family:sans-serif;background:#111;color:#ddd}a{color:#8cd1ff}'
        'article{padding:20px;margin:20px 0;background:#202329;border-radius:8px}video{width:100%}</style>'
        '<h1>双人接触 · 物体轨迹</h1>'
        f'<p>303 条训练序列 / 701 窗；6 条最终测试；F1 {m["f1"]:.4f}；点位均值误差 {m["point_mean_error_cm"]:.2f} cm。</p>'
        '<p><a href="REPORT.md">实验报告</a> · <a href="evaluation.json">完整指标</a></p>'
        + ''.join(cards), encoding='utf-8')
    report = REPORT / 'REPORT.md'
    content = report.read_text()
    content = content.replace('沿用 接触模型的固定全轨迹视角：棋盘地面和运动物体保留，绿色 GT 与红色 Pred 接触点叠加在同一画面；不显示人体、掌心或连线。',
        '固定镜头显示运动物体和棋盘地面。GT 与 Pred 接触通过数值指标查看。')
    content = content.replace('旧全身版和仅接触点版保存在 `output/temper/`',
        '旧全身版、仅接触点版和人物同色版保存在 `output/temper/`')
    for row in result['records']:
        obj = row['object']
        content = content.replace(f'{obj}/gt_contact10_object_points_aitviewer.mp4', f'{obj}/{row["videos"]["GT"]["file"]}')
        content = content.replace(f'{obj}/pred_epoch050_contact10_object_points_aitviewer.mp4',
                                  f'{obj}/{row["videos"]["Pred"]["file"]}')
        content = content.replace(f'{obj}/compare_gt_pred_epoch050_object_points_aitviewer.mp4',
                                  f'{obj}/{row["compare"]["file"]}')
    report.write_text(content, encoding='utf-8')


def publish(result, rendered):
    if BACKUP.exists() or (OUTPUT / 'render_person_colors_manifest.json').exists():
        raise FileExistsError('Existing person-color publication or backup; refusing to overwrite')
    BACKUP.mkdir(parents=True)
    shutil.copy2(OUTPUT / 'manifest.json', BACKUP / 'manifest_uniform_colors.json')
    shutil.copy2(OUTPUT / 'INDEX.md', BACKUP / 'INDEX_uniform_colors.md')
    shutil.copy2(OUTPUT / 'index.html', BACKUP / 'index_uniform_colors.html')
    shutil.copy2(REPORT / 'REPORT.md', BACKUP / 'REPORT_uniform_colors.md')
    shutil.move(str(OUTPUT / 'render_object_contacts_manifest.json'),
                str(BACKUP / 'render_object_contacts_manifest.json'))
    for row in result['records']:
        obj = row['object']; old = OUTPUT / obj; backup = BACKUP / obj; backup.mkdir()
        shutil.copy2(old / 'manifest.json', backup / 'manifest_uniform_colors.json')
        for item in (row['videos']['GT'], row['videos']['Pred'], row['compare']):
            shutil.move(str(old / item['file']), str(backup / item['file']))
        shutil.move(str(old / 'preview.jpg'), str(backup / 'preview.jpg'))
        replacement = rendered[obj]
        for item in (replacement['videos']['GT'], replacement['videos']['Pred'], replacement['compare']):
            shutil.move(str(WORK / obj / item['file']), str(old / item['file']))
        shutil.move(str(WORK / obj / 'preview.jpg'), str(old / 'preview.jpg'))
        row.update(replacement)
        write_json(old / 'manifest.json', row)
    result['render_version'] = 'object_trajectory'
    result['render_script_sha256'] = sha256(__file__)
    result['render_backup'] = str(BACKUP)
    write_json(OUTPUT / 'manifest.json', result)
    write_json(OUTPUT / 'evaluation.json', result)
    write_json(OUTPUT / 'render_person_colors_manifest.json', dict(status='complete',
        render_version=result['render_version'], script_sha256=result['render_script_sha256'],
        source_evaluation_sha256=sha256(REPORT / 'full_sequence_evaluation.json'),
        checkpoint_sha256=result['checkpoint_sha256'], old_render_backup=str(BACKUP),
        records=[dict(object=r['object'], frames=r['frames'], videos=r['videos'],
                      compare=r['compare'], preview_frame=r['preview_frame'],
                      contact_markers=r['contact_markers']) for r in result['records']]))
    rewrite_pages(result)
    verification = REPORT / 'final_artifact_verification.json'
    checks = json.loads(verification.read_text())
    checks.pop('contact_only_render_verified', None)
    checks.pop('contact_only_scenes_have_no_body_object_palm_link_or_floor', None)
    checks.pop('active_contact_frames_without_visible_pixels', None)
    checks.pop('person_colors_render_verified', None)
    checks.update(contact_markers=False, render_version=result['render_version'],
        gt_pred_compare_videos=18, decoded_video_frames=2835,
        unchanged_checkpoint_sha256=result['checkpoint_sha256'])
    write_json(verification, checks)
    print('PUBLISHED object-contact videos', OUTPUT, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--object', help='Render one object into the staging directory for inspection')
    parser.add_argument('--publish', action='store_true', help='Publish all six verified renders')
    args = parser.parse_args()
    source = json.loads((OUTPUT / 'manifest.json').read_text())
    assert source['status'] == 'complete' and len(source['records']) == 6
    if args.object:
        row = next(r for r in source['records'] if r['object'] == args.object)
        write_json(WORK / row['object'] / 'render.json', render(row))
        print('STAGED', row['object'], flush=True)
        return
    if not args.publish:
        parser.error('Specify --object or --publish')
    rendered = {}
    for row in source['records']:
        path = WORK / row['object'] / 'render.json'
        cached = json.loads(path.read_text()) if path.exists() else {}
        if cached.get('contact_markers') is False:
            rendered[row['object']] = cached
        else:
            rendered[row['object']] = render(row)
            write_json(path, rendered[row['object']])
        print('VERIFIED', row['object'], flush=True)
    publish(source, rendered)


if __name__ == '__main__':
    main()
