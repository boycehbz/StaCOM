"""Local upload demo for the MIX four-hand contact predictor."""
import base64
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import torch
import trimesh
from jinja2 import Environment, FileSystemLoader
from matplotlib.figure import Figure
from werkzeug.exceptions import HTTPException
from werkzeug.serving import run_simple
from werkzeug.wrappers import Request, Response

from mix.demo.outputs import RELEASE_CONTACT
from mix.demo.render_smooth_touch import SIZE, encoder, render_mode
from mix.touch.predict import build_fixed_condition, infer
from model.contact import load_checkpoint
from utils.camera import clean_mesh, make_spheres, world_vertices
from utils.storage import validate_trajectory
from utils.video import verify_video


TEMPLATE = Environment(loader=FileSystemLoader(Path(__file__).parent), autoescape=True).get_template(
    'contact_viewer.html')
COLORS = ((.12, .72, .32, 1.), (.95, .42, .12, 1.))


def read_trajectory(upload):
    poses = np.asarray(np.load(upload.stream, allow_pickle=False), dtype=np.float32)
    try:
        return validate_trajectory(poses)
    except ValueError:
        # The original box demo stores interpolated rotation matrices with up to
        # 0.9% stretch. Keep the uploaded coordinates for both prediction and display.
        if (poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) == 0
                or not np.isfinite(poses).all() or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5)):
            raise
        rotation = poses[:, :3, :3]
        if (np.linalg.det(rotation) <= 0).any() or np.abs(np.linalg.svd(rotation, compute_uv=False) - 1).max() > .01:
            raise
        return poses


def read_gt(upload, frames):
    with np.load(BytesIO(upload.read()), allow_pickle=False) as source:
        points = np.asarray(source['points'], dtype=np.float32)
        valid = np.asarray(source['valid'])
    if (points.shape != (frames, 2, 2, 3) or valid.shape != (frames, 2, 2)
            or not np.isin(valid, [0, 1]).all() or not np.isfinite(points[valid.astype(bool)]).all()):
        raise ValueError('GT must contain world-space points (T, 2, 2, 3) and a binary valid mask (T, 2, 2).')
    return points, valid


def affordance_chart(upload):
    with np.load(BytesIO(upload.read()), allow_pickle=False) as source:
        scores = np.asarray(source['sampled_scores'], dtype=np.float32).squeeze()
    scores = np.atleast_1d(scores)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError('Affordance must contain one finite sampled_scores value per surface sample.')
    # The score-only file carries no sample coordinates. Plot its distribution
    # without assigning scores to a separately sampled set of mesh points.
    fig = Figure(figsize=(5, 2.6), layout='constrained')
    axis = fig.subplots()
    axis.hist(scores, bins=20, color='#506a89')
    axis.set(xlabel='Affordance score', ylabel='Surface samples')
    image = BytesIO()
    fig.savefig(image, format='png')
    return base64.b64encode(image.getvalue()).decode('ascii')


def visualize(files, model):
    if not files.get('mesh') or not files.get('trajectory'):
        raise ValueError('Select an OBJ mesh and a trajectory.npy file.')
    mesh = trimesh.load(files['mesh'].stream, file_type='obj', force='mesh', process=False, skip_materials=True)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all() or not mesh.area > 0:
        raise ValueError('The OBJ must contain a finite surface with nonzero area.')
    trajectory = read_trajectory(files['trajectory'])
    gt = read_gt(files['gt'], len(trajectory)) if files.get('gt') else None
    chart = affordance_chart(files['affordance']) if files.get('affordance') else None
    prediction = infer(model, build_fixed_condition(mesh, trajectory, seed=42), 'cpu')
    clips = [('Predicted contacts', prediction['points_unmasked'], prediction['valid'])]
    if gt is not None:
        clips.append(('GT contacts', *gt))

    surface = clean_mesh(mesh)
    vertices = world_vertices(surface, trajectory)
    extent = float(np.linalg.norm(surface.extents))
    radius = max(.002, extent * .027)
    offset = np.array([1.35, .9, 1.35]) * max(extent, .12)
    floor = float(vertices[..., 1].min()) - .002
    videos = []
    with TemporaryDirectory(prefix='stacom-contact-viewer-') as tmp:
        path = Path(tmp) / 'contacts.mp4'
        for title, points, valid in clips:
            nodes = []
            for actor, color in enumerate(COLORS):
                nodes.extend(make_spheres(points[:, actor:actor+1], valid[:, actor:actor+1],
                                          color, radius, f'Person {actor+1}'))
            with encoder(path) as stream:
                render_mode(stream, vertices, surface.faces, offset, floor, None, contact_nodes=nodes)
            verify_video(path, len(trajectory), 30, SIZE)
            videos.append((title, base64.b64encode(path.read_bytes()).decode('ascii')))
    return videos, chart


def create_app(model):
    @Request.application
    def app(request):
        if request.path != '/':
            return Response(status=404)
        if request.method not in ('GET', 'HEAD', 'POST'):
            return Response(status=405, headers={'Allow': 'GET, HEAD, POST'})
        videos, chart, error, status = [], None, '', 200
        if request.method == 'POST':
            request.max_content_length = 300 * 1024 * 1024
            try:
                videos, chart = visualize(request.files, model)
            except HTTPException as exc:
                error, status = exc.description, exc.code
            except (ValueError, KeyError, BadZipFile, OSError, EOFError, TypeError, IndexError) as exc:
                error, status = str(exc), 400
        return Response(TEMPLATE.render(videos=videos, chart=chart, error=error),
                        status=status, mimetype='text/html')
    return app


def main():
    torch.set_num_threads(2)
    model, _ = load_checkpoint(RELEASE_CONTACT, 'cpu')
    run_simple('127.0.0.1', 5000, create_app(model))


if __name__ == '__main__':
    main()
