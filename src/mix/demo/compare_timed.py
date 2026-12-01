"""Make the three synchronised demo views easy to inspect on a 2-column grid."""
from mix.demo.metadata import metadata_file
from mix.demo.outputs import CONTACT_VIDEO, TRAJECTORY_VIDEO, MOTION_VIDEO
import argparse
import json
import re
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

from utils.video import verify_video


def render_ground_plan(folder, frames):
    import cv2
    import numpy as np
    import trimesh
    record, = json.loads(metadata_file(folder,'manifest.json').read_text())['records']
    spec_file=(folder/record['input_manifest']).resolve()
    spec=json.loads(spec_file.read_text())
    mesh=trimesh.load(spec_file.parent/spec['mesh'],force='mesh',process=False)
    pose=np.load(spec_file.parent/'trajectory.npy')
    assert len(pose)==frames
    xy=(pose[:,:3,:3]@mesh.bounds.mean(0)+pose[:,:3,3])[:,[0,2]]
    xy-=xy[0].copy()
    d=xy[-1]/np.linalg.norm(xy[-1])
    chord_view=xy@np.column_stack((d,[-d[1],d[0]]))
    segments=spec.get('segments')
    sketch=spec.get('sketch')
    open_route=sketch or spec.get('corner')
    chart=xy if segments or open_route else chord_view
    scale=min(720/max(np.ptp(chart[:,0]),.01),310/max(np.ptp(chart[:,1]),.01))
    def pixels(plan):
        return np.rint((plan-(chart.min(0)+chart.max(0))/2)*[scale,-scale]+[480,270]).astype('int32')
    pts=pixels(chart)
    base=np.full((540,960,3),248,np.uint8)
    if sketch:
        raw=np.array(json.loads((spec_file.parent/sketch['source']).read_text())['points_px'])
        ref=(raw-raw[0])*[1.,-1.]*sketch['metres_per_pixel']
        np.testing.assert_allclose(ref,sketch['landmarks_xy_m'])
        from matplotlib.figure import Figure
        fig=Figure(figsize=(7.4,6.3),layout='constrained')
        ax=fig.subplots()
        ax.plot(*chart.T,color='#057a82',lw=2.8,label='Exported object centre')
        ax.plot(*ref.T,'o',ms=6,mfc='none',mec='#bc4d24',color='#bc4d24',
                lw=1,label='Sketch landmarks (manually sampled)')
        for i,label in ((0,'Start'),(-1,'End')):
            ax.annotate(label,chart[i],xytext=(-4,12),textcoords='offset points',ha='right')
        ax.set(aspect='equal',xlabel='East (m)',ylabel='North (m)',title=f"{record['input']}  |  Ground route")
        ax.grid(alpha=.22)
        ax.margins(.12)
        ax.legend(loc='lower left')
        fig.savefig(folder/'sketch_overlay.png',dpi=160)
    elif not (segments or open_route):
        for t in np.arange(0,1,.05):
            a=np.rint(pts[0]*(1-t)+pts[-1]*t).astype(int)
            b=np.rint(pts[0]*(1-t-.027)+pts[-1]*(t+.027)).astype(int)
            cv2.line(base,a,b,(96,96,96),2,cv2.LINE_AA)
    if not open_route:
        cv2.polylines(base,[pts],False,(204,181,132),3,cv2.LINE_AA)
    if segments:
        join=pixels(np.asarray(segments['join_plan_xy']))
        label='curve to straight' if spec['shape']=='arc-line' else 'straight to curve'
        cv2.circle(base,join,11,(115,85,154),2,cv2.LINE_AA)
        cv2.putText(base,label,tuple(join+[15,-6]),cv2.FONT_HERSHEY_SIMPLEX,.62,(90,55,116),2,cv2.LINE_AA)
    if segments or open_route:
        cv2.putText(base,'N up / E right',(740,65),cv2.FONT_HERSHEY_SIMPLEX,.66,(55,55,55),2,cv2.LINE_AA)
    for i,label in ((0,'start'),(-1,'end')):
        cv2.putText(base,label,tuple(pts[i]+[-20,29]),cv2.FONT_HERSHEY_SIMPLEX,.63,(55,55,55),1,cv2.LINE_AA)
    bow=100*np.max(abs(chord_view[:,1]))
    caption=('Object centre: path travelled' if open_route else
             'Object centre: curved and straight segments' if segments else
             f'Object centre | dashed: straight reference | max offset: {bow:.1f} cm')
    cv2.putText(base,caption,
                (30,500),cv2.FONT_HERSHEY_SIMPLEX,.7,(55,55,55),2,cv2.LINE_AA)
    path=folder/'ground_plan.mp4'
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24',
        '-video_size','960x540','-framerate','30','-i','-','-an','-c:v','libx264','-threads','2',
        '-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    try:
        for i,pt in enumerate(pts):
            frame=base.copy()
            cv2.polylines(frame,[pts[:i+1]],False,(117,110,12),4,cv2.LINE_AA)
            cv2.circle(frame,pt,8,(61,88,220),-1,cv2.LINE_AA)
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait(): raise RuntimeError(f'Failed to encode {path}')
    return verify_video(path,frames,30,(960,540))


def compare(folder,ground_plan=False):
    meta=json.loads(metadata_file(folder,'manifest.json').read_text())
    origin = TRAJECTORY_VIDEO if TRAJECTORY_VIDEO in meta['videos'] else 'origin.mp4'
    if origin not in meta['videos']:
        raise ValueError('This comparison requires the object trajectory video. Export contacts with -origin.')
    frames=meta['videos'][origin]['decoded_frames']
    pred_name = CONTACT_VIDEO if CONTACT_VIDEO in meta['videos'] else f"pred_mix_e{meta['epoch']:03d}.mp4"
    assert frames == meta['videos'][pred_name]['decoded_frames']
    motion=json.loads(metadata_file(folder,'motion_manifest.json').read_text())
    assert frames == motion['video']['decoded_frames']
    files=(origin,pred_name,motion.get('file','motion.mp4'))
    labels=('1 Object trajectory',f"2 StaCOM contacts / E{meta['epoch']:03d}",f"3 StaCOM motion / step {motion['step']}")
    if ground_plan:
        if meta.get('playback_source_fps')!=30:
            raise ValueError('Ground plan requires one video frame per motion sample')
        render_ground_plan(folder,frames)
        files+=('ground_plan.mp4',)
        labels+=('4 Ground plan - top view, equal scale',)
    cmd=['ffmpeg','-nostdin','-v','error','-y','-filter_complex_threads','2']
    parts=[]
    for i,(file,label) in enumerate(zip(files,labels)):
        cmd.extend(['-i',str(folder/file)])
        parts.append(f"[{i}:v]scale=960:540,setsar=1,drawtext=text='{label}':x=12:y=12:"
                     f"fontsize=18:fontcolor=white:box=1:boxcolor=black@0.7[v{i}]")
    streams=''.join(f'[v{i}]' for i in range(len(files)))
    layout='0_0|960_0|0_540'+('|960_540' if ground_plan else '')
    parts.append(f'{streams}xstack=inputs={len(files)}:layout={layout}:fill=black:shortest=1[out]')
    dest=folder/'comparison.mp4'
    subprocess.run(cmd+['-filter_complex',';'.join(parts),'-map','[out]','-an','-c:v','libx264',
                        '-threads','3','-preset','veryfast','-crf','17','-pix_fmt','yuv420p',
                        '-movflags','+faststart',str(dest)],check=True)
    verify_video(dest,frames,30,(1920,1080))

    print(dest, flush=True)

def half_speed(source_folder, dest_folder, basename='comparison_half'):
    check=verify_video(source_folder/'comparison.mp4',None,30,(1920,1080))
    frames=2*check['decoded_frames']
    path=dest_folder/(basename+'.mp4')
    # Extend the final source exposure before CFR conversion, then trim to exactly 2T.
    vf=("setpts=2*(PTS-STARTPTS),tpad=stop_mode=clone:stop_duration=0.1,fps=30,"
        "drawtext=text='0.5x replay':x=w-tw-24:y=h-th-20:fontsize=32:fontcolor=white:box=1:boxcolor=black@0.7")
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(source_folder/'comparison.mp4'),
                    '-vf',vf,'-frames:v',str(frames),'-an','-c:v','libx264','-threads','3',
                    '-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],check=True)
    verify_video(path,frames,30,(1920,1080))


def reel(folders, dest, *, motion_only=False):
    """Join already verified clips at their original pace and identify each object."""
    filters, entries = [], []
    start = 0
    for folder in folders:
        file = 'comparison.mp4'
        if motion_only:
            file = MOTION_VIDEO if (folder/MOTION_VIDEO).is_file() else 'stacom_motion.mp4'
        video = verify_video(folder/file,None,30,(1920,1080))
        if not re.fullmatch(r'[\w-]+', folder.name):
            raise ValueError(f'Unexpected object label: {folder}')
        end = start + video['decoded_frames']
        label = folder.name
        x = 'w-tw-16' if motion_only else '960-tw-16'
        filters.append(f"drawtext=text='{label}':x={x}:y=12:fontsize=24:fontcolor=white:box=1:"
                       f"boxcolor=black@0.7:enable='between(n,{start},{end-1})'")
        path = (folder/file).resolve()
        entries.append("file '" + str(path).replace("'", "'\\''") + "'")
        start = end
    with TemporaryDirectory() as tmp:
        playlist = Path(tmp)/'inputs.ffconcat'
        playlist.write_text("ffconcat version 1.0\n" + "\n".join(entries) + "\n")
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-f','concat','-safe','0','-i',str(playlist),
                        '-an','-vf',','.join(filters),'-c:v','libx264','-threads','3','-preset','veryfast',
                        '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)], check=True)
    verify_video(dest,start,30,(1920,1080))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    parser.add_argument('--half-speed',action='store_true',help='Also export a labelled 0.5x replay')
    parser.add_argument('--ground-plan',action='store_true',help='Include the exported horizontal centre path in the fourth tile')
    parser.add_argument('--reels-only',type=Path,metavar='DIR',
                        help='Join completed comparisons and full motion views in the given folder')
    args=parser.parse_args()
    if args.reels_only:
        if args.half_speed:
            parser.error('--half-speed is for individual comparisons')
        reel(args.folders,args.reels_only/'all_comparisons.mp4')
        reel(args.folders,args.reels_only/'all_motion.mp4',motion_only=True)
    else:
        for folder in args.folders:
            compare(folder,args.ground_plan)
            if args.half_speed:
                half_speed(folder,folder)
