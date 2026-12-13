"""Aligned stem extraction, sample substitution and offline rendering."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
DRUMS = ('kick','snare','clap','hat','openhat','perc')


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding='utf8')


def read(path):
    x, rate = sf.read(path, dtype='float32', always_2d=True)
    if not len(x) or x.shape[1] > 2 or not np.isfinite(x).all():
        raise ValueError(f'Expected finite mono/stereo audio in {path}')
    if rate != SR:
        t = np.arange(round(len(x)*SR/rate)) * rate/SR
        x = np.stack([np.interp(t, np.arange(len(x)), col) for col in x.T], axis=1).astype('f')
    return np.broadcast_to(x, (len(x),2))


def write(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, SR, subtype='FLOAT')


def regions(x, gap):
    # Split only at quiet gaps. Preserve low-level tails and pickups.
    active = np.flatnonzero(np.max(np.abs(x),axis=1) > 1e-5)
    if not active.size:
        return
    cuts = np.flatnonzero(np.diff(active) > int(SR*gap))
    starts = np.r_[active[0],active[cuts+1]]
    ends = np.r_[active[cuts]+1,active[-1]+1]
    for a,b in zip(starts,ends):
        yield int(a),int(b)


def extract(folder, project, bpm):
    if not 20 <= bpm <= 400:
        raise ValueError('BPM must be 20 to 400')
    files = sorted(folder.glob('*.wav'))
    if not files or project.exists():
        raise ValueError('Provide a folder of WAV stems and a new project path')
    roles = [f.stem.lower() for f in files]
    if len(set(roles)) != len(roles) or 'mix' in roles:
        raise ValueError('Use distinct stem names and exclude the master mix')
    beat = SR*60/bpm
    bank, events, lengths = {}, [], {}
    for path,role in zip(files,roles):
        x = read(path)
        lengths[role] = len(x)
        kind = 'hit' if role in DRUMS else 'phrase' if role.startswith('vocal') else 'loop'
        if kind == 'loop':
            edges = [round(i*beat*4) for i in range(int(np.ceil(len(x)/(4*beat))))]
            spans = zip(edges, edges[1:]+[len(x)])
        else:
            spans = regions(x, .025 if kind=='hit' else .3)
        for start,end in spans:
            clip = x[start:end]
            if not len(clip) or np.max(np.abs(clip)) <= 1e-5:
                continue
            key = role+'_'+hashlib.sha256(clip.tobytes()).hexdigest()[:16]
            if key not in bank:
                file = 'clips/'+key+'.wav'
                write(project/file,clip)
                bank[key] = dict(file=file,role=role,kind=kind,frames=len(clip))
            step = round(start*4/beat)
            events.append(dict(clip=key,step=step,offset=start-round(step*beat/4),gain_db=0))
    if not events:
        raise ValueError('All stems are silent')
    save(project/'bank.json',bank)
    save(project/'events.json',dict(bpm=bpm,frames=max(lengths.values()),rate=SR,
         lengths=lengths,events=sorted(events,key=lambda e:e['step'])))
    print(f'{len(events)} placements, {len(bank)} unique clips')


def load(project):
    return tuple(json.loads((project/name).read_text()) for name in ('bank.json','events.json'))


def render(project, out, replacements=None, data=None):
    bank, original = load(project)
    if data is None:
        data = original
    if out.exists():
        raise ValueError('Choose a new output folder')
    swaps = {}
    if replacements:
        for f in replacements.glob('*.wav'):
            role = f.stem.lower()
            if role not in data['lengths']:
                raise ValueError(f'Unknown replacement role {role}')
            swaps[role] = read(f)
        if not swaps:
            raise ValueError('Empty replacement bank')
    n = data['frames']
    mix = np.zeros((n,2),'f')
    peak = 0
    used = {}
    for role in data['lengths']:
        track = np.zeros_like(mix)
        cache = {}
        for e in data['events']:
            key = e['clip']
            info = bank[key]
            if info['role'] != role:
                continue
            if key not in cache:
                if role in swaps:
                    clip = swaps[role]
                    if info['kind'] != 'hit' and len(clip)!=info['frames']:
                        raise ValueError(f'{role} needs exactly {info["frames"]} frames')
                    used[key] = str((replacements / (role+'.wav')).resolve())
                else:
                    clip = read(project/info['file'])
                    used[key] = info['file']
                cache[key] = clip
            clip = cache[key]
            start = round(e['step']*SR*15/data['bpm'])+e['offset']
            a,b = max(0,start),min(n,start+len(clip))
            if b>a:
                track[a:b] += clip[a-start:b-start]*10**(e['gain_db']/20)
        mix += track
        peak = max(peak,float(np.abs(track).max()))
        write(out/'stems'/(role+'.wav'),track)
    gain = min(1.,10**(-1/20)/max(peak,float(np.abs(mix).max()),1e-9))
    if gain < 1:
        for path in (out/'stems').glob('*.wav'):
            write(path, read(path)*gain)
    write(out/'mix.wav',mix*gain)
    save(out/'arrangement.json',dict(**data,master_gain=gain,sources=used))
    print(out/'mix.wav')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    a = sub.add_parser('extract')
    a.add_argument('folder',type=Path)
    a.add_argument('project',type=Path)
    a.add_argument('--bpm',required=True,type=float)
    a.set_defaults(fn=extract)
    a = sub.add_parser('render')
    a.add_argument('project',type=Path)
    a.add_argument('out',type=Path)
    a.add_argument('--replacements',type=Path)
    a.set_defaults(fn=render)
    args = vars(p.parse_args())
    args.pop('fn')(**args)
