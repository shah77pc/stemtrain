"""Synthesize an original 16-bar test fixture and alternate kit."""
from pathlib import Path
import numpy as np
from arranger import SR, write


def demo(root):
    root.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(42)
    step = SR//8
    t = np.arange(step*2)/SR
    for alt in (0,1):
        noise = rng.normal(size=t.size)
        kit = {
            'kick': .45*np.sin(2*np.pi*((48+14*alt)*t+3*(1-np.exp(-50*t))))*np.exp(-19*t),
            'snare': (.085*noise+.15*np.sin(2*np.pi*(188+50*alt)*t))*np.exp(-(23+14*alt)*t),
            'hat': .04*np.diff(noise,prepend=0)*np.exp(-(82-28*alt)*t)
        }
        for role,sound in kit.items():
            sound = sound[:int(SR*(.09 if role=='hat' else .20))]
            sound[-300:] *= np.linspace(1,0,300)
            if alt:
                write(root/'kit'/(role+'.wav'),sound)
                continue
            track = np.zeros(step*256)
            for bar in range(16):
                grid = {'kick':[0,4,8,12], 'snare':[4,12], 'hat':[2,6,10,14]}[role]
                if bar%4==3 and role=='snare':
                    grid = grid+[14]
                if bar<2 and role=='snare':
                    continue
                for tick in grid:
                    i = step*(bar*16+tick)+(220 if role=='snare' else 0)
                    track[i:i+len(sound)] += sound
            write(root/'input'/(role+'.wav'),track)
    bass = np.zeros(step*256)
    for bar in range(16):
        freq = [55,65.406,43.654,48.999][bar%4]
        for tick in [2,6,10,14]:
            i = step*(bar*16+tick)
            bass[i:i+len(t)] = .19*np.sin(2*np.pi*freq*t)*np.sin(np.pi*t*4)**2
    write(root/'input/bass.wav',bass)


if __name__ == '__main__':
    demo(Path('demo'))
