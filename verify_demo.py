from pathlib import Path
from arranger import read, load, SR
import numpy as np

root = Path('demo')
bank, timeline = load(root/'project')
assert len(bank)==7 and len(timeline['events'])==176
for path in (root/'input').glob('*.wav'):
    before = read(path)
    after = read(root/'rebuilt/stems'/path.name)
    delta = np.abs(before-after).max()
    print(path.name,'maximum absolute reconstruction error',delta)
    assert delta <= 1e-5
    changed = read(root/'swapped/stems'/path.name)
    assert np.array_equal(changed,after) == (path.stem=='bass')
for folder in ['rebuilt','swapped','result/audio']:
    audio = root/folder
    mix = read(audio/'mix.wav')
    assert 0 < np.abs(mix).max() <= .89126
    assert np.max(np.abs(sum(read(p) for p in (audio/'stems').glob('*.wav'))-mix)) < 1e-6
    print(folder,len(mix)/SR,'seconds, peak',np.max(np.abs(mix)))
clips, result = load(root/'result/bank')
assert result['frames']==16*SR
for key,item in clips.items():
    assert np.array_equal(read(root/'result/bank'/item['file']),read(root/'kit'/item['file']))
    steps = [e['step'] for e in result['events'] if e['clip']==key]
    print(key, len(steps),steps[:16])
    assert steps and max(steps)<128
print('Passed')
