"""Causal drum-pattern baseline. Each token is a bit mask of simultaneous hits."""
import argparse
from pathlib import Path
import torch
from torch import nn
from arranger import DRUMS, SR, load, render

V = 1 << len(DRUMS)
WINDOW = 64


class PatternNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(V+1,64)
        self.position = nn.Embedding(WINDOW,64)
        layer = nn.TransformerEncoderLayer(64,4,128,dropout=.05,batch_first=True,
                                           activation='gelu')
        self.net = nn.TransformerEncoder(layer,2)
        self.head = nn.Linear(64,V)

    def forward(self,x):
        pos = torch.arange(x.size(1),device=x.device)
        h = self.token(x)+self.position(pos)
        return self.head(self.net(h,mask=pos[None,:]>pos[:,None]))


def encode(project):
    bank,data = load(project)
    ticks = round(data['frames']*data['bpm']/(15*SR))
    y = torch.zeros(ticks,dtype=torch.long)
    for e in data['events']:
        role = bank[e['clip']]['role']
        if role in DRUMS and 0 <= e['step'] < ticks:
            y[e['step']] |= 1 << DRUMS.index(role)
    return [chunk for chunk in y.split(WINDOW) if chunk.count_nonzero()]


def train(projects, checkpoint, epochs, seed, device):
    if checkpoint.exists() or epochs<1:
        raise ValueError('Choose a new checkpoint and positive epoch count')
    torch.manual_seed(seed)
    rows = [row for p in projects for row in encode(p)]
    if not rows:
        raise ValueError('No isolated drum events found')
    y = nn.utils.rnn.pad_sequence(rows,batch_first=True,padding_value=-100).to(device)
    model = PatternNet().to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    for epoch in range(epochs):
        for idx in torch.randperm(len(rows)).split(32):
            target = y[idx]
            x = torch.full_like(target,V)
            x[:,1:] = target[:,:-1].clamp_min(0)
            loss = nn.functional.cross_entropy(model(x).transpose(1,2),target)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        if epoch in (0,epochs-1):
            print(epoch+1,'batch loss',loss.item(),flush=True)
    state = model.cpu().state_dict()
    torch.save(state,checkpoint)
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    if any(not torch.isfinite(v).all() or not torch.equal(v,saved[k]) for k,v in state.items()):
        raise RuntimeError("Checkpoint integrity failure")
    print("Verified",checkpoint,flush=True)


@torch.no_grad()
def generate(checkpoint, kit, out, bars, bpm, seed, temperature):
    if bars<1 or temperature<=0 or not 20<=bpm<=400:
        raise ValueError('Invalid bars, temperature or BPM')
    model = PatternNet()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    model.eval()
    torch.manual_seed(seed)
    # Construct a fresh bank exclusively from supplied one-shots.
    from arranger import read, save, write
    if out.exists():
        raise ValueError('Choose a new output path')
    clips = {p.stem.lower():p for p in kit.glob('*.wav') if p.stem.lower() in DRUMS}
    if not clips:
        raise ValueError('No recognized drum WAVs')
    bank = {}
    for role,path in clips.items():
        sound = read(path)
        write(out/'bank'/(role+'.wav'),sound)
        bank[role] = dict(file=role+'.wav',role=role,kind='hit',frames=len(sound))
    events = []
    mask = sum(1 << DRUMS.index(r) for r in clips)
    for step in range(bars*16):
        if step%WINDOW==0:
            history = [V]
        logits = model(torch.tensor([history]))[0,-1]
        # Marginalize unavailable lanes by dropping their bits.
        token = torch.multinomial((logits/temperature).softmax(0),1).item() & mask
        history.append(token)
        for i,role in enumerate(DRUMS):
            if token & (1<<i):
                events.append(dict(clip=role,step=step,offset=0,gain_db=0))
    n = round(bars*240*SR/bpm)
    save(out/'bank/bank.json',bank)
    save(out/'bank/events.json',dict(bpm=bpm,frames=n,rate=SR,seed=seed,
         lengths={role:n for role in clips},events=events))
    render(out/'bank',out/'audio')
    print(len(events),'generated hits')


if __name__ == '__main__':
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    a = sub.add_parser('train')
    a.add_argument('checkpoint',type=Path)
    a.add_argument('projects',nargs='+',type=Path)
    a.add_argument('--epochs',type=int,default=60)
    a.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a.set_defaults(fn=train)
    b = sub.add_parser('generate')
    for name in ['checkpoint','kit','out']:
        b.add_argument(name,type=Path)
    b.add_argument('--bars',type=int,default=8)
    b.add_argument('--bpm',type=float,default=120)
    b.add_argument('--temperature',type=float,default=.95)
    b.set_defaults(fn=generate)
    for cmd in (a,b):
        cmd.add_argument('--seed',type=int,default=7)
    args = vars(p.parse_args())
    fn = args.pop("fn")
    fn(**args)
    # A minimal backward() crashes during interpreter shutdown on this build.
    import os, sys
    if (fn is train and sys.platform=="win32" and sys.version_info[:2]==(3,15)
            and torch.__version__.split("+")[0]=="2.14.1"):
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
