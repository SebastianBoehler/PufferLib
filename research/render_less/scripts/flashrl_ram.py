# FlashRL's Atari Pong RAM config (AtariPong.CONFIGS['ram'], "0.09 s" in its
# source) with run_flashrl.py's loop and timing: 16 seeds, clock started after
# setup_flash, one sync per epoch, the training mean of points_diff per epoch.
# Hyperparameters are FlashRL's train.py HPARAMS overridden by that config,
# as `python train.py --env AtariPong -c ram` would use them. Run from the
# FlashRL checkout: python flashrl_ram.py
import sys
import statistics
from time import perf_counter
import torch
import flashrl as frl
sys.path.insert(0, '.')
from train import HPARAMS  # noqa: E402

cfg = dict(frl.env.AtariPong.CONFIGS['ram'])
hp = HPARAMS | {k: v for k, v in cfg.items() if k in HPARAMS}
N_AGENTS = 4096  # train.py's default -n


def train(seed):
    torch.manual_seed(seed)
    env = frl.env.AtariPong(N_AGENTS, device='cuda', **cfg['env_kwargs'])
    net = frl.MLP.from_env(env, n_hidden=cfg['n_hidden'], n_layers=cfg['n_layers'])
    bufs = frl.get_buffers(env, net, hp['n_steps'])
    frl.flash.setup_flash(env, net, bufs, optim=hp['optim'])
    env.reset(bufs['env_rand'][0])
    points, seconds, t0 = [], [], perf_counter()
    for i in range(hp['n_epochs']):
        lr, entropy_coef = frl.schedule(i / hp['n_epochs'], hp['lr'], hp['entropy_coef'],
                                        hp['sched_end'], hp['cooldown'])
        frl.flash.rollout(env, net, bufs, hp['gamma'], hp['lambda_'])
        frl.flash.backward(env, net, bufs, entropy_coef, hp['value_coef'])
        frl.flash.opt_step(net, bufs, lr, hp['b1'], hp['b2'], hp['eps'])
        points.append(bufs['metrics_mean'][env.metrics.index('points_diff'), 0].item())
        seconds.append(perf_counter() - t0)
    return points, seconds


def first(points, seconds, target):
    return next((s for x, s in zip(points, seconds) if x >= target), float('inf'))


print('config', cfg, 'hparams', hp, 'n_agents', N_AGENTS)
runs = [train(seed) for seed in range(1, 17)]
final = [statistics.mean(p[-(len(p) // 10):]) for p, _ in runs]
median = statistics.median
steps = N_AGENTS * hp['n_steps'] * hp['n_epochs']
print(f'Pong RAM on {torch.cuda.get_device_name()}, median of 16 seeds:\n'
      f'  beats the computer  {median(first(*r, .01) for r in runs):6.2f} s\n'
      f'  13 points           {median(first(*r, 13) for r in runs):6.2f} s\n'
      f'  16 points           {median(first(*r, 16) for r in runs):6.2f} s '
      f'({sum(first(*r, 16) < float("inf") for r in runs)}/16 seeds reach)\n'
      f'  training done       {median(s[-1] for _, s in runs):6.2f} s ({steps / 1e6:.1f}M steps)\n'
      f'  final points        {median(final):6.1f}    (worst {min(final):.1f}, '
      f'{sum(f >= 16 for f in final)}/16 seeds >= 16)')
print('final points per seed:', ' '.join(f'{f:.1f}' for f in final))
