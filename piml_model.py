import torch
import torch.nn as nn

class AWJ_PIML(nn.Module):
    def __init__(self, in_dim=8, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2)
        )
        self.raw_tan_alpha = nn.Parameter(torch.tensor(0.04))

    def forward(self, sod, ts, df, hv, nm):
        sod_norm = sod / 25.0
        ts_norm = ts / 3240.0
        inv_ts = 480.0 / ts
        df_norm = df / 1.57
        hv_norm = (hv - 385.0) / 100.0
        nm_norm = (nm - 82.5) / 25.5
        aspect_ratio = (sod / df) / 35.0
        dwell_proxy = (df / ts) * 1000.0

        x = torch.cat([sod_norm, ts_norm, inv_ts, df_norm, hv_norm, nm_norm, aspect_ratio, dwell_proxy], dim=1)
        out = nn.functional.softplus(self.net(x))
        return out[:, 0:1], out[:, 1:2]


def compute_physics_loss(model, sod, ts, df, hv, nm):
    sod.requires_grad_(True)
    ts.requires_grad_(True)
    df.requires_grad_(True)
    nm.requires_grad_(True)

    h_pred, w_pred = model(sod, ts, df, hv, nm)

    dh_dts = torch.autograd.grad(h_pred.sum(), ts, create_graph=True)[0]
    dh_dsod = torch.autograd.grad(h_pred.sum(), sod, create_graph=True)[0]
    dh_dnm = torch.autograd.grad(h_pred.sum(), nm, create_graph=True)[0]
    dw_dsod = torch.autograd.grad(w_pred.sum(), sod, create_graph=True)[0]
    dw_ddf = torch.autograd.grad(w_pred.sum(), df, create_graph=True)[0]

    loss_mono = (
        torch.relu(dh_dts * 1000.0).pow(2).mean() +
        torch.relu(dh_dsod * 10.0).pow(2).mean() +
        torch.relu(-dh_dnm * 10.0).pow(2).mean() +
        torch.relu(-dw_dsod * 10.0).pow(2).mean() +
        torch.relu(-dw_ddf).pow(2).mean()
    )
    loss_geom = torch.relu(df - w_pred).pow(2).mean()
    tan_alpha = nn.functional.softplus(model.raw_tan_alpha)
    w_jet_theory = df + 2.0 * sod * tan_alpha
    loss_spread = (w_pred - w_jet_theory).pow(2).mean()

    return loss_mono + loss_geom + 0.05 * loss_spread
