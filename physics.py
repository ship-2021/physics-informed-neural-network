import torch

def physics_loss(model, x, t, alpha=0.01):
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)

    u = model(x, t)

    # du/dt
    u_t = torch.autograd.grad(
        u, t,
        grad_outputs=torch.ones_like(u),
        create_graph=True
    )[0]

    # du/dx
    u_x = torch.autograd.grad(
        u, x,
        grad_outputs=torch.ones_like(u),
        create_graph=True
    )[0]

    # d²u/dx²
    u_xx = torch.autograd.grad(
        u_x, x,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True
    )[0]

    return torch.mean((u_t - alpha * u_xx) ** 2)


def initial_condition_loss(model, x):
    t = torch.zeros_like(x)
    u_pred = model(x, t)
    u_true = torch.sin(torch.pi * x)
    return torch.mean((u_pred - u_true) ** 2)