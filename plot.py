import numpy as np
import torch
import matplotlib.pyplot as plt

from analytics import analytical_solution


def plot_heatmap(model):
    x = np.linspace(0, 1, 100)
    t = np.linspace(0, 1, 100)

    X, T = np.meshgrid(x, t)

    Xf = torch.tensor(X.flatten(), dtype=torch.float32).reshape(-1, 1)
    Tf = torch.tensor(T.flatten(), dtype=torch.float32).reshape(-1, 1)

    U_pred = model(Xf, Tf).detach().numpy().reshape(100, 100)

    plt.figure(figsize=(6,5))
    plt.imshow(U_pred,
               extent=[0,1,0,1],
               origin='lower')

    plt.colorbar(label="Temperature")
    plt.xlabel("Position")
    plt.ylabel("Time")
    plt.title("PINN Heat Equation Solution")

    plt.savefig("heatmap.png", dpi=300)

    plt.show()


def plot_comparison(model):

    x = np.linspace(0,1,100)
    t = np.linspace(0,1,100)

    X,T = np.meshgrid(x,t)

    Xf = torch.tensor(X.flatten(),dtype=torch.float32).reshape(-1,1)
    Tf = torch.tensor(T.flatten(),dtype=torch.float32).reshape(-1,1)

    U_pred = model(Xf,Tf).detach().numpy().reshape(100,100)

    U_true = analytical_solution(X,T)

    error = np.abs(U_pred-U_true)

    fig,ax = plt.subplots(1,3,figsize=(15,4))

    ax[0].imshow(U_pred,origin='lower',extent=[0,1,0,1])
    ax[0].set_title("PINN")

    ax[1].imshow(U_true,origin='lower',extent=[0,1,0,1])
    ax[1].set_title("Analytical")

    ax[2].imshow(error,origin='lower',extent=[0,1,0,1])
    ax[2].set_title("Absolute Error")

    plt.savefig("comparison.png",dpi=300)

    plt.show()

    mse = np.mean((U_pred-U_true)**2)

    print(f"\nMean Squared Error = {mse:.8f}")
    U_true = analytical_solution(X, T)