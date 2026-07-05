from model import PINN
from physics import physics_loss, initial_condition_loss
from plot import plot_heatmap, plot_comparison
import matplotlib.pyplot as plt
import torch

model = PINN()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# Store the loss after every epoch
loss_history = []

def sample_points(n):
    x = torch.rand(n, 1)
    t = torch.rand(n, 1)
    return x, t

for epoch in range(2000):
    optimizer.zero_grad()

    x_f, t_f = sample_points(1000)
    x_i = torch.rand(200, 1)

    loss_f = physics_loss(model, x_f, t_f)
    loss_i = initial_condition_loss(model, x_i)

    loss = loss_f + loss_i

    # Save the loss
    loss_history.append(loss.item())

    loss.backward()
    optimizer.step()

    if epoch % 200 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

# Plot training loss
plt.figure(figsize=(8,5))
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.grid(True)
plt.savefig("training_loss.png", dpi=300)
plt.savefig("heatmap.png", dpi=300)
plt.savefig("error_map.png", dpi=300)
plt.show()

# Plot the learned solution
plot_heatmap(model)
plot_comparison(model)