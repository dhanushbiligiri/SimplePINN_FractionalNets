import torch
from torch.utils.data import TensorDataset, DataLoader, random_split
from data_gen import *
import math
from model import *
import torch.nn as nn
import os
import csv
import shutil

# ------------------------------
# Load data
# ------------------------------
N = 10000
data_dir = "data/"
x, y, half, _, _ = load_poly(N, data_dir)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

x_tensor = torch.tensor(x, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32)
half_tensor = torch.tensor(half, dtype=torch.float32)
dataset = TensorDataset(x_tensor, y_tensor, half_tensor)

train_size = int(0.9 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ------------------------------
# Caputo derivative (optimized)
# ------------------------------
def caputo_fd_torch(t, f, alpha=0.5):
    """
    Compute Caputo fractional derivative using a vectorized PyTorch implementation.
    t: (seq_len,)
    f: (batch, seq_len)
    """
    batch_size, seq_len = f.shape
    dt = t[1] - t[0]
    gamma = math.gamma(1 - alpha)

    # Approximate derivative df/dt
    df = (f[:, 1:] - f[:, :-1]) / dt  # (batch, seq_len-1)

    # Build kernel: (t_i - t_j)^(-alpha), lower triangular
    ti = t[1:].unsqueeze(1)           # (seq_len-1, 1)
    tj = t[:-1].unsqueeze(0)          # (1, seq_len-1)
    kernel = (ti - tj).clamp(min=1e-8) ** (-alpha)
    mask = torch.tril(torch.ones_like(kernel))
    kernel = kernel * mask

    # Fractional derivative via matrix multiplication
    fd = torch.matmul(df, kernel.T) * dt / gamma  # (batch, seq_len-1)

    # Pad zero at start
    fd = torch.cat([torch.zeros((batch_size, 1), device=f.device), fd], dim=1)
    return fd

# ------------------------------
# Loss functions
# ------------------------------
def physics_loss(model, x_batch, y_batch, alpha=0.5):
    batch_size, seq_len = y_batch.shape
    t = torch.arange(seq_len, dtype=torch.float32, device=y_batch.device)
    caputo_vals = caputo_fd_torch(t, y_batch, alpha=alpha)
    pred = model(x_batch)
    return nn.MSELoss()(pred, caputo_vals)

def total_loss(model, x_batch, half_batch, y_batch, λ=0.5):
    pred = model(x_batch)
    data_term = nn.MSELoss()(pred, half_batch)
    physics_term = physics_loss(model, x_batch, y_batch)
    return data_term + λ * physics_term, data_term, physics_term

# # ------------------------------
# # Model
# # ------------------------------
# model = PINN_Fractional(input_dim=x.shape[1], output_dim=half.shape[1]).to(device)
# optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# # ------------------------------
# # CSV Logging Setup
# # ------------------------------
# csv_path = "training_log.csv"
# # Write header if file doesn't exist
# if not os.path.exists(csv_path):
#     with open(csv_path, mode='w', newline='') as file:
#         writer = csv.writer(file)
#         writer.writerow(["Epoch", "TotalLoss", "DataLoss", "PhysicsLoss"])

# def append_log(epoch, total_loss, data_loss, phys_loss):
#     with open(csv_path, mode='a', newline='') as file:
#         writer = csv.writer(file)
#         writer.writerow([epoch, total_loss, data_loss, phys_loss])

# # ------------------------------
# # Training loop
# # ------------------------------
# for epoch in range(5000):
#     for x_batch, y_batch, half_batch in train_loader:
#         x_batch = x_batch.to(device)
#         y_batch = y_batch.to(device)
#         half_batch = half_batch.to(device)

#         optimizer.zero_grad()
#         loss, data_loss, phys_loss = total_loss(model, x_batch, half_batch, y_batch)
#         loss.backward()
#         optimizer.step()

#     # Print & log every 10 epochs
#     if epoch % 10 == 0:
#         print(f"Epoch {epoch}, Total Loss {loss.item():.6f}, "
#               f"Data Loss {data_loss.item():.6f}, Physics Loss {phys_loss.item():.6f}")
#         append_log(epoch, loss.item(), data_loss.item(), phys_loss.item())

# print(f"Training log saved incrementally to {csv_path}")

# # ------------------------------
# # Evaluate on test set
# # ------------------------------
# model.eval()
# with torch.no_grad():
#     test_total_loss = 0.0
#     test_data_loss = 0.0
#     test_phys_loss = 0.0
#     num_batches = 0

#     for x_batch, y_batch, half_batch in test_loader:
#         x_batch = x_batch.to(device)
#         y_batch = y_batch.to(device)
#         half_batch = half_batch.to(device)

#         loss, data_loss, phys_loss = total_loss(model, x_batch, half_batch, y_batch)
#         test_total_loss += loss.item()
#         test_data_loss += data_loss.item()
#         test_phys_loss += phys_loss.item()
#         num_batches += 1

#     test_total_loss /= num_batches
#     test_data_loss /= num_batches
#     test_phys_loss /= num_batches

#     print("\n--- Final Test Evaluation ---")
#     print(f"Test Total Loss   : {test_total_loss:.6f}")
#     print(f"Test Data Loss    : {test_data_loss:.6f}")
#     print(f"Test Physics Loss : {test_phys_loss:.6f}")

#     # Append final test results to CSV
#     with open(csv_path, mode='a', newline='') as file:
#         writer = csv.writer(file)
#         writer.writerow(["Test", test_total_loss, test_data_loss, test_phys_loss])

# Create build directory
build_dir = "build"
os.makedirs(build_dir, exist_ok=True)

ranking_summary = []  # List of (model_number, test_mse)

# Run 100 models
for model_num in range(1, 101):
    print(f"\n========================")
    print(f"   Training Model {model_num}")
    print(f"========================")

    # New model and optimizer for each run
    model = PINN_Fractional(input_dim=x.shape[1], output_dim=half.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Create unique log file for this run
    csv_path = os.path.join(build_dir, f"model_{model_num}.csv")
    with open(csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Epoch", "TotalLoss", "DataLoss", "PhysicsLoss"])

    def append_log(epoch, total_loss, data_loss, phys_loss):
        with open(csv_path, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([epoch, total_loss, data_loss, phys_loss])

    # Training
    for epoch in range(5000):
        for x_batch, y_batch, half_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            half_batch = half_batch.to(device)

            optimizer.zero_grad()
            loss, data_loss, phys_loss = total_loss(model, x_batch, half_batch, y_batch)
            loss.backward()
            optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Total Loss {loss.item():.6f}, "
                  f"Data Loss {data_loss.item():.6f}, Physics Loss {phys_loss.item():.6f}")
            append_log(epoch, loss.item(), data_loss.item(), phys_loss.item())

    # Final test evaluation
    model.eval()
    with torch.no_grad():
        test_total_loss = 0.0
        test_data_loss = 0.0
        test_phys_loss = 0.0
        num_batches = 0

        for x_batch, y_batch, half_batch in test_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            half_batch = half_batch.to(device)

            loss, data_loss, phys_loss = total_loss(model, x_batch, half_batch, y_batch)
            test_total_loss += loss.item()
            test_data_loss += data_loss.item()
            test_phys_loss += phys_loss.item()
            num_batches += 1

        test_total_loss /= num_batches
        test_data_loss /= num_batches
        test_phys_loss /= num_batches

        # Log final test results
        with open(csv_path, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["Test", test_total_loss, test_data_loss, test_phys_loss])

        print(f"Model {model_num} Final Test Loss: {test_total_loss:.6f}")
        ranking_summary.append((model_num, test_total_loss))  # Collect for ranking

# =============================
# Ranking and Summary CSV
# =============================
ranking_summary.sort(key=lambda x: x[1])  # Sort by total loss (ascending)

summary_path = "model_ranking.csv"
with open(summary_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Model", "Final_Test_TotalLoss"])
    for model_num, final_loss in ranking_summary:
        writer.writerow([model_num, final_loss])

print(f"\n🏁 Done! Ranking saved to {summary_path}")