# run_experiment.py

# =============================================================================
# 1. IMPORTS AND SETUP
# =============================================================================
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm  # FIXED: Changed from tqdm.notebook to tqdm
import warnings
import json
import argparse

# --- Argument Parsing Function ---
def get_args():
    parser = argparse.ArgumentParser(description="Run a single instance of a Rectified Flow experiment.")
    parser.add_argument('--gpu-id', type=int, required=True, help='GPU device ID to use.')
    parser.add_argument('--config-name', type=str, required=True, help='Name of the GMM configuration to run.')
    parser.add_argument('--run-id', type=int, required=True, help='The repetition ID for the experiment run (e.g., 0, 1, 2).') # NEW
    return parser.parse_args()

def set_random_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

# =============================================================================
# 2. MODEL AND DATASET DEFINITIONS
# =============================================================================
class Drift(nn.Module):
    """Neural network to approximate the drift term."""
    def __init__(self, input_dim):
        super(Drift, self).__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim + 1, 512), nn.ReLU(),
            torch.nn.Linear(512, 512), nn.ReLU(),
            torch.nn.Linear(512, 512), nn.ReLU(),
            torch.nn.Linear(512, input_dim)
        )
    def forward(self, x_t, t):
        if t.dim() == 0 or t.shape[0] != x_t.shape[0]:
            t = t.expand(x_t.size(0), 1)
        X = torch.cat((x_t, t), dim=1)
        return self.net(X)

class CustomDataset(Dataset):
    def __init__(self, X, Z): self.X, self.Z = X, Z
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.Z[idx]

# =============================================================================
# 3. DATA GENERATION HELPER
# =============================================================================
def generate_gmm_data(means, num_samples, input_dim, device):
    num_components = len(means)
    weights = np.ones(num_components) / num_components
    num_samples_component = np.random.multinomial(num_samples, weights)
    samples = [np.random.multivariate_normal(mean, np.eye(input_dim), n) for mean, n in zip(means, num_samples_component) if n > 0]
    X_np = np.vstack(samples)
    np.random.shuffle(X_np)
    return torch.from_numpy(X_np).float().to(device)

def generate_base_data(num_samples, input_dim, device):
    Z_np = np.random.multivariate_normal(np.zeros(input_dim), np.eye(input_dim), num_samples)
    return torch.from_numpy(Z_np).float().to(device)

# =============================================================================
# 4. TRAINING FUNCTIONS
# =============================================================================
def train_rf1_independent(model, optimizer, scheduler, num_epochs, means, input_dim, num_samples_epoch, batch_size, device):
    model.train()
    criterion = nn.MSELoss()
    print("--- Training First RF (Independent Coupling) ---")
    for epoch in range(num_epochs):
        X_data = generate_gmm_data(means, num_samples_epoch, input_dim, device)
        Z_data = generate_base_data(num_samples_epoch, input_dim, device)
        pbar = tqdm(range(0, num_samples_epoch, batch_size), desc=f"Epoch {epoch+1}/{num_epochs}", leave=False) # FIXED: Added leave=False
        epoch_loss, num_batches = 0.0, 0
        for i in pbar:
            x, z = X_data[i:i+batch_size], Z_data[i:i+batch_size]
            if x.shape[0] == 0: continue
            t = torch.rand(x.size(0), 1, device=device); x_t = t * x + (1 - t) * z
            optimizer.zero_grad(); v_pred = model(x_t, t); loss = criterion(v_pred, (x - z)); loss.backward(); optimizer.step()
            epoch_loss += loss.item(); num_batches += 1
            pbar.set_postfix(loss=f'{loss.item():.4f}')
        avg_loss = epoch_loss / num_batches if num_batches > 0 else 0
        scheduler.step(avg_loss)
    print("--- Finished Training First RF ---\n")
    return model

def train_rf2_fixed_coupling(model, optimizer, scheduler, num_epochs, coupled_dataset, batch_size, device):
    model.train()
    criterion = nn.MSELoss()
    dataloader = DataLoader(coupled_dataset, batch_size=batch_size, shuffle=True)
    print("--- Training Second RF (Deterministic Coupling) ---")
    for epoch in range(num_epochs):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
        for x, z in pbar:
            x, z = x.to(device), z.to(device)
            t = torch.rand(x.size(0), 1, device=device); x_t = t * x + (1 - t) * z
            optimizer.zero_grad(); v_pred = model(x_t, t); loss = criterion(v_pred, (x - z)); loss.backward(); optimizer.step()
    return model

# =============================================================================
# 5. INFERENCE AND METRIC CALCULATION
# =============================================================================
@torch.no_grad()
def generate_coupling(model, num_samples, input_dim, device, T_steps=100):
    model.eval()
    Z_0 = generate_base_data(num_samples, input_dim, device)
    trajectory = Z_0.clone(); dt = 1.0 / T_steps
    for i in range(T_steps):
        t = torch.full((num_samples, 1), i * dt, device=device); drift = model(trajectory, t); trajectory += drift * dt
    return CustomDataset(trajectory.cpu(), Z_0.cpu())

@torch.no_grad()
def calculate_gamma_metric(model, T_values, num_samples, input_dim, device):
    model.eval()
    Z_0 = generate_base_data(num_samples, input_dim, device)
    gamma_results = {}
    for T in T_values:
        dt = 1.0 / T; trajectory_t = Z_0.clone(); drifts = []
        for i in range(T):
            t_i = torch.full((num_samples, 1), i * dt, device=device); v_i = model(trajectory_t, t_i); drifts.append(v_i); trajectory_t += v_i * dt
        drifts = torch.stack(drifts); differences_sq = (drifts[1:] - drifts[:-1]).pow(2).sum(dim=-1)
        mean_sq_diff_per_step = differences_sq.mean(dim=1); max_mean_sq_diff = torch.max(mean_sq_diff_per_step)
        gamma_results[T] = T**2 * max_mean_sq_diff.item()
    return gamma_results

# =============================================================================
# 6. MAIN EXPERIMENT SCRIPT
# =============================================================================
def main():
    args = get_args()
    DEVICE = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
    print(f'Running Config: "{args.config_name}", Run ID: {args.run_id} on {DEVICE}')

    # --- Hyperparameters ---
    INPUT_DIM, NUM_SAMPLES_TRAIN, NUM_SAMPLES_COUPLING, NUM_SAMPLES_EVAL = 2, 10000, 5000, 2000
    BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE = 512, 40, 1e-3
    T_COUPLING_GEN, T_EVAL_VALUES = 100, [1, 5, 10, 20, 40, 60, 80, 100]

    # --- Distributions ---
    MEANS_CONFIGS = {
        "K=1 Gaussian": [np.array([5, 0])], "K=2 GMM": [np.array([5, 0]), np.array([0, 5])],
        "K=3 GMM": [np.array([5, 0]), np.array([0, 5]), np.array([-5, 0])],
        "K=4 GMM": [np.array([5, 0]), np.array([0, 5]), np.array([-5, 0]), np.array([0, -5])]
    }
    
    config_name = args.config_name
    if config_name not in MEANS_CONFIGS: raise ValueError(f"Config name '{config_name}' not found!")
    
    means = MEANS_CONFIGS[config_name]
    
    # --- Perform a SINGLE run ---
    set_random_seed(args.run_id) # Use the run_id for the seed
    
    model_1 = Drift(INPUT_DIM).to(DEVICE); optimizer_1 = optim.Adam(model_1.parameters(), lr=LEARNING_RATE)
    scheduler_1 = ReduceLROnPlateau(optimizer_1, 'min', factor=0.5, patience=5)
    model_1 = train_rf1_independent(model_1, optimizer_1, scheduler_1, NUM_EPOCHS, means, INPUT_DIM, NUM_SAMPLES_TRAIN, BATCH_SIZE, DEVICE)
    
    coupled_dataset = generate_coupling(model_1, NUM_SAMPLES_COUPLING, INPUT_DIM, DEVICE, T_steps=T_COUPLING_GEN)
    
    model_2 = Drift(INPUT_DIM).to(DEVICE); optimizer_2 = optim.Adam(model_2.parameters(), lr=LEARNING_RATE)
    scheduler_2 = ReduceLROnPlateau(optimizer_2, 'min', factor=0.5, patience=5)
    model_2 = train_rf2_fixed_coupling(model_2, optimizer_2, scheduler_2, NUM_EPOCHS, coupled_dataset, BATCH_SIZE, DEVICE)

    gamma_results_1 = calculate_gamma_metric(model_1, T_EVAL_VALUES, NUM_SAMPLES_EVAL, INPUT_DIM, DEVICE)
    gamma_results_2 = calculate_gamma_metric(model_2, T_EVAL_VALUES, NUM_SAMPLES_EVAL, INPUT_DIM, DEVICE)
    
    # Structure the result for this single run
    run_results = {
        f'run_{args.run_id}': {
            'RF1': [gamma_results_1[T] for T in T_EVAL_VALUES],
            'RF2': [gamma_results_2[T] for T in T_EVAL_VALUES]
        }
    }
    
    # --- Save results to a unique file for this specific run ---
    sanitized_config_name = config_name.replace(' ', '_').replace('=', '')
    results_filename = f"results_{sanitized_config_name}_run_{args.run_id}.json"
    final_output = {config_name: run_results}
    
    with open(results_filename, 'w') as f:
        json.dump(final_output, f, indent=4)
    print(f"✅ Finished '{config_name}' Run {args.run_id}. Results saved to '{results_filename}'.")

if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    main()