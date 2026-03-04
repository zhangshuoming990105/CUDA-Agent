import torch
import torch.nn as nn
from einops import rearrange
from model import Model, get_inputs, get_init_inputs

# Create model
model = Model(*get_init_inputs())

# Get inputs
inputs = get_inputs()
X = inputs[0]

# Print input shapes
print(f"X shape: {X.shape}")
print(f"A shape: {model.A.shape}")
print(f"B shape: {model.B.shape}")
print(f"C shape: {model.C.shape}")

# Rearrange into blocks
X_blocks, A_blocks, B_blocks, C_blocks = [
    rearrange(x, "b (c l) ... -> b c l ...", l=model.block_len)
    for x in (X, model.A, model.B, model.C)
]

print(f"\nAfter rearrange into blocks:")
print(f"X_blocks shape: {X_blocks.shape}")
print(f"A_blocks shape: {A_blocks.shape}")
print(f"B_blocks shape: {B_blocks.shape}")
print(f"C_blocks shape: {C_blocks.shape}")

# Rearrange A_blocks
A_blocks_rearranged = rearrange(A_blocks, "b c l h -> b h c l")
print(f"\nA_blocks rearranged: {A_blocks_rearranged.shape}")

# Compute A_cumsum
A_cumsum = torch.cumsum(A_blocks_rearranged, dim=-1)
print(f"A_cumsum shape: {A_cumsum.shape}")

# Compute segsum of A_blocks
L = torch.exp(model.segsum(A_blocks_rearranged))
print(f"L shape: {L.shape}")

# Compute Y_diag
Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C_blocks, B_blocks, L, X_blocks)
print(f"Y_diag shape: {Y_diag.shape}")

# Compute intra-chunk states
decay_states = torch.exp((A_cumsum[:, :, :, -1:] - A_cumsum))
states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B_blocks, decay_states, X_blocks)
print(f"\nIntra-chunk states:")
print(f"decay_states shape: {decay_states.shape}")
print(f"states shape: {states.shape}")

# Compute inter-chunk recurrence
initial_states = torch.zeros_like(states[:, :1])
states_concat = torch.cat([initial_states, states], dim=1)
decay_chunk = torch.exp(model.segsum(torch.nn.functional.pad(A_cumsum[:, :, :, -1], (1, 0))))
new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states_concat)
states_final = new_states[:, :-1]
print(f"\nInter-chunk recurrence:")
print(f"states_concat shape: {states_concat.shape}")
print(f"decay_chunk shape: {decay_chunk.shape}")
print(f"new_states shape: {new_states.shape}")
print(f"states_final shape: {states_final.shape}")

# Compute state-to-output conversion
state_decay_out = torch.exp(A_cumsum)
Y_off = torch.einsum('bclhn,bchpn,bhcl->bclhp', C_blocks, states_final, state_decay_out)
print(f"\nState-to-output:")
print(f"state_decay_out shape: {state_decay_out.shape}")
print(f"Y_off shape: {Y_off.shape}")

# Combine diagonal and off-diagonal terms
Y = rearrange(Y_diag + Y_off, "b c l h p -> b (c l) h p")
print(f"\nFinal output Y shape: {Y.shape}")
