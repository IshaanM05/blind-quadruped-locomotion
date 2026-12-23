import torch

# The networks in these tests are tiny: more threads only fight each other, and any training run
# on the same machine, for the CPU.
torch.set_num_threads(1)
