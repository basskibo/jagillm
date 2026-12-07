"""Print what PyTorch sees on this machine. Run: python scripts/check_env.py"""
import platform
import sys

import torch

print(f"python      {sys.version.split()[0]}  ({platform.machine()})")
print(f"torch       {torch.__version__}")
print(f"threads     {torch.get_num_threads()} intra-op, {torch.get_num_interop_threads()} inter-op")
print(f"oneDNN      {torch.backends.mkldnn.is_available()}  (fast CPU kernels)")
print(f"CPU ISA     {torch.backends.cpu.get_cpu_capability()}")
print(f"CUDA        {torch.cuda.is_available()}")
xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
print(f"Intel XPU   {xpu}  (needs the XPU build of torch, not installed here)")

# Autograd smoke test: d/dx of sum(x^2) is 2x
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
(x ** 2).sum().backward()
assert torch.equal(x.grad, torch.tensor([2.0, 4.0, 6.0]))
print("autograd    ok")
