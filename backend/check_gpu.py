import torch

is_cuda_available = torch.cuda.is_available()

print("--- GPU Check ---")
if is_cuda_available:
    gpu_name = torch.cuda.get_device_name(0)
    print(f"✅ ¡Éxito! CUDA está disponible.")
    print(f"   GPU detectada: {gpu_name}")
    print("   Podemos proceder con la configuración acelerada por GPU.")
else:
    print("❌ Error: CUDA no está disponible.")
    print("   PyTorch no puede detectar una GPU compatible.")
print("-----------------")