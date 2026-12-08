import torch

# تحديد الجهاز المتاح
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Selected Device:", device)

# إنشاء Tensor على الجهاز المحدد
x = torch.rand(3, 3).to(device)

print("\nTensor:")
print(x)

print("\nTensor Device:")
print(x.device)