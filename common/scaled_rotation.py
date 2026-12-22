def fit_rotation(source, target):
    import torch

    source, target = source.float(), target.float()
    a, b = source.mean(0), target.mean(0)
    x, y = source - a, target - b
    u, _, vh = torch.linalg.svd((x.T @ y).cpu().double(), full_matrices=False)
    w = (u @ vh).to(x) * (y.norm() / x.norm())
    return w, b - a @ w
