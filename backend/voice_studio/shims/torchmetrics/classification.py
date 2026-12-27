import torch


class MulticlassAccuracy(torch.nn.Module):
    """上位k件に正解が含まれる割合（micro平均）。"""

    def __init__(self, num_classes, top_k=1, average="micro", multidim_average="global", ignore_index=None):
        super().__init__()
        self.top_k, self.ignore_index = top_k, ignore_index

    @torch.no_grad()
    def forward(self, logits, target):
        hit = (logits.topk(self.top_k, dim=1).indices == target.unsqueeze(1)).any(dim=1)
        if self.ignore_index is not None:
            hit = hit[target != self.ignore_index]
        return hit.float().mean()
