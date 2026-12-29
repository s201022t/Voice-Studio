import inspect

import torch


class BaseModel(torch.nn.Module):
    INTERN: list = []
    EXTERN: list = []

    @property
    def device(self):
        return next(self.parameters()).device

    @classmethod
    def load(cls, location, *args, strict: bool = False, **kwargs):
        saved = torch.load(str(location), map_location="cpu", weights_only=True)
        known = inspect.signature(cls).parameters
        model = cls(*args, **{k: v for k, v in {**saved["metadata"]["kwargs"], **kwargs}.items() if k in known})
        model.load_state_dict(saved["state_dict"], strict=strict, assign=True)
        model.metadata = saved["metadata"]
        return model
