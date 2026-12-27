"""本物はHDD上での読み込みに約1分かかる。上流のモデル定義が使うのは土台クラスだけなので、nn.Moduleで代える。

学習ループは voice_studio.training が自前で持ち、Lightningの機能は使わない。
"""
from torch.nn import Module as LightningModule  # noqa: F401
