"""GPT-SoVITSのtools.my_utilsがimport時にだけ要求するgradioの最小代替。UIは使わない。"""


def Warning(message, *args, **kwargs):  # noqa: A001
    print(message)
