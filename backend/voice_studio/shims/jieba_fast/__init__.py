"""jieba_fast（要C++コンパイラ）の代わりに純Python版jiebaを使う。中国語処理でのみ参照される。"""
from jieba import *  # noqa: F401,F403
from jieba import setLogLevel  # noqa: F401
