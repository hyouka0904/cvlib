"""The user's own modules as graph components.

A *source* is a Python file or a folder the user added (:mod:`cvlib.custom.sources`). Its ``nn.Module`` classes become
components named ``<source>.<Class>`` (:mod:`cvlib.custom.loader`, :mod:`cvlib.custom.adapt`); a dot in the type of a
graph node means such a component. A training keeps a copy of the code it used (:mod:`cvlib.custom.snapshot`).
Interfaces look at own code through a process of its own (:mod:`cvlib.custom.helper`).

Importing this package loads neither PyTorch nor any of the user's files.
"""
