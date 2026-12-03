"""Заглушка: monotonic_align нужен только при обучении; для синтеза не вызывается (на Windows не собираем Cython)."""


def maximum_path_c(*args, **kwargs):
    raise NotImplementedError("monotonic_align нужен только для обучения")
