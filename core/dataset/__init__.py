#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset adapter selection.

Founded in 2026-11-23
Modified in 2026-12-05
@author: yinlb
"""

from core.dataset.base import DatasetAdapter
from core.dataset.npy_csv import NpyCsvAdapter

ADAPTERS = {'npy_csv': NpyCsvAdapter}


def create_adapter(cfg: dict) -> DatasetAdapter:
    """
    Create the adapter selected by dataset.type.

    Args:
        cfg: Merged configuration dictionary.

    Returns:
        DatasetAdapter: Configured dataset adapter.

    Raises:
        ValueError: If the requested adapter is unknown.
    """
    name = cfg.get('dataset', {}).get('type', 'npy_csv')
    if name not in ADAPTERS:
        raise ValueError(
            'Unknown dataset.type: {0!r}; available: {1}'.format(
                name, sorted(ADAPTERS)
            )
        )
    return ADAPTERS[name](cfg)


__all__ = ['DatasetAdapter', 'NpyCsvAdapter', 'create_adapter']
