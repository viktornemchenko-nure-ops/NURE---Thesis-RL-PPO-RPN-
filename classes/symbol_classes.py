#!/usr/bin/env python310
# -*- coding: utf-8 -*-

from typing import NamedTuple, Union, Tuple
from enum import Enum


class SymbolTypes(Enum):
    CONST_TYPE = "const"
    SYMB_TYPE = "symbol"
    NUM_TYPE = "number"
    TERM_TYPE = "end"
    VAR_TYPE = "var"


class StackSymbol(NamedTuple):
    type: Union[str, SymbolTypes]
    value: Union[int, float, str]


class SymbolSequence(NamedTuple):
    sequence: Tuple[StackSymbol]
    seq_length: int
    is_valid: bool
