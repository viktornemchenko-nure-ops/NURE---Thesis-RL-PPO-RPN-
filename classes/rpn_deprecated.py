#!/usr/bin/env python310
# -*- coding: utf-8 -*-

from typing import NamedTuple, Union, List, Optional
import inspect

TERM_TYPE = "end"
CONST_TYPE = "const"
SYMB_TYPE = "symbol"
NUM_TYPE = "number"
VAR_TYPE = "var"


class StackSymbol(NamedTuple):
    type: str
    value: Union[int, float, str]


class RPNStack:
    def __init__(self, operators_dict: dict, unary_operators: bool = False):
        self.__unary_operators_enabled: bool = unary_operators
        self.__stack_len_threshold: int = 2 if unary_operators else 3
        self.__supported_operators = operators_dict

        self.history: List[StackSymbol] = []
        self.stack: List[StackSymbol] = []

        self.expected: List[str] = []

    def __repr__(self):
        return f"RPNStack(history='{' '.join([str(_.value) for _ in self.history])}')"

    def reset(self):
        self.history = []
        self.stack = []

    def _get_allowed(self):
        stack_len = len(self.stack)
        if stack_len == 0:
            return tuple([NUM_TYPE])
        elif stack_len == 1:
            return tuple([NUM_TYPE, SYMB_TYPE] if self.__unary_operators_enabled else [NUM_TYPE])
        else:
            return tuple([NUM_TYPE, SYMB_TYPE])

    def _get_symbol_arity(self, symbol: Optional[StackSymbol]) -> Optional[int]:
        allowed_symbols = set(self.__supported_operators.keys())
        if symbol and symbol.value in allowed_symbols:
            symbol_associated_func = self.__supported_operators[symbol.value]
            symbol_func_arity = len(inspect.signature(symbol_associated_func).parameters)
            return symbol_func_arity
        else:
            return None

    def _check_stack_state(self) -> bool:
        last_symb = self.stack[-1] if self.stack else None
        _ = self._get_symbol_arity(last_symb)  # Тут може бути None
        symb_arity = _ if _ else int(bool(_))  # Це захист від None
        return len(self.stack) > symb_arity and last_symb.type == SYMB_TYPE

    def _recover_stack(self, operator: Optional[StackSymbol] = None, operands: Optional[List[StackSymbol]] = None):
        if operands:
            self.stack.extend(operands)
        if operator:
            self.stack.append(operator)

    def _recalc_stack(self):
        operator_obj = self.stack.pop(-1)
        operator_arity = self._get_symbol_arity(operator_obj)
        if operator_arity is None or len(self.stack) < operator_arity:
            self._recover_stack(operator_obj)
            return False

        operator_args = []
        for _ in range(operator_arity):
            operand_obj = self.stack.pop(-1)
            operator_args.insert(0, operand_obj)

        num_type_count = sum(1 for arg in operator_args if arg.type == NUM_TYPE)
        if num_type_count < operator_arity:
            self._recover_stack(operator_obj, operator_args)
            return False

        try:
            operator_func = self.__supported_operators[operator_obj.value]
            calc_res = operator_func(*[_.value for _ in operator_args])
            self.stack.append(
                StackSymbol(type=NUM_TYPE, value=calc_res)
            )
        except Exception:
            self._recover_stack(operator_obj, operator_args)
            return False
        else:
            return True

    def _add_to_stack(self, to_add: StackSymbol):
        self.history.append(to_add)
        self.stack.append(to_add)

    def push_and_recalc(self, symbol: StackSymbol):
        allowed_symbols = self._get_allowed()
        # print("allowed: ", allowed_symbols)
        if symbol.type in allowed_symbols:
            self._add_to_stack(symbol)
            # print("stack:", [_.value for _ in self.stack])
            # print("recalc state:", self._check_stack_state(), '\n')
            return self._recalc_stack() if self._check_stack_state() else False
        else:
            return False
