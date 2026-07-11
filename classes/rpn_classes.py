#!/usr/bin/env python310
# -*- coding: utf-8 -*-

from functions.utils import validate_rpn_expression, get_operator_arity
from classes.symbol_classes import *

from typing import Union, List, Optional, Callable, Dict
from enum import Enum
import pandas as pd


class RPNRewardPenalties(float, Enum):
    WRONG_ACT_IDX: float = -1.5
    EXPR_NOT_VALID: float = -1.5
    INVALID_PREDICTIONS: float = -2.0
    INVALID_STACK_DEPTH: float = -1.0
    PROCESS_TRUNCATED: float = -1.0
    REGULAR_STEP: float = -0.01


class RPNExpression:
    __slots__ = [
        '__symbol_sequence', '__str_repr', '__infix_repr', '__expr_length',
        '__is_valid', '__depth', '__diversity', '__complexity'
    ]

    def __init__(
            self, symbols: SymbolSequence, infix_repr: str, string_repr: str,
            expr_depth: Union[int, float], expr_diversity: Union[int, float],
            expr_complexity: Union[int, float]
    ):
        self.__symbol_sequence: SymbolSequence = symbols
        self.__expr_length: int = len(self.__symbol_sequence.sequence)
        self.__is_valid: bool = self.__symbol_sequence.is_valid

        self.__infix_repr: str = infix_repr
        self.__str_repr: str = string_repr

        self.__depth: Union[int, float] = expr_depth
        self.__diversity: Union[int, float] = expr_diversity
        self.__complexity: Union[int, float] = expr_complexity

    def __eq__(self, other):
        if not isinstance(other, RPNExpression):
            return NotImplemented

        this = (self.__symbol_sequence, self.__expr_length, self.__is_valid)
        that = (other.symbols, other.expression_length, other.is_valid)
        return this == that

    @property
    def symbols(self) -> SymbolSequence:
        return self.__symbol_sequence

    @property
    def expression_length(self) -> int:
        return self.__expr_length

    @property
    def is_valid(self) -> bool:
        return self.__is_valid

    @property
    def infix_repr(self) -> str:
        return self.__infix_repr

    @property
    def str_repr(self) -> str:
        return self.__str_repr

    @property
    def depth(self) -> Union[int, float]:
        return self.__depth

    @property
    def diversity(self) -> Union[int, float]:
        return self.__diversity

    @property
    def complexity(self) -> Union[int, float]:
        return self.__complexity

    def unpack_sequence(self) -> Tuple[StackSymbol]:
        return self.__symbol_sequence.sequence


class RPNExprContainer:
    __slots__ = [
        '__expressions_stored', '__max_expressions', '__expressions_count',
        '__expr_by_str', '__expr_by_infix'
    ]

    def __init__(self, max_capacity: int = 100):
        self.__expressions_stored: List[RPNExpression] = []
        self.__max_expressions: int = max_capacity
        self.__expressions_count: int = 0

        self.__expr_by_infix: Dict[str, RPNExpression] = {}
        self.__expr_by_str: Dict[str, RPNExpression] = {}

    @property
    def max_expressions(self) -> int:
        return self.__max_expressions

    @max_expressions.setter
    def max_expressions(self, max_capacity: int):
        self.__max_expressions = max_capacity

    @property
    def stored_expressions(self) -> int:
        return self.__expressions_count

    def empty(self):
        self.__expressions_stored = []
        self.__expressions_count = 0

        self.__expr_by_infix = {}
        self.__expr_by_str = {}

        return [], 0

    def __update_expr_dicts(self):
        infix_dict_keys = set(self.__expr_by_infix.keys())
        str_dict_keys = set(self.__expr_by_str.keys())

        for expr in self.__expressions_stored:
            if expr.infix_repr not in infix_dict_keys:
                self.__expr_by_infix.update({
                    expr.infix_repr: expr
                })
            if expr.str_repr not in str_dict_keys:
                self.__expr_by_str.update({
                    expr.str_repr: expr
                })

    def add(self, rpn_expr: RPNExpression) -> bool:
        if rpn_expr in self.__expressions_stored:
            return False
        if self.__expressions_count >= self.__max_expressions:
            return False

        self.__expressions_stored.append(rpn_expr)
        self.__expressions_count += 1
        self.__update_expr_dicts()

        return True

    def get_expr_by_infix(
            self, infix_string: str, unpack_sequence: bool = False
    ):
        res = self.__expr_by_infix.get(infix_string, None)
        if isinstance(res, RPNExpression):
            return res.unpack_sequence() if unpack_sequence else res
        else:
            return res

    def get_expr_by_str(
            self, string_repr: str, unpack_sequence: bool = False
    ):
        res = self.__expr_by_str.get(string_repr, None)
        if isinstance(res, RPNExpression):
            return res.unpack_sequence() if unpack_sequence else res
        else:
            return res

    def print_stored_expressions(self):
        infix_expressions = tuple([_ for _ in self.__expr_by_infix.keys()])
        for index, infix_expressions in enumerate(infix_expressions, start=1):
            print(f"{index}. Infix form of expression: D = {infix_expressions};")


class RPNEnvStack:
    __slots__ = [
        '__supported_operators', '__action_space',
        '__constants_limit', '__max_stack_len',
        '__tokenized_stack', '__virtual_len',
        '__constants_used'
    ]

    def __init__(
            self, operators_dict: Dict[str, Callable], action_space: Dict[int, StackSymbol],
            max_stack_len: int = 9, const_usage_limit: int = 1
    ):
        self.__supported_operators: Dict[str, Callable] = operators_dict
        self.__action_space: Dict[int, StackSymbol] = action_space

        self.__constants_limit: int = const_usage_limit
        self.__max_stack_len: int = max_stack_len

        self.__tokenized_stack: List[StackSymbol] = []
        self.__virtual_len: int = 0

        self.__constants_used: int = 0

    def __repr__(self):
        return f"PRNEnvStack(tokenized_stack='{' '.join([str(_.value) for _ in self.tokenized_stack])}')"

    @property
    def consts_lim(self):
        return self.__constants_limit

    @consts_lim.setter
    def consts_lim(self, consts_num: int):
        self.__constants_limit = consts_num

    @property
    def consts_used(self):
        return self.__constants_used

    @property
    def max_length(self):
        return self.__max_stack_len

    @max_length.setter
    def max_length(self, max_len: int):
        self.__max_stack_len = max_len

    @property
    def tokenized_stack(self) -> List[StackSymbol]:
        return self.__tokenized_stack

    @property
    def virtual_len(self) -> int:
        return self.__virtual_len

    def discard(self):
        self.__tokenized_stack = []
        self.__virtual_len = 0

    def get_symbol_arity(self, symbol: Optional[StackSymbol]) -> Optional[int]:
        return get_operator_arity(
            operation_symbol=symbol,
            supported_operators=self.__supported_operators
        )

    def push(self, symbol: StackSymbol):
        self.tokenized_stack.append(symbol)

        if symbol.type in (SymbolTypes.VAR_TYPE, SymbolTypes.CONST_TYPE):
            self.__virtual_len += 1

        elif symbol.type == SymbolTypes.SYMB_TYPE:
            arity = self.get_symbol_arity(symbol) or 0
            self.__virtual_len = (self.virtual_len - arity) + 1

    def get_action_mask(self) -> Dict[int, Union[int, float]]:
        new_mask = {key: 0 for key in self.__action_space.keys()}
        self.__constants_used = sum(1 for _ in self.tokenized_stack if _.type == SymbolTypes.CONST_TYPE)

        if len(self.tokenized_stack) >= self.__max_stack_len:
            for key, token in self.__action_space.items():
                if token.type == SymbolTypes.TERM_TYPE:
                    new_mask[key] = 1
                    return new_mask

        for key, token in self.__action_space.items():
            # ToDo(Developer): Check TERM_TYPE later
            if token.type == SymbolTypes.TERM_TYPE:
                if self.virtual_len == 1 and len(self.tokenized_stack) > 0:
                    new_mask[key] = 1
                else:
                    new_mask[key] = 0
            elif token.type == SymbolTypes.CONST_TYPE:
                new_mask[key] = 1 if self.__constants_used < self.__constants_limit else 0
            elif token.type == SymbolTypes.VAR_TYPE:
                new_mask[key] = 1
            elif token.type == SymbolTypes.SYMB_TYPE:
                arity = self.get_symbol_arity(token) or 0
                new_mask[key] = 1 if self.virtual_len >= arity else 0

        return new_mask

    def validate(self) -> bool:
        return validate_rpn_expression(
            rpn_sequence=self.tokenized_stack,
            allowed_operators=self.__supported_operators
        )

    def evaluate_stack_without_consts(
            self, dataset: pd.DataFrame, mapping_dict: dict
    ):
        mapping_dict = mapping_dict or {column: column for column in dataset.columns.to_list()}
        supported_operations = set(self.__supported_operators.keys())
        supported_vars = set(mapping_dict.keys())
        temp_stack = []

        if not self.tokenized_stack:
            return []

        for stack_obj in self.tokenized_stack:
            # print(f"temp_stack: {temp_stack}")
            if stack_obj.type == SymbolTypes.TERM_TYPE:
                # Ignore SymbolTypes.TERM_TYPE; placeholder
                continue

            elif stack_obj.type == SymbolTypes.VAR_TYPE:
                if stack_obj.value in supported_vars:
                    temp_stack.append(dataset[mapping_dict[stack_obj.value]])
                else:
                    return []

            elif stack_obj.type == SymbolTypes.NUM_TYPE:
                temp_stack.append(stack_obj.value)

            elif stack_obj.type == SymbolTypes.CONST_TYPE:
                return []   # !!!

            elif stack_obj.type == SymbolTypes.SYMB_TYPE:
                operator_arity = self.get_symbol_arity(stack_obj)
                if len(temp_stack) < operator_arity:
                    return []
                operator_args = [temp_stack.pop(-1) for _ in range(operator_arity)][::-1]

                if stack_obj.value not in supported_operations:
                    return []
                operator_func = self.__supported_operators[stack_obj.value]

                temp_res = operator_func(*[_ for _ in operator_args])
                temp_stack.append(temp_res)

        eval_res = temp_stack[0]
        return eval_res

    def evaluate_stack_with_consts(
            self, dataset: pd.DataFrame, mapping_dict: dict, const_values: list
    ):
        mapping_dict = mapping_dict or {column: column for column in dataset.columns.to_list()}
        supported_operations = set(self.__supported_operators.keys())
        supported_vars = set(mapping_dict.keys())
        const_count = 0
        temp_stack = []

        if not self.tokenized_stack:
            return []

        for stack_obj in self.tokenized_stack:
            # print(f"temp_stack: {temp_stack}")
            if stack_obj.type == SymbolTypes.TERM_TYPE:
                # Ignore SymbolTypes.TERM_TYPE; placeholder
                continue

            elif stack_obj.type == SymbolTypes.VAR_TYPE:
                if stack_obj.value in supported_vars:
                    temp_stack.append(dataset[mapping_dict[stack_obj.value]])
                else:
                    return []

            elif stack_obj.type == SymbolTypes.NUM_TYPE:
                temp_stack.append(stack_obj.value)

            elif stack_obj.type == SymbolTypes.CONST_TYPE:
                temp_stack.append(const_values[const_count])
                const_count += 1

            elif stack_obj.type == SymbolTypes.SYMB_TYPE:
                operator_arity = self.get_symbol_arity(stack_obj)
                if len(temp_stack) < operator_arity:
                    return []
                operator_args = [temp_stack.pop(-1) for _ in range(operator_arity)][::-1]

                if stack_obj.value not in supported_operations:
                    return []
                operator_func = self.__supported_operators[stack_obj.value]

                temp_res = operator_func(*[_ for _ in operator_args])
                temp_stack.append(temp_res)

        eval_res = temp_stack[0]
        return eval_res

    def to_infix(self, const_values: Optional[list] = None):
        string_stack: List[str] = []
        if not self.tokenized_stack:
            return ""

        const_counter = 0
        for symbol in self.tokenized_stack:
            if symbol.type in (SymbolTypes.VAR_TYPE, SymbolTypes.CONST_TYPE):
                if const_values is not None and symbol.type == SymbolTypes.CONST_TYPE:
                    string_stack.append(const_values[const_counter])
                    const_counter += 1
                else:
                    string_stack.append(str(symbol.value))

            elif symbol.type == SymbolTypes.SYMB_TYPE:
                arity = self.get_symbol_arity(symbol) or 0
                if len(string_stack) < arity:
                    return ""

                # [::-1] expression allows to revers the list
                args = [string_stack.pop(-1) for _ in range(arity)][::-1]
                if arity == 2:
                    # Binary operators are placed between their operands
                    sub_expr = f"({args[0]} {symbol.value} {args[1]})"
                elif arity == 1:
                    # Unary operators
                    if symbol.value == '^ 2':
                        # Separate case for specific (unary) square operator
                        sub_expr = f"({args[0]} ** 2)"
                    else:
                        # Operators (funcs) like sin(x)/cos(x)
                        sub_expr = f"{symbol.value}({args[0]})"
                else:
                    # 0-operands operators (constants like "Pi" etc.)
                    sub_expr = str(symbol.value)

                string_stack.append(sub_expr)
        return string_stack[0] if len(string_stack) == 1 else ""

    def string_repr(self):
        return ' '.join([_.value for _ in self.tokenized_stack]) if self.tokenized_stack else ''
