#!/usr/bin/env python310
# -*- coding: utf-8 -*-

from classes.symbol_classes import StackSymbol, SymbolSequence, SymbolTypes
from typing import Union, List, Tuple, Dict, Optional, Callable
from enum import Enum
import numpy as np
import inspect

from scipy.stats import pearsonr, spearmanr


class LocalConsts(float, Enum):
    COMPLEXITY_ALPHA = 0.001808414856020707
    DIVERSITY_BETA = 0.0525


def get_operator_arity(
        operation_symbol: StackSymbol, supported_operators: Dict[str, Callable]
) -> Optional[int]:
    allowed_symbols = set(supported_operators.keys())
    if operation_symbol and operation_symbol.value in allowed_symbols:
        symbol_associated_func: Callable = supported_operators[operation_symbol.value]
        return len(inspect.signature(symbol_associated_func).parameters)
    else:
        return None


def validate_rpn_expression(
        rpn_sequence: Union[SymbolSequence, List[StackSymbol], Tuple[StackSymbol]],
        allowed_operators: Dict[str, Callable]
) -> bool:
    rpn_sequence = rpn_sequence.sequence if isinstance(rpn_sequence, SymbolSequence) else rpn_sequence
    if not rpn_sequence:
        return False
    if not allowed_operators:
        return False

    has_content = False
    v_len = 0

    for token in rpn_sequence:
        if token.type == SymbolTypes.TERM_TYPE:
            # Ignore SymbolTypes.TERM_TYPE; placeholder
            continue

        if token.type in (SymbolTypes.NUM_TYPE, SymbolTypes.VAR_TYPE, SymbolTypes.CONST_TYPE):
            v_len += 1
            has_content = True

        elif token.type == SymbolTypes.SYMB_TYPE:
            arity = get_operator_arity(token, allowed_operators) or 0
            if v_len < arity:
                # Invalid expression
                return False
            v_len = v_len - arity + 1

    return v_len == 1 and has_content


# calculate_rpn_expr_depth - Hard Constraint
def calculate_rpn_expr_depth(
        rpn_sequence: Union[SymbolSequence, List[StackSymbol], Tuple[StackSymbol]],
        allowed_operators: Dict[str, Callable]
) -> int:
    rpn_sequence = rpn_sequence.sequence if isinstance(rpn_sequence, SymbolSequence) else rpn_sequence

    if not rpn_sequence:
        return 0
    if not allowed_operators:
        return 0

    # Stack for "depth" values only
    depth_stack: List[int] = []

    for symbol in rpn_sequence:
        # All type of filler-symbols (i.e. vars & consts) have depth of 1
        if symbol.type in (SymbolTypes.VAR_TYPE, SymbolTypes.CONST_TYPE):
            depth_stack.append(1)

        elif symbol.type == SymbolTypes.SYMB_TYPE:
            # We do not add any depth for symbols
            arity = get_operator_arity(symbol, allowed_operators) or 0

            # Invalid syntax (len < operator arity)
            if len(depth_stack) < arity:
                return 0

            # Pulling out depths of operator's operands
            popped_depths = [depth_stack.pop(-1) for _ in range(arity)]
            # New depth is max of operand's depths + 1 ('cause of performed operation and its result)
            # And we are interested in true (total, max) depth only
            new_depth = max(popped_depths) + 1 if popped_depths else 1
            depth_stack.append(new_depth)

    return depth_stack[0] if len(depth_stack) == 1 else 0


# calculate_rpn_expr_diversity - Exploration Bonus
def calculate_rpn_expr_diversity(
        rpn_sequence: Union[SymbolSequence, List[StackSymbol], Tuple[StackSymbol]],
        expected_vars: Union[list, tuple, set],
        vars_weight: float = 0.7, variety_weight: float = 0.3
) -> Union[float, int]:
    rpn_sequence = rpn_sequence.sequence if isinstance(rpn_sequence, SymbolSequence) else rpn_sequence
    total_tokens = rpn_sequence.seq_length if isinstance(rpn_sequence, SymbolSequence) else len(rpn_sequence)

    variety_weight = variety_weight or 0.3
    vars_weight = vars_weight or 0.7

    if not rpn_sequence:
        return 0.0
    if not expected_vars:
        return 0.0

    if not isinstance(expected_vars, set):
        expected_vars = set(expected_vars)

    # Vars that are present in stack
    used_vars = {s.value for s in rpn_sequence if s.type == SymbolTypes.VAR_TYPE}

    # Part of used vars in regard to expected (allowed) vars
    # (used_vars & expected_vars) - intersection of 2 sets
    var_coverage = len(used_vars & expected_vars) / len(expected_vars)

    unique_tokens = len(set(s.value for s in rpn_sequence))
    # Unique (used) tokens to total (used) tokens ratio
    token_variety = unique_tokens / total_tokens

    # Resulting score: sum of (param weight * param value) pairs
    diversity_score = (vars_weight * var_coverage) + (variety_weight * token_variety)
    return diversity_score or 0


# calculate_rpn_expr_weighted_complexity - anti-Bloat value
def calculate_rpn_expr_weighted_complexity(
        rpn_sequence: Union[SymbolSequence, List[StackSymbol], Tuple[StackSymbol]],
        weights: Dict[str, int]
) -> int:
    rpn_sequence = rpn_sequence.sequence if isinstance(rpn_sequence, SymbolSequence) else rpn_sequence
    # .get(_, N) - returns N value if res of .get(_) is None
    # if token.type != SymbolTypes.TERM_TYPE - can be ignored now
    total_weight = sum(weights.get(symb.value, 0) for symb in rpn_sequence)
    return total_weight or 0


def calculate_base_fitness_loss(
        t_y: Union[list, tuple, np.array], p_y: Union[list, tuple, np.array]
) -> float:
    # if len(t_y) != len(p_y):
    if np.size(t_y) != np.size(p_y):
        print(1, np.size(t_y), np.size(p_y))
        return 999.0  # Returning big loss instead of zero value (0.0)

    z_predicted = np.arcsinh(p_y)
    z_target = np.arcsinh(t_y)

    reward_loss = np.sqrt(np.mean((z_target - z_predicted) ** 2))
    if np.isnan(reward_loss) or np.isinf(reward_loss):
        print(2)
        return 999.0
    return reward_loss


def calculate_pearson_coeff(
        y_targ: Union[list, tuple, np.array], y_pred: Union[list, tuple, np.array]
):
    try:
        pear_corr, _ = pearsonr(y_pred, y_targ) or 0.0
        spear_corr, _ = spearmanr(y_pred, y_targ) or 0.0

        corr_coeff = (pear_corr if pear_corr > spear_corr else spear_corr) or 0.0
        if np.isnan(corr_coeff):
            corr_coeff = 0.0

    except Exception:
        corr_coeff = 0.0  # Захист на випадок помилок розрахунку
    return corr_coeff


# def calculate_total_reward(
#         y_targ: Union[list, tuple, np.array], y_pred: Union[list, tuple, np.array],
#         complexity: Union[int, float], diversity: Union[int, float],
#         alpha: float, beta: float = 0.0525
# ) -> float:
#     base_fitness_loss = calculate_base_fitness_loss(t_y=y_targ, p_y=y_pred)
#     pearson_coeff = calculate_pearson_coeff(y_targ=y_targ, y_pred=y_pred)
#
#     if pearson_coeff > 0.5:
#         bonus_factor = 1.0 + (pearson_coeff * 3.0)
#         base_fitness_loss = base_fitness_loss / bonus_factor
#
#     alpha = alpha if alpha is not None else LocalConsts.COMPLEXITY_ALPHA
#     beta = beta if beta is not None else LocalConsts.DIVERSITY_BETA
#
#     complexity_penalty = alpha * complexity
#     diversity_bonus = beta * diversity
#
#     total_reward = np.exp(-base_fitness_loss) * np.exp(-complexity_penalty) + diversity_bonus
#     return float(total_reward)


# ToDo(Developer): New calculate_total_reward func
def calculate_total_reward(
        y_targ: Union[list, tuple, np.array], y_pred: Union[list, tuple, np.array],
        complexity: Union[int, float], diversity: Union[int, float],
        alpha: float, beta: float = 0.0525
) -> float:
    base_fitness_loss = calculate_base_fitness_loss(t_y=y_targ, p_y=y_pred)
    pearson_coeff = calculate_pearson_coeff(y_targ=y_targ, y_pred=y_pred)

    if pearson_coeff > 0.5:
        bonus_factor = 1.0 + (pearson_coeff * 3.0)
        base_fitness_loss = base_fitness_loss / bonus_factor

    alpha = alpha if alpha is not None else LocalConsts.COMPLEXITY_ALPHA
    beta = beta if beta is not None else LocalConsts.DIVERSITY_BETA

    complexity_penalty = alpha * complexity
    diversity_bonus = beta * diversity

    # МІНЯЄМО ЕКСПНЕНТУ НА РАЦІОНАЛЬНИЙ МІСТОК:
    # Замість: np.exp(-base_fitness_loss) * np.exp(-complexity_penalty) + diversity_bonus

    rational_fitness = 1.0 / (1.0 + base_fitness_loss)
    complexity_decay = np.exp(-complexity_penalty)  # Штраф за довжину залишаємо експоненційним (anti-bloat)

    total_reward = rational_fitness * complexity_decay + diversity_bonus
    return float(total_reward)


# ToDo(Developer): Нова функція pearson_reward_multiplier
def pearson_reward_multiplier(
        pearson_val: float,
        count: int,
        steps_k: float,  # Поточні кроки в тисячах (model.num_timesteps / 1000)
        max_steps_k: float = 100.0,  # Якщо загалом 100k кроків
        def_multiplier: float = 1.0):
    reward_multiplier = def_multiplier or 1.0

    # 🛡️ ПРЕЦИЗІЙНИЙ ІМУНІТЕТ: Якщо формула досконала (pc >= 0.98),
    # вона отримує недоторканність ОДРАЗУ, незалежно від етапу навчання.
    if pearson_val >= 0.975:
        return reward_multiplier

    # 1. Твоя крута логіка динамічного порогу (росте від 0.2 до 0.85)
    progress = min(1.0, max(0.0, steps_k / max_steps_k))
    min_frame = 0.2
    max_frame = 0.925
    pearson_threshold = min_frame + (max_frame - min_frame) * progress

    # 2. Розподіл по зонах (Твоя логіка тепер працює в межах безпечного вікна)
    if pearson_val < pearson_threshold:
        # ЗОНА А: Сміття, яке відстає від поточного прогресу (швидке згасання)
        if count > 100:
            reward_multiplier = max(0.025, 25.0 / count)
    else:
        # ЗОНА Б: Формули, які встигають за прогресом, але ще не ідеальні (плавне згасання)
        if count > 100:
            reward_multiplier = max(0.050, 50.0 / count)

    return reward_multiplier

# # ToDo(Developer): Old (changed) pearson_reward_multiplier
# def pearson_reward_multiplier(
#         pearson_val: float, count: int,
#         pearson_threshold: float = 0.819, def_multiplier: float = 1.0
# ):
#     reward_multiplier = def_multiplier or 1.0
#
#     # Immunity Shield (upon certain Pearson coef value)
#     if pearson_val >= 0.869:
#         return reward_multiplier
#
#     if pearson_val < pearson_threshold:
#         # ЗОНА А: Швидке придушення сміттєвих патернів
#         if count > 100:
#             reward_multiplier = max(0.025, 20.0 / count)
#     else:
#         # ЗОНА Б: Лагідний інкубатор для перспективних патернів
#         if count > 200:
#             reward_multiplier = max(0.03125, 50.0 / count)
#
#     return reward_multiplier


# # ToDo(Developer): New pearson_reward_multiplier
# def pearson_reward_multiplier(
#         pearson_val: float, count: int,
#         pearson_threshold: float = 0.85, def_multiplier: float = 1.0
# ):
#     reward_multiplier = def_multiplier or 1.0
#
#     # 🛡️ ЩИТ ІМУНІТЕТУ: Якщо формула досконала (або максимально близька до ідеалу),
#     # ми повністю вимикаємо для неї штраф за повторення. Нехай агент цементує її у вагах!
#     if pearson_val >= 0.99:
#         return reward_multiplier
#
#     if pearson_val < pearson_threshold:
#         # ЗОНА А: Нові зміщені точки 50->0.2, 100->0.1, 200->0.05, 400->0.025
#         if count > 50:
#             # Чиста обернена пропорційність з чисельником 10.0
#             reward_multiplier = max(0.025, 10.0 / count)
#     else:
#         # ЗОНА Б: Нові зміщені точки 100->0.25, 200->0.125, 400->0.0625, 800->0.03125
#         if count > 100:
#             # Чиста обернена пропорційність з чисельником 25.0
#             reward_multiplier = max(0.03125, 25.0 / count)
#
#     return reward_multiplier

# def pearson_reward_multiplier(
#         pearson_val: float, count: int,
#         pearson_threshold: float = 0.85, def_multiplier: float = 1.0
# ):
#     reward_multiplier = def_multiplier or 1.0
#
#     if pearson_val < pearson_threshold:
#         # ЗОНА А: Нові зміщені точки 50->0.2, 100->0.1, 200->0.05, 400->0.025
#         if count > 50:
#             # Чиста обернена пропорційність з чисельником 10.0
#             reward_multiplier = max(0.025, 10.0 / count)
#     else:
#         # ЗОНА Б: Нові зміщені точки 100->0.25, 200->0.125, 400->0.0625, 800->0.03125
#         if count > 100:
#             # Чиста обернена пропорційність з чисельником 25.0
#             reward_multiplier = max(0.03125, 25.0 / count)
#
#     return reward_multiplier
