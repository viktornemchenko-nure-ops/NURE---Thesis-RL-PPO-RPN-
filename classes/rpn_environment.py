#!/usr/bin/env python310
# -*- coding: utf-8 -*-

from gymnasium.core import RenderFrame
from gymnasium import spaces

from classes.rpn_classes import RPNRewardPenalties, RPNExpression, RPNExprContainer
from classes.rpn_classes import RPNEnvStack

from functions.utils import calculate_rpn_expr_weighted_complexity
from functions.utils import calculate_rpn_expr_diversity
from functions.utils import calculate_rpn_expr_depth
from functions.utils import calculate_total_reward
from functions.utils import calculate_base_fitness_loss
from functions.utils import calculate_pearson_coeff
from functions.utils import pearson_reward_multiplier
from classes.symbol_classes import *

from typing import Union, Optional, Callable, Dict, Any
from scipy.optimize import minimize
import gymnasium as gym
import pandas as pd
import numpy as np


class RPNMaskableEnv(gym.Env):
    def __init__(
            self, supported_operators: Dict[str, Callable],
            supported_tokens: Dict[str, SymbolTypes],
            tokens_weight: Dict[str, Union[int, float]],
            reward_kwargs: Dict[str, Union[int, float]],
            total_time_steps: int,
            dataset: pd.DataFrame,
            dataset_cols_map: Dict[str, str],
            best_expr_container: RPNExprContainer,
            validation_batch_size: float = 0.1,
            max_steps: int = 9, constants_limit: int = 1, max_stack_depth: int = 5,
            container_reward_threshold: float = 0.75
    ):
        # --- Outer (arg-based) values:
        self.__supported_operators: Dict[str, Callable] = supported_operators
        self.__supported_tokens: Dict[str, SymbolTypes] = supported_tokens
        self.__token_weights: Dict[str, Union[int, float]] = tokens_weight
        self.__reward_kwargs: Dict[str, Union[int, float]] = reward_kwargs

        # --- Number (num-based) values:
        self.__container_reward_threshold: float = container_reward_threshold
        self.__actions_num = len(self.__supported_tokens)
        self.__constants_allowed = constants_limit
        self.__max_stack_depth = max_stack_depth
        self.__max_steps_allowed = max_steps
        self.__prev_max_reward: float = 0.0
        self.__current_step = 0

        # --- Dataset related
        vbs = validation_batch_size if 0.1 <= validation_batch_size <= 1.0 else 0.1
        self.__validation_batch: Optional[pd.DataFrame] = None
        self.__columns_map: Dict[str, str] = dataset_cols_map
        self.__validation_samples_frac: float = vbs
        self.__dataset: pd.DataFrame = dataset

        # --- [prep] "action_space"
        action_list = tuple([
            StackSymbol(type=token_type, value=token_value)
            for token_value, token_type in self.__supported_tokens.items()
        ])
        self.__action_map: Dict[int, StackSymbol] = {
            index: action for index, action in enumerate(action_list, start=0)
        }
        self.__reversed_map = {
            stack_symb: index for index, stack_symb in self.__action_map.items()
        }

        # --- [prep] "observation_space"
        # Observation vector size is: (max steps nums * actions number) + 1 (for cur step num)
        self.__total_obs_vector_size = (self.__max_steps_allowed * self.__actions_num) + 4

        # # high_vector = np.ones(self.__max_steps_allowed * self.__actions_num, dtype=np.float32)
        # # high_step = np.array([float(self.__max_steps_allowed)], dtype=np.float32)
        # # total_high = np.concatenate([high_vector, high_step])
        #
        # # ToDo(Developer): scaled_step here
        # total_high = np.ones((self.__max_steps_allowed * self.__actions_num) + 4, dtype=np.float32)
        # total_low = np.zeros(self.__total_obs_vector_size, dtype=np.float32)

        high_vector = np.ones(self.__max_steps_allowed * self.__actions_num, dtype=np.float32)
        extra_scalars_high = np.ones(4, dtype=np.float32)  # Всі нові скаляри будуть <= 1.0

        total_high = np.concatenate([high_vector, extra_scalars_high])
        total_low = np.zeros(self.__total_obs_vector_size, dtype=np.float32)

        # self.__max_stack_depth

        # --- [init] action_space & observation_space:
        self.action_space = spaces.Discrete(self.__actions_num)
        self.observation_space = spaces.Box(
            low=total_low,
            high=total_high,
            shape=(self.__total_obs_vector_size,),
            dtype=np.float32
        )

        # --- Contained classes
        self.__best_expr_container: RPNExprContainer = best_expr_container
        self.__erpn_stack = RPNEnvStack(
            operators_dict=self.__supported_operators,
            action_space=self.__action_map,
            const_usage_limit=self.__constants_allowed,
            max_stack_len=self.__max_steps_allowed
        )

        # --- New solutions
        self.__expression_history_counts: Dict[str, Union[int, float]] = {}

        # --- Other [Env/Learning]
        self.__expected_time_steps: int = total_time_steps
        self.__cur_time_steps_num: int = 0

        # --- Call reset() on '__init__' end
        self.reset()

    def clear_expression_history(self):
        self.__expression_history_counts.clear()

    def set_cur_time_steps(self, value):
        self.__cur_time_steps_num = value

    @property
    def expected_time_steps(self):
        return self.__expected_time_steps

    @expected_time_steps.setter
    def expected_time_steps(self, value):
        self.__expected_time_steps = value

    @property
    def time_steps(self):
        return self.__cur_time_steps_num

    @time_steps.setter
    def time_steps(self, value):
        self.__cur_time_steps_num = value

    @property
    def expr_count_history(self):
        return self.__expression_history_counts

    @property
    def rpn_stack(self):
        return self.__erpn_stack

    @property
    def rpn_tokens(self):
        return self.__supported_tokens

    @property
    def token_weights(self):
        return self.__token_weights

    @property
    def actions_num(self):
        return self.__actions_num

    @property
    def max_reward(self):
        return self.__prev_max_reward

    @property
    def steps_allowed(self):
        return self.__max_steps_allowed

    @property
    def current_step(self):
        return self.__current_step

    @property
    def validation_batch(self):
        return self.__validation_batch

    @property
    def dataset_columns_map(self):
        return self.__columns_map

    @property
    def env_actions_map(self):
        return self.__action_map

    def render(self) -> RenderFrame | list[RenderFrame] | None:
        pass

    def _get_used_tokens_history(self):
        return tuple([
            self.__reversed_map[symb] for symb in self.__erpn_stack.tokenized_stack
        ])

    # ToDo(Developer): Чи варто додати ще щось у маску?
    def _get_obs(self) -> np.ndarray:
        # np.zeros(y, x) -> firstly iterates on y, than - on x
        observation_matrix = np.zeros((self.__max_steps_allowed, self.__actions_num), dtype=np.float32)

        if self.__erpn_stack.tokenized_stack:
            token_history = self._get_used_tokens_history()
            for step_index, action_idx in enumerate(token_history, start=0):
                observation_matrix[step_index, action_idx] = 1.0

        flat_matrix = observation_matrix.flatten()
        # ToDo(Developer): scaled values here
        scaled_step = self.__current_step/self.__max_steps_allowed
        scaled_v_len = self.__erpn_stack.virtual_len/self.__max_steps_allowed
        scaled_consts = (self.__constants_allowed - self.__erpn_stack.consts_used) / self.__constants_allowed
        scaled_depth = (self.__max_stack_depth - self.calculate_stack_depth()) / self.__max_stack_depth

        extra_scalars = np.array([
            scaled_step,
            scaled_v_len,
            scaled_consts,
            scaled_depth
        ], dtype=np.float32)
        obs_res = np.append(flat_matrix, extra_scalars).astype(np.float32)

        # self.__erpn_stack.co

        return obs_res.astype(np.float32)

    # ToDo(Developer): Тут ін'єкція b
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)

        # self.__best_expr_container.empty()
        self.__erpn_stack.discard()

        self.__prev_max_reward = 0.0
        self.__current_step = 0

        # ========================================================
        # РЕАЛІЗАЦІЯ ПУНКТУ 3: ПРЕФІКСНА ІН'ЄКЦІЯ ТОКЕНА 'b'
        # ========================================================
        # Налаштовуємо базову ймовірність ін'єкції (наприклад, 60% епізодів)
        inject_probability = 0.60

        # Перевіряємо, чи передали нам явну команду через розширені опції reset
        explicit_inject = options is not None and options.get('inject_b', False)

        # Використовуємо вбудований у Gymnasium генератор self.np_random
        # Це критично для збереження детермінізму, якщо було встановлено seed!
        if explicit_inject or (self.np_random.random() < inject_probability):

            # Шукаємо потрібний об'єкт StackSymbol для токена 'b' всередині action_map
            b_symbol = None
            for symbol in self.__action_map.values():
                if symbol.value == 'b':
                    b_symbol = symbol
                    break

            # Якщо символ успішно знайдено у списку доступних токенів
            if b_symbol is not None:
                # Примусово закидаємо 'b' на стек середовища
                self.__erpn_stack.push(b_symbol)

                # КРИХІТНИЙ НЮАНС: фіксуємо, що 1-й крок (крок №0) уже зроблено за агента.
                # Тепер агент почне свій перший самостійний вибір з кроку 1.
                self.__current_step = 1
        # ========================================================

        self.__validation_batch = self.__dataset.sample(frac=self.__validation_samples_frac)

        return self._get_obs(), options or {}

    def _get_symbol_arity(self, symbol: StackSymbol) -> Optional[int]:
        return self.__erpn_stack.get_symbol_arity(symbol=symbol)

    def action_masks(self) -> np.ndarray:
        bool_mask = np.zeros(self.__actions_num, dtype=np.bool_)
        stack_mask = self.__erpn_stack.get_action_mask()
        if not stack_mask:
            return bool_mask

        for index, mask_flag in stack_mask.items():
            bool_mask[index] = mask_flag
        return bool_mask

    def _loss_function(self, c_values, dataset, target_y, mapping_dict):
        predicted_y = self.__erpn_stack.evaluate_stack_with_consts(
            dataset=dataset, mapping_dict=mapping_dict, const_values=c_values
        )
        return calculate_base_fitness_loss(t_y=target_y, p_y=predicted_y)

    def _optimize_stack_consts(
            self, dataset, mapping_dict, y_key: str = 'D_value',
            minimize_method: str = 'Nelder-Mead', minimize_iters: int = 50
    ):
        const_count = sum(1 for _ in self.__erpn_stack.tokenized_stack if _.type == SymbolTypes.CONST_TYPE)
        target_y = dataset[y_key]

        if const_count > 0:
            initial_guess = np.ones(const_count)
            # Optimizing const values ('BFGS' or 'Nelder-Mead' method can be used)
            opt_res = minimize(
                self._loss_function, initial_guess, args=(dataset, target_y, mapping_dict),
                method=minimize_method, options={'maxiter': minimize_iters}
            )
            best_c = opt_res.x
            min_mse = opt_res.fun
        else:
            # If no consts - just recalc stack and get final MSE
            predicted_y = self.__erpn_stack.evaluate_stack_without_consts(
                dataset, mapping_dict
            )
            min_mse = np.mean((predicted_y - target_y) ** 2)
            best_c = []

        return min_mse, best_c

    def calculate_stack_depth(self):
        return calculate_rpn_expr_depth(
            rpn_sequence=self.__erpn_stack.tokenized_stack,
            allowed_operators=self.__supported_operators
        )

    def calculate_stack_diversity(
            self, expected_vars: Union[list, tuple, set],
            # vars_weight: float = 0.35, variety_weight: float = 0.65
            vars_weight: float = 0.3, variety_weight: float = 0.7
            # vars_weight: float = 0.25, variety_weight: float = 0.75
    ):
        return calculate_rpn_expr_diversity(
            rpn_sequence=self.__erpn_stack.tokenized_stack,
            expected_vars=expected_vars,
            vars_weight=vars_weight, variety_weight=variety_weight
        )

    def calculate_stack_complexity(
            self, weights: Dict[str, int]
    ):
        return calculate_rpn_expr_weighted_complexity(
            rpn_sequence=self.__erpn_stack.tokenized_stack,
            weights=weights
        )

    @staticmethod
    def _calc_total_reward(target_y, predicted_y, complexity, diversity, alpha, beta):
        return calculate_total_reward(
            y_targ=target_y, y_pred=predicted_y,
            complexity=complexity, diversity=diversity,
            alpha=alpha, beta=beta
        )

    def step(self, action: int):
        if not 0 <= action < self.__actions_num:
            reward = float(RPNRewardPenalties.WRONG_ACT_IDX)
            return self._get_obs(), reward, False, False, {}

        chosen_symbol = self.__action_map[action]
        self.__erpn_stack.push(chosen_symbol)
        self.__current_step += 1

        terminated = (chosen_symbol.type == SymbolTypes.TERM_TYPE)
        truncated = (self.__current_step >= self.__max_steps_allowed) and not terminated
        validated = self.__erpn_stack.validate()

        info = {
            "step": self.__current_step,
            "status": "None",
            "expression_raw": self.__erpn_stack.string_repr(),
            "constraint_violated": False
        }

        if terminated:
            if not validated:
                reward = float(RPNRewardPenalties.EXPR_NOT_VALID)
                info.update({
                    "status": "terminated_invalid_expression",
                    "infix": "None"
                })

            else:
                _, best_consts = self._optimize_stack_consts(
                    dataset=self.__validation_batch,
                    mapping_dict=self.__columns_map,
                    y_key='D_value', minimize_iters=150
                )

                rpn_predicted_y = self.__erpn_stack.evaluate_stack_with_consts(
                    dataset=self.__validation_batch,
                    mapping_dict=self.__columns_map,
                    const_values=best_consts
                )

                df_target_y = self.__validation_batch['D_value']
                expected_vars = set(self.__columns_map.keys())

                rpn_complexity = self.calculate_stack_complexity(self.__token_weights)
                rpn_diversity = self.calculate_stack_diversity(expected_vars=expected_vars)
                rpn_depth = self.calculate_stack_depth()

                infix_expr = self.__erpn_stack.to_infix(best_consts)

                if np.size(rpn_predicted_y) == 0 or np.any(np.isnan(rpn_predicted_y)) or np.any(np.isinf(rpn_predicted_y)):
                    reward = float(RPNRewardPenalties.INVALID_PREDICTIONS)
                    info.update({
                        "inappropriate_prediction": True
                    })

                elif np.size(rpn_predicted_y) == 1:
                    reward = -3.0
                    info.update({
                        "inappropriate_prediction": True
                    })

                else:
                    if rpn_depth > self.__max_stack_depth:
                        reward = float(RPNRewardPenalties.INVALID_STACK_DEPTH)
                        info.update({
                            "constraint_violated": True
                        })

                    else:
                        pearson_coef = calculate_pearson_coeff(y_targ=df_target_y, y_pred=rpn_predicted_y)
                        semantic_bucket = f"pc_{round(pearson_coef, 2)}"
                        self.__expression_history_counts.update({
                            semantic_bucket: int(self.__expression_history_counts.get(semantic_bucket, 0) + 1)
                        })

                        # rpn_string_key = self.__erpn_stack.string_repr()
                        # self.__expression_history_counts.update({
                        #     rpn_string_key: int(self.__expression_history_counts.get(rpn_string_key, 0) + 1)
                        # })

                        total_reward = self._calc_total_reward(
                            target_y=df_target_y, predicted_y=rpn_predicted_y,
                            complexity=rpn_complexity, diversity=rpn_diversity,
                            **self.__reward_kwargs
                        )

                        # -----------------------------------------------------
                        # pearson_coef = calculate_pearson_coeff(y_targ=df_target_y, y_pred=rpn_predicted_y)
                        reward = total_reward * pearson_reward_multiplier(
                            pearson_val=pearson_coef,
                            count=self.__expression_history_counts[semantic_bucket],
                            max_steps_k=float(self.__expected_time_steps/1000),
                            steps_k=float(self.__cur_time_steps_num/1000),
                        )
                        # -----------------------------------------------------

                        # Оновлений красивий принт для моніторингу бакетів
                        _ = self.__erpn_stack.string_repr()
                        current_bucket_count = self.__expression_history_counts[semantic_bucket]
                        print(
                            f"{_} (rw: {reward:.4f}) (pc: {pearson_coef:.4f}) | {semantic_bucket}: {current_bucket_count}"
                        )

                        info.update({
                            "inappropriate_prediction": False,
                            "constraint_violated": False,
                            "constants": best_consts,
                            "infix": infix_expr,
                            "complexity": rpn_complexity,
                            "depth": rpn_depth,
                            "diversity": rpn_diversity,
                            "status": "successfully_terminated"
                        })

                        if reward >= self.__container_reward_threshold:
                            successful_expr = RPNExpression(
                                symbols=SymbolSequence(
                                    tuple(self.__erpn_stack.tokenized_stack),
                                    is_valid=self.__erpn_stack.validate(),
                                    seq_length=len(self.__erpn_stack.tokenized_stack)
                                ),

                                infix_repr=self.__erpn_stack.to_infix(),
                                string_repr=self.__erpn_stack.string_repr(),

                                expr_depth=self.calculate_stack_depth(),
                                expr_complexity=self.calculate_stack_complexity(weights=self.__token_weights),
                                expr_diversity=self.calculate_stack_diversity(tuple(self.__columns_map.keys()))
                            )

                            if reward > self.__prev_max_reward:
                                self.__best_expr_container.add(successful_expr)
                                self.__prev_max_reward = reward

        elif truncated:
            reward = float(RPNRewardPenalties.PROCESS_TRUNCATED)
            info.update({
                "status": "truncated_invalid"
            })

        else:
            # reward = -1 * float(self.__token_weights[chosen_symbol.value]/25)
            reward = 0.0
            info.update({
                "status": "in_progress"
            })

        # depth: 4
        # diversity: 0.9666666666666666
        # complexity: 14

        obs = self._get_obs()
        return obs, reward, terminated, truncated, info

#     # # --- TESTS ---
#     # # test_symbols = [StackSymbol(type=SymbolTypes.NUM_TYPE, value=num) for num in range(1, 101)]
#     # # print(f"test_symbols: {test_symbols}")
#     # # print(f"size of test_symbols: {asizeof.asizeof(test_symbols)} bytes")
#     # # print(f"doubled size: {asizeof.asizeof(test_symbols) * 2 / 1024} KB")
