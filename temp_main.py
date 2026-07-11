#!/usr/bin/env python310
# -*- coding: utf-8 -*-

import os
from classes.sb3_classes import CustomRankRewardCallback
from classes.rpn_environment import RPNMaskableEnv
from classes.rpn_classes import RPNExprContainer
from classes.symbol_classes import SymbolTypes

from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import MaskablePPO
import pandas as pd
import numpy as np


script_folder = os.path.normpath(os.getcwd())
dataset_dir = os.path.join(script_folder, 'dataset')
dataset_file = 'rl_ppo_symb_regression_dataset.csv'
dataset_path = os.path.join(dataset_dir, dataset_file)

df = pd.read_csv(dataset_path)
columns_map = {col_name.split('_')[-1]: col_name for col_name in df.columns.to_list()[:-1]}

supported_array_operations = {
    '+': lambda x1, x2: np.add(x1, x2),
    '-': lambda x1, x2: np.subtract(x1, x2),
    '*': lambda x1, x2: np.multiply(x1, x2),
    '^ 2': lambda x: np.square(x)
}
available_tokens = {
    'a': SymbolTypes.VAR_TYPE, 'b': SymbolTypes.VAR_TYPE, 'c': SymbolTypes.VAR_TYPE,
    '+': SymbolTypes.SYMB_TYPE, '-': SymbolTypes.SYMB_TYPE, '*': SymbolTypes.SYMB_TYPE,
    '^ 2': SymbolTypes.SYMB_TYPE, 'C': SymbolTypes.CONST_TYPE, '=': SymbolTypes.TERM_TYPE
}

token_weights_dict = {
    # 1. Базові компоненти (найнижча вага)
    'a': 1,
    'b': 1,
    'c': 1,
    'C': 1,    # Рівняємо константу зі змінними! Вона має бути дешевою.

    # 2. Лінійні оператори (базовий клей)
    '+': 1,
    '-': 1,

    # 3. Нелінійні оператори та масштабування (контроль блоату)
    '*': 2,    # Множення легко створює глибокі дерева, тому дорожче
    '^ 2': 2,  # Знижуємо з 3 до 2, щоб квадрат був вигіднішим, ніж "b * b"

    # 4. Вихід з епізоду
    '=': 0     # Завершення виразу має бути абсолютно безкоштовним
}

expr_cont = RPNExprContainer(max_capacity=100)
env_kwargs = {
    'supported_operators': supported_array_operations,
    'supported_tokens': available_tokens,
    'tokens_weight': token_weights_dict,
    # СТАБІЛІЗАЦІЯ: повертаємо базову beta=0.0525, щоб прибрати фінансову вигоду з хвостів
    # 'reward_kwargs': {'alpha': 0.001808414856020707, 'beta': 0.20689655172413796},
    # 'reward_kwargs': {'alpha': 0.003288852750100489, 'beta': 0.09827586206896553},
    'reward_kwargs': {'alpha': 0.001808414856020707, 'beta': 0.09827586206896553},
    'total_time_steps': 75000,
    'dataset': df,
    'dataset_cols_map': columns_map,
    'best_expr_container': expr_cont,
    'validation_batch_size': 1.0,
    'max_steps': 12,
    'constants_limit': 1,
    'max_stack_depth': 6,
    # СТАБІЛІЗАЦІЯ: повертаємо строгий прохідний поріг для елітних виразів
    'container_reward_threshold': 0.89
}


def make_env():
    return RPNMaskableEnv(**env_kwargs)


# 1. Налаштування векторизованого середовища для 2 паралельних процесів
NUM_ENVS = 2
vec_env = DummyVecEnv([make_env for _ in range(NUM_ENVS)])
vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=False, clip_reward=10.0)

policy_kwargs = dict(
    net_arch=dict(
        pi=[256, 256],
        vf=[512, 256, 256]
    )
)

# 2. Налаштування моделі з трохи більшою ентропією для стимуляції пошуку 'C'
model = MaskablePPO(
    "MlpPolicy",
    vec_env,
    verbose=1,
    learning_rate=2.5e-4,
    n_steps=512,
    batch_size=256,
    gamma=0.995,
    policy_kwargs=policy_kwargs,
    ent_coef=0.08,         # Трохи піднімемо (з 0.06), щоб утримати вікно пошуку відкритим
    n_epochs=4,
    target_kl=0.015
)

# 3. Налаштування колбеку — ЖОРСТКИЙ ВІДБІР
rank_callback = CustomRankRewardCallback(
    min_rank_val=0.20,
    # Знижуємо макс. планку з 1.75 до 0.95, щоб стабілізувати Value Function (critic)
    max_rank_val=0.95,
    reset_history_freq=4096,
    # Адаптивна межа, 0.35 її початкове значення
    initial_excellence_threshold=0.35,
    verbose=1
)

print("Початок навчання агента з ранговим ревордом...")
model.learn(total_timesteps=75000, callback=rank_callback)
print("Навчання завершено!")

print("\n--- Найкращі знайдені вирази ---")
expr_cont.print_stored_expressions()
