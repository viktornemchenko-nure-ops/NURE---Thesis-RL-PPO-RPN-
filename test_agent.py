#!/usr/bin/env python310
# -*- coding: utf-8 -*-

import os
import pandas as pd
import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

from classes.rpn_environment import RPNMaskableEnv
from classes.rpn_classes import RPNExprContainer
from classes.symbol_classes import SymbolTypes

# 1. Відтворюємо конфігурацію токенів та середовища (env_kwargs)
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
    'a': 1, 'b': 1, 'c': 1, '+': 1, '-': 1, '*': 2, '^ 2': 3, 'C': 3, '=': 0
}

expr_cont = RPNExprContainer(max_capacity=10)
env_kwargs = {
    'supported_operators': supported_array_operations,
    'supported_tokens': available_tokens,
    'tokens_weight': token_weights_dict,
    'reward_kwargs': {'alpha': 0.001808414856020707, 'beta': 0.1},
    'dataset': df,
    'dataset_cols_map': columns_map,
    'best_expr_container': expr_cont,
    'validation_batch_size': 1.0,
    # 'max_steps': 12,
    'max_steps': 10,
    'constants_limit': 1,
    # 'max_stack_depth': 6,
    'max_stack_depth': 5,
    'container_reward_threshold': 0.89
}


def make_env():
    return RPNMaskableEnv(**env_kwargs)


# 2. Ініціалізуємо базове середовище
raw_env = DummyVecEnv([make_env])

# 3. ЗАВАНТАЖЕННЯ СТАНУ НОРМАЛІЗАЦІЇ
# Відновлюємо статистику середовища і вимикаємо режим оновлення статистики (training=False)
vec_env_path = "vec_normalize_env.pkl"
if os.path.exists(vec_env_path):
    vec_env = VecNormalize.load(vec_env_path, raw_env)
    vec_env.training = False
    vec_env.norm_reward = False
    print("[Успіх] Стан нормалізації середовища завантажено.")
else:
    vec_env = raw_env
    print("[Попередження] Файл нормалізації не знайдено, використовується чисте середовище.")

# 4. ЗАВАНТАЖЕННЯ НАВЧЕНОЇ МОДЕЛІ PPO
model_path = "final_rpn_symbolic_model"
model = MaskablePPO.load(model_path, env=vec_env)
print(f"[Успіх] Ваги нейромережі завантажено з {model_path}.zip\n")

# =========================================================================
# 5. ЗАПУСК ТЕСТОВИХ ЕПІЗОДІВ (ІНФЕРЕНС)
# =========================================================================
NUM_TEST_EPISODES = 10
print(f"--- ЗАПУСК ТЕСТУВАННЯ АГЕНТА ({NUM_TEST_EPISODES} епізодів) ---")

for episode in range(1, NUM_TEST_EPISODES + 1):
    obs = vec_env.reset()
    done = False
    step_num = 0
    latest_infos = {}  # Тут зберігатимемо info з останнього кроку

    print(f"\n🎬 Епізод №{episode}:")

    while not done:
        # Отримуємо валідні маски дій
        action_masks = vec_env.env_method("action_masks")[0]

        # Прогнозуємо дію
        action, _ = model.predict(obs, action_masks=action_masks, deterministic=True)

        # ПРАВИЛЬНЕ РОЗПАКУВАННЯ (SB3 VecEnv повертає 4 значення)
        obs, rewards, dones, infos = vec_env.step(action)

        # Зберігаємо info поточного кроку (для першого середовища у векторі)
        latest_infos = infos[0]

        # У VecEnv terminations та truncations вже об'єднані в один масив dones
        done = dones[0]
        step_num += 1

    # Виводимо результати, які ми зберегли прямо з циклу
    # (SB3 автоматично додає фінальні дані в інфо перед тим, як скинути середовище)
    infix_repr = latest_infos.get("infix", "None")
    rpn_repr = latest_infos.get("expression_raw", "None")
    constants = latest_infos.get("constants", [])

    print(f"  └ Кроків зролено: {step_num}")
    print(f"  └ Згенерована ОПН: {rpn_repr}")
    print(f"  └ Інфіксна форма:  D = {infix_repr}")
    print(f"  └ Знайдені константи C: {constants}")

print("\nТестування завершено успішно!")
