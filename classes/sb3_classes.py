#!/usr/bin/env python310
# -*- coding: utf-8 -*-

from stable_baselines3.common.callbacks import BaseCallback
from typing import Union
import numpy as np


# =========================================================================
# 1. КАСТОМНИЙ РАНГОВИЙ КАЛБЕК ІЗ ЗАХИСНИМ СТАТИЧНИМ ЩИТОМ
# =========================================================================

class CustomRankRewardCallback(BaseCallback):
    def __init__(
            self, min_rank_val: Union[float, np.float32, np.float64] = 0.20,  # Фільтр проти бруду з rw: 0.252
            max_rank_val: Union[float, np.float32, np.float64] = 0.95,  # Стабілізований макс
            min_pos_rewards: int = 2,
            reset_history_freq: int = 2048,  # Кожні N кроків буде скидуватися історія виразів
            initial_excellence_threshold: float = 0.35,  # Стартова планка
            ema_alpha: float = 0.2,  # Швидкість підняття планки (0.2 = обережно)
            verbose=0
    ):
        super().__init__(verbose)
        self.__min_reward_rank_val: Union[float, np.float32, np.float64] = min_rank_val
        self.__max_reward_rank_val: Union[float, np.float32, np.float64] = max_rank_val
        self.__positive_rewards_threshold: int = min_pos_rewards or 2
        self.__reset_history_freq: int = reset_history_freq

        # Динамічні змінні
        self.__excellence_threshold = initial_excellence_threshold
        self.__ema_alpha = ema_alpha
        self.__absolute_floor = initial_excellence_threshold  # Нижче цього дна планка не впаде

    @property
    def history_reset_freq(self):
        return self.__reset_history_freq

    @history_reset_freq.setter
    def history_reset_freq(self, value):
        self.__reset_history_freq = value

    @property
    def min_ranked_reward(self):
        return self.__min_reward_rank_val

    @min_ranked_reward.setter
    def min_ranked_reward(self, value):
        self.__min_reward_rank_val = value

    @property
    def max_ranked_reward(self):
        return self.__max_reward_rank_val

    @max_ranked_reward.setter
    def max_ranked_reward(self, value):
        self.__max_reward_rank_val = value

    @property
    def pos_rewards_threshold(self):
        return self.__positive_rewards_threshold

    @pos_rewards_threshold.setter
    def pos_rewards_threshold(self, value):
        self.__positive_rewards_threshold = value

    def _on_step(self) -> bool:
        self.training_env.env_method("set_cur_time_steps", **{'value': self.num_timesteps})

        # Перевіряємо глобальний лічильник кроків моделі
        if self.num_timesteps % self.__reset_history_freq == 0:
            # Магія SB3: викликає метод на всіх активних env-воркерах
            self.training_env.env_method("clear_expression_history")

            if self.verbose > 0:
                print(f"\n[Callback] Історію виразів успішно скинуто на кроці {self.num_timesteps}.")

        return True

    # ToDo(Developer): New on_rollout_end method
    def _on_rollout_end(self) -> None:
        raw_rewards = self.model.rollout_buffer.rewards.copy()
        current_max = np.max(raw_rewards)

        # Перевірка захисного щита за динамічним порогом
        if current_max < self.__excellence_threshold:
            if self.verbose > 0:
                cm = current_max
                et = self.__excellence_threshold
                print(
                    f"\n[RankCallback] Скидання: Макс реворд буфера ({cm:.3f}) нижче планки {et:.3f}"
                )

            # Якщо модель деградувала, ми можемо ДУЖЕ ПЛАВНО опустити планку назад до абсолютного дна
            self.__excellence_threshold = max(
                self.__absolute_floor,
                self.__excellence_threshold - 0.005
            )
            return

        # Якщо планку пройдено — виконуємо ранжування
        pos_indices = np.where(raw_rewards >= self.__min_reward_rank_val)[0]

        if len(pos_indices) > self.__positive_rewards_threshold:
            pos_values = raw_rewards[pos_indices].flatten()

            if (np.max(pos_values) - np.min(pos_values)) < 0.05:
                return

            ranks = np.argsort(np.argsort(pos_values))
            linear_norm = ranks / (np.size(ranks) - 1)
            nonlinear_norm = linear_norm ** 2

            min_rank_val = self.__min_reward_rank_val
            max_rank_val = self.__max_reward_rank_val
            normalized_ranks = min_rank_val + (max_rank_val - min_rank_val) * nonlinear_norm

            for idx, buffer_idx in enumerate(pos_indices):
                self.model.rollout_buffer.rewards[buffer_idx] = normalized_ranks[idx]

            # 🔥 АДАПТИВНИЙ СТРИБОК ПЛАНКИ: Оновлюємо поріг через ЕМА, орієнтуючись на успіх буфера
            # Формула підтягне планку вгору слідом за новим максом
            self.__excellence_threshold = (self.__ema_alpha * current_max) + (
                    (1 - self.__ema_alpha) * self.__excellence_threshold)

            if self.verbose > 0:
                et = self.__excellence_threshold
                print(
                    f"\n[RankCallback] Успіх! Нова динамічна планка елітності: {et:.3f}"
                )
