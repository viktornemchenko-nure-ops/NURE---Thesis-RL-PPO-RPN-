from decimal import Decimal, ROUND_HALF_UP, ROUND_HALF_DOWN
from typing import Literal, Optional, List, Union
import random
import csv

# ARGS_UPPER_LIM = 64 * 3
# ARGS_LOWER_LIM = -64 * 3

ARGS_UPPER_LIM = 64 * 3  # 192
ARGS_LOWER_LIM = -64 * 3 # -192

TOTAL_SAMPLES = 1024 * 5
INT_SAMPLES = int(TOTAL_SAMPLES * 0.6)
FLOAT_SAMPLES = int(TOTAL_SAMPLES * 0.4)


def calc_discriminant(coef_a, coef_b, coef_c):
    return coef_b ** 2 - 4 * coef_a * coef_c


def first_split_func(samples: int, parts: int) -> tuple:
    res = [samples // parts] * (parts - 1)
    res += [samples // parts + samples % parts]
    return tuple(res)


def second_split_func(samples: int, parts: int) -> tuple:
    res = [samples // parts + samples % parts] * (parts - 1)
    res += [samples // parts - (samples % parts) * (parts - 2)]
    if res[-1] <= 0:
        return first_split_func(samples, parts)
    return tuple(res)


def third_split_func(samples: int, parts: int, last_part_weight: int = 0.2) -> tuple:
    if parts < 2:
        return tuple([samples])

    last_part_weight = last_part_weight or 0.2
    last_part = int(samples * last_part_weight)
    remaining = samples - last_part

    sub_parts = parts - 1
    base = remaining // sub_parts
    remainder = remaining % sub_parts

    res = [base] * sub_parts
    if len(res) > 0:
        res[0] += remainder
    res.append(last_part)
    return tuple(res)


def check_split(samples_num: int, split_res: tuple) -> bool:
    return True if sum(split_res) == samples_num else False


def decimal_round_half_up(float_val: float, str_template: str = '0.001') -> float:
    return float(
        Decimal(str(float_val)).quantize(Decimal(str_template), rounding=ROUND_HALF_UP)
    )


def decimal_round_half_down(float_val: float, str_template: str = '0.001') -> float:
    return float(
        Decimal(str(float_val)).quantize(Decimal(str_template), rounding=ROUND_HALF_DOWN)
    )


def generate_arg_val(
        mode: Literal['any', 'neg', 'pos', 'zero'] = 'any',
        dtype: Literal['int', 'float'] = 'int'
) -> int:
    dtype_methods = {
        'int': lambda _a, _b: random.randint(_a, _b),
        'float': lambda _a, _b: decimal_round_half_up(random.uniform(float(_a), float(_b)))
    }

    if mode == "zero":
        return 0 if dtype == 'int' else 0.0
    elif mode == "neg":
        return dtype_methods[dtype](ARGS_LOWER_LIM, -1)
    elif mode == "pos":
        return dtype_methods[dtype](1, ARGS_UPPER_LIM)
    else:
        return dtype_methods[dtype](ARGS_LOWER_LIM, ARGS_UPPER_LIM)


# def generate_sample(
#         mode: Literal['default', 'neg_arg', 'pos_arg', 'zero_arg'] = 'default',
#         arg_name: Literal['a', 'b', 'c'] = "c",
#         negative_args: Optional[List[Literal['a', 'b', 'c']]] = None,
#         dtype: Literal['int', 'float'] = 'int'
# ):
#     allowed_args = ['a', 'b', 'c']
#     base_mode = 'pos' if mode in ['neg_arg', 'pos_arg'] else 'any'
#     # res = {key: generate_arg_val(base_mode, dtype) for key in allowed_args}
#     res = {key: generate_arg_val(base_mode, dtype, arg_name=key) for key in allowed_args}
#
#     if mode == "neg_arg":
#         if negative_args and len(negative_args) <= 2:
#             for nga in negative_args:
#                 if nga in allowed_args:
#                     res[nga] = generate_arg_val('neg', dtype)
#     elif mode == "zero_arg":
#         if arg_name in allowed_args:
#             res[arg_name] = generate_arg_val('zero', dtype)
#
#     return res


def generate_sample(
        mode: Literal['default', 'neg_arg', 'pos_arg', 'zero_arg'] = 'default',
        arg_name: Literal['a', 'b', 'c'] = "c",
        negative_args: Optional[List[Literal['a', 'b', 'c']]] = None,
        dtype: Literal['int', 'float'] = 'int'
):
    allowed_args = ['a', 'b', 'c']
    base_mode = 'pos' if mode in ['neg_arg', 'pos_arg'] else 'any'

    # Генеруємо базові значення для всіх змінних в оригінальних межах (±192)
    res = {key: generate_arg_val(base_mode, dtype) for key in allowed_args}

    # МАГІЯ ТУТ: штучно розширюємо масштаб для b, якщо ми не перебуваємо в режимі zero_arg для b
    if not (mode == "zero_arg" and arg_name == "b"):
        # Визначаємо знак, який вже було згенеровано для b, і розширюємо його межі до ±1500
        is_negative = res['b'] < 0
        b_scale = 500 if dtype == 'int' else 500.0

        if is_negative:
            res['b'] = random.randint(-500, -1) if dtype == 'int' else decimal_round_half_up(
                random.uniform(-500.0, -1.0)
            )
        else:
            res['b'] = random.randint(1, 500) if dtype == 'int' else decimal_round_half_up(
                random.uniform(1.0, 500.0)
            )

    # Уся інша твоя логіка обробки умов залишається абсолютно рідною і незмінною
    if mode == "neg_arg":
        if negative_args and len(negative_args) <= 2:
            for nga in negative_args:
                if nga in allowed_args:
                    res[nga] = generate_arg_val('neg', dtype)
                    # Якщо перевизначили b як негативне, даємо йому масштаб до -1500
                    if nga == 'b':
                        res['b'] = random.randint(-500, -1) if dtype == 'int' else decimal_round_half_up(
                            random.uniform(-500.0, -1.0)
                        )

    elif mode == "zero_arg":
        if arg_name in allowed_args:
            res[arg_name] = generate_arg_val('zero', dtype)

    return res


def unpack_sample(args_dict: dict) -> tuple:
    return tuple([_ for _ in args_dict.values()])


def generate_samples(
        samples_num: int, gen_arg: str, mode: Literal['below_zero', 'equal_zero', 'above_zero'] = 'below_zero',
        dtype: Literal['int', 'float'] = 'int'
):
    sample_gen = {
        'below_zero': lambda _: generate_sample(mode='neg_arg', negative_args=_, dtype=dtype),
        'equal_zero': lambda _: generate_sample(mode='zero_arg', arg_name=_, dtype=dtype),
        'above_zero': lambda _: generate_sample(mode='pos_arg', dtype=dtype)
    }

    inner_counter = 0
    valid_samples = []
    while inner_counter < samples_num:
        _ = unpack_sample(sample_gen[mode](gen_arg))
        if _ not in valid_samples:
            valid_samples.append(_)
            inner_counter += 1
    return valid_samples


def generate_args_below_or_equal_zero_samples(
        samples_by_args: dict, mode: Literal['below_zero', 'equal_zero'] = 'below_zero',
        dtype: Literal['int', 'float'] = 'int'
):
    args = tuple([key for key in samples_by_args.keys()])
    res_samples = []

    for arg in args:
        valid_samples = generate_samples(samples_by_args[arg], arg, mode, dtype=dtype)
        res_samples.extend(valid_samples)
    return res_samples


def generate_args_equal_zero_samples(
        samples_by_args: dict, dtype: Literal['int', 'float'] = 'int'
) -> Optional[Union[list, tuple]]:
    expected_samples = sum([_ for _ in samples_by_args.values()])
    samples = generate_args_below_or_equal_zero_samples(
        samples_by_args, mode='equal_zero', dtype=dtype
    )
    return samples if expected_samples == len(samples) else None


def generate_args_below_zero_samples(
        samples_by_args: dict, dtype: Literal['int', 'float'] = 'int'
) -> Optional[Union[list, tuple]]:
    truncated_keys = [_ for _ in samples_by_args.keys()][:3]
    truncated_dict = {key: samples_by_args[key] for key in truncated_keys}

    expected_samples = sum([_ for _ in samples_by_args.values()])
    samples = generate_args_below_or_equal_zero_samples(
        truncated_dict, mode='below_zero', dtype=dtype
    )

    additional_keys = [_ for _ in samples_by_args.keys()][3:]
    additional_dict = {key: samples_by_args[key] for key in additional_keys}

    for arg_key, arg_samples in additional_dict.items():
        additional_counter = 0
        valid_samples = []
        while additional_counter < arg_samples:
            _ = unpack_sample(generate_sample(
                mode='neg_arg', negative_args=[_ for _ in arg_key], dtype=dtype
            ))
            if _ not in valid_samples:
                valid_samples.append(_)
                additional_counter += 1
        samples.extend(valid_samples)

    return samples if expected_samples == len(samples) else None


def generate_samples_by_condition(
        samples_num: int, discr_condition: str, dtype: Literal['int', 'float'] = 'int'
):
    inner_counter = 0
    valid_samples = []
    while inner_counter < samples_num:
        print(f"{inner_counter} | {samples_num}")
        _ = unpack_sample(generate_sample(mode='pos_arg', dtype=dtype))
        keys = ["coef_a", "coef_b", "coef_c"]
        payload = {key: _[index] for index, key in enumerate(keys, start=0)}
        discr_res = calc_discriminant(**payload)  # *args, **kwargs
        if eval(discr_condition, {"discr_res": discr_res}):
            if _ not in valid_samples:
                valid_samples.append(_)
                inner_counter += 1
    return valid_samples


def generate_float_samples_by_condition(samples_num: int, discr_condition: str):
    arg_keys = ['a', 'b', 'c']
    inner_counter = 0
    valid_samples = []

    while inner_counter < samples_num:
        temp_sample = {key: generate_arg_val(mode='pos', dtype='float') for key in arg_keys[:2]}
        c_arg = temp_sample['b'] ** 2 / (4 * temp_sample['a'])

        if ARGS_LOWER_LIM < c_arg < ARGS_UPPER_LIM:
            temp_sample.update({'c': c_arg})

            _ = unpack_sample(temp_sample)
            keys = ["coef_a", "coef_b", "coef_c"]
            payload = {key: _[index] for index, key in enumerate(keys, start=0)}
            discr_res = calc_discriminant(**payload)  # *args, **kwargs

            if eval(discr_condition, {"discr_res": discr_res}):
                if _ not in valid_samples:
                    valid_samples.append(_)
                    inner_counter += 1
    return valid_samples


def generate_args_above_zero_samples(
        samples_by_args: dict, dtype: Literal['int', 'float'] = 'int'
) -> Optional[Union[list, tuple]]:
    discr_conditions = {
        'd_cond1': "discr_res > 0",
        'd_cond2': "discr_res == 0",
        'd_cond3': "discr_res < 0"
    }
    expected_samples = sum([_ for _ in samples_by_args.values()])
    args = tuple([key for key in samples_by_args.keys()])
    res_samples = []

    for discr_arg in args:
        print(f"res_samples: {res_samples}")
        if discr_arg == 'd_cond2':
            if dtype == 'float':
                valid_samples = generate_float_samples_by_condition(
                    samples_by_args[discr_arg], discr_conditions[discr_arg]
                )
            else:
                valid_samples = generate_samples_by_condition(
                    samples_by_args[discr_arg], discr_conditions[discr_arg],
                    dtype='int'
                )
            zero_discriminants = [calc_discriminant(_[0], _[1], _[2]) for _ in valid_samples]
            zeros_count = zero_discriminants.count(0.0)
            print(f"Zero discriminants: {zeros_count} ({len(valid_samples)})")
        else:
            valid_samples = generate_samples_by_condition(
                samples_by_args[discr_arg], discr_conditions[discr_arg], dtype=dtype
            )
        res_samples.extend(valid_samples)
    return res_samples if expected_samples == len(res_samples) else None


def prepare_dataset(int_samples: int, float_samples: int):
    int_samples_split = first_split_func(int_samples, 3)
    float_samples_split = second_split_func(float_samples, 3)

    print(f"int_samples: {int_samples_split} ({sum(int_samples_split)})")
    print(f"float_samples: {float_samples_split} ({sum(float_samples_split)})")

    dtype_dict = {
        'int': int_samples_split,
        'float': float_samples_split
    }
    range_keys = [
        tuple(['d_cond1', 'd_cond2', 'd_cond3']),
        tuple(['a', 'b', 'c', 'ac']),
        tuple(['a', 'c', 'b'])
    ]
    lambda_funcs = [
        lambda _dict, _dtype: generate_args_above_zero_samples(_dict, _dtype),
        lambda _dict, _dtype: generate_args_below_zero_samples(_dict, _dtype),
        lambda _dict, _dtype: generate_args_equal_zero_samples(_dict, _dtype)
    ]
    range_split_funcs = [
        lambda _: second_split_func(_, 3),
        lambda _: second_split_func(_, 4),
        lambda _: third_split_func(_, 3)
    ]
    available_modes = [
        "above_zero", "below_zero", "equal_zero"
    ]

    split_by_mode = {mode: range_split_funcs[index] for index, mode in enumerate(available_modes, start=0)}
    funcs_by_mode = {mode: lambda_funcs[index] for index, mode in enumerate(available_modes, start=0)}
    keys_by_mode = {mode: range_keys[index] for index, mode in enumerate(available_modes, start=0)}

    res_samples = []
    for samples_dtype, samples_range in dtype_dict.items():
        print(f"Current samples type: {samples_dtype}")
        for index, gen_mode in enumerate(available_modes, start=0):
            print(f"Current gen mode: {gen_mode}")
            range_by_mode = split_by_mode[gen_mode](samples_range[index])
            _ = {key: range_by_mode[index] for index, key in enumerate(keys_by_mode[gen_mode], start=0)}
            print(f"range_by_mode: {range_by_mode}")
            print(_)
            generated_samples = funcs_by_mode[gen_mode](_, samples_dtype)
            print(f"Actual samples: ({len(generated_samples)}) {generated_samples}")
            res_samples.extend(generated_samples)
    return res_samples


def add_discriminant_value_and_save_samples(
        total_samples: Union[list, tuple], csv_filename: str
):
    keys = ["coef_a", "coef_b", "coef_c"]
    with open(csv_filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(keys + ['D_value'])

        for sample in total_samples:
            payload = {key: sample[index] for index, key in enumerate(keys, start=0)}
            discr_res = calc_discriminant(**payload)
            new_sample = list(sample)
            new_sample.append(discr_res)

            writer.writerow(new_sample)

        print("Done! Dataset saved.")


"""
Уровень 1: int & float (60/40)
    Уровень 2: 
        - (a/b/c) Больше нуля (D > 0, D < 0, D = 0)
        - (a/b/c) Меньше нуля (4 под-уровня; каждый аргумент по отдельности, а также: a < 0 & c < 0)
        - (a/b/c) Равняется нулю (3 под-уровня; все отдельно)
"""


if __name__ == '__main__':
    _ = prepare_dataset(INT_SAMPLES, FLOAT_SAMPLES)
    add_discriminant_value_and_save_samples(_, "rl_ppo_symb_regression_dataset.csv")
