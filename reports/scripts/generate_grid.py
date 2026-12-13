"""Run the paired PythonGPT generation grid and score it without execution."""

import argparse
import ast
import hashlib
import io
import itertools
import json
import sys
import tokenize
import warnings
from pathlib import Path


PROMPTS = {
    'fibonacci': 'def fibonacci(n):',
    'binary_search': 'def binary_search(arr, target):',
    'is_prime': 'def is_prime(n):',
    'factorial': 'def factorial(n):',
}
TEMPERATURES = (0.3, 0.7, 1.0, 1.3)
TOP_K = (10, 40, 100)
MODELS = {'absolute': 'Absolute', 'rope': 'RoPE'}
SEED = 42
LIMIT = 200


def first_line_layout(continuation):
    """Classify the first nonblank line that is not just a comment."""
    for index, line in enumerate(continuation.split('\n')):
        content = line.lstrip(' \t\f\r')
        if not content or content.startswith('#'):
            continue
        if index == 0:
            return 'inline'
        if line.startswith((' ', '\t')):
            return 'indented'
        return 'unindented'
    return 'empty'


def parse_first_function(text):
    """Only try a prefix at a real top-level boundary, never fix a body."""
    if '\x00' in text:
        return None
    stream = tokenize.generate_tokens(io.StringIO(text).readline)
    depth = 0
    after_header = False
    try:
        for token in stream:
            if token.type == tokenize.INDENT:
                depth += 1
            elif token.type == tokenize.DEDENT:
                depth -= 1
            elif token.type == tokenize.NEWLINE:
                after_header = True
            elif token.type == tokenize.ENDMARKER:
                return None
            elif token.type not in (tokenize.NL, tokenize.COMMENT):
                if after_header and depth == 0 and token.start[1] == 0:
                    prefix = '\n'.join(text.split('\n')[: token.start[0] - 1])
                    return ast.parse(prefix + '\n')
    except (SyntaxError, ValueError, RecursionError, tokenize.TokenError):
        return None
    return None


def local_nodes(body):
    """Exclude nested functions and classes from the requested function."""
    for node in body:
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda),
        ):
            continue
        yield node
        yield from local_nodes(ast.iter_child_nodes(node))


def returns_value(node):
    if not isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom)):
        return False
    value = node.value
    return value is not None and not (
        isinstance(value, ast.Constant)
        and (value.value is None or value.value is Ellipsis)
    )


def assess(text, prompt_id):
    prompt = PROMPTS[prompt_id]
    if not text.startswith(prompt):
        raise ValueError('Decoded prefix does not match the input')
    layout = first_line_layout(text[len(prompt) :])
    result = {
        'layout': layout,
        'indented_body': layout == 'indented',
        'inline_body': layout == 'inline',
        'indentation_error': False,
        'syntax_valid': True,
        'parse_error': None,
        'function_source': 'full',
        'complete_function': False,
        'arguments_read': [],
        'topic_pattern': False,
        'prompt_match': False,
    }
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SyntaxWarning)
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError) as error:
            result['syntax_valid'] = False
            result['indentation_error'] = isinstance(error, IndentationError)
            result['parse_error'] = {
                'type': type(error).__name__,
                'message': getattr(error, 'msg', str(error)),
                'line': getattr(error, 'lineno', None),
                'column': getattr(error, 'offset', None),
            }
            tree = parse_first_function(text)
            result['function_source'] = 'prefix' if tree else 'unavailable'
    if tree is None or not tree.body:
        return result
    function = tree.body[0]
    if not isinstance(function, ast.FunctionDef) or function.name != prompt_id:
        return result
    nodes = list(local_nodes(function.body))
    reads = {
        n.id
        for n in nodes
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    args = {a.arg for a in function.args.args}
    result['arguments_read'] = sorted(reads & args)
    result['complete_function'] = any(map(returns_value, nodes))
    types = {type(node) for node in nodes}
    recursive = any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == prompt_id
        for n in nodes
    )
    iteration = recursive or bool(types & {ast.For, ast.While})
    patterns = {
        'fibonacci': iteration and ast.Add in types,
        'factorial': iteration and ast.Mult in types,
        'is_prime': ast.Mod in types and ast.Compare in types,
        'binary_search': ast.Compare in types
        and any(
            isinstance(n, ast.Subscript)
            and isinstance(n.value, ast.Name)
            and n.value.id == 'arr'
            for n in nodes
        ),
    }
    result['topic_pattern'] = patterns[prompt_id]
    result['prompt_match'] = (
        result['complete_function'] and args <= reads and patterns[prompt_id]
    )
    return result


def fraction(count, total):
    return count / total if total else None


def repetitions(ids):
    result = {}
    for name, items in (
        ('token', ids),
        ('trigram', list(zip(ids, ids[1:], ids[2:]))),
    ):
        total = len(items)
        repeated = total - len(set(items))
        result[f'{name}_count'] = total
        result[f'repeated_{name}_count'] = repeated
        result[f'repeated_{name}_fraction'] = fraction(repeated, total)
    return result


def summarize(rows):
    result = {'total': len(rows)}
    for key in (
        'syntax_valid',
        'indented_body',
        'inline_body',
        'indentation_error',
        'complete_function',
        'prompt_match',
    ):
        result[key] = sum(row[key] for row in rows)
    result['syntax_valid_fraction'] = result['syntax_valid'] / len(rows)
    result['eos'] = sum(r['stop'] == 'eos' for r in rows)
    result['prefix'] = sum(r['function_source'] == 'prefix' for r in rows)
    for name in ('token', 'trigram'):
        count = sum(r[f'{name}_count'] for r in rows)
        repeated = sum(r[f'repeated_{name}_count'] for r in rows)
        result[f'{name}_count'] = count
        result[f'repeated_{name}_count'] = repeated
        result[f'repeated_{name}_fraction'] = fraction(repeated, count)
    return result


def aggregate(rows):
    totals, by_prompt, by_setting = {}, [], []
    for key in MODELS:
        group = [r for r in rows if r['architecture'] == key]
        totals[key] = summarize(group)
        for prompt_id in PROMPTS:
            subset = [r for r in group if r['prompt_id'] == prompt_id]
            by_prompt.append(
                {
                    'architecture': key,
                    'prompt_id': prompt_id,
                    **summarize(subset),
                }
            )
        for temp, k in itertools.product(TEMPERATURES, TOP_K):
            subset = [
                r
                for r in group
                if r['temperature'] == temp and r['top_k'] == k
            ]
            ids = {r['prompt_id'] for r in subset}
            if len(subset) != 4 or ids != set(PROMPTS):
                raise ValueError('Missing or duplicated prompt')
            by_setting.append(
                {
                    'architecture': key,
                    'temperature': temp,
                    'top_k': k,
                    **summarize(subset),
                }
            )
    if len(rows) != 96:
        raise ValueError('Expected 96 generations')
    return {
        'summary_by_architecture': totals,
        'summary_by_prompt': by_prompt,
        'summary_by_setting': by_setting,
    }


def percent(value):
    return '—' if value is None else f'{value:.1%}'.replace('.', ',')


def report(data):
    summary = data['summary_by_architecture']
    lines = [
        '# Генерация Python-кода',
        '',
        'Каждая модель получила одни и те же четыре заголовка функций. '
        'Вход заканчивался двоеточием. Перевод строки и отступ модель '
        'должна была выбрать сама.',
        '',
        *(f'- `{p}`' for p in PROMPTS.values()),
        '',
        'Для каждой пары температуры и top-k сгенерировано по одному '
        'ответу на каждый запрос. Перед каждым ответом seed сбрасывался '
        'в 42. Ограничение составило 200 новых токенов, остановка раньше '
        'лимита происходила при `[EOS]`. Режимы `eval()` и `no_grad()`, '
        'FP32 без autocast. [Все 96 ответов и результаты разбора]'
        '(generation.json).',
        '',
        '## Общие результаты',
        '',
        '| Модель | Разобрано целиком | С отступом | В строке заголовка '
        '| Ошибка отступа | С результатом | По теме | EOS '
        '| Повторы токенов | Повторы троек |',
        '|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for key, row in summary.items():
        lines.append(
            f'| {MODELS[key]} | {row["syntax_valid"]}/{row["total"]} '
            f'({percent(row["syntax_valid_fraction"])}) '
            f'| {row["indented_body"]} | {row["inline_body"]} '
            f'| {row["indentation_error"]} | {row["complete_function"]} '
            f'| {row["prompt_match"]} | {row["eos"]} '
            f'| {percent(row["repeated_token_fraction"])} '
            f'| {percent(row["repeated_trigram_fraction"])} |'
        )
    lines.extend(
        [
            '',
            '## Как читать результаты',
            '',
            '- **Синтаксис.** `ast.parse()` разбирает весь текст вместе '
            'с запросом без исправлений и обрезки. Код не исполнялся. '
            'Успешный разбор не доказывает правильность алгоритма.',
            '- **Отступы.** Для первой непустой строки продолжения без '
            'комментариев отдельно отмечено начало с отступа на новой '
            'строке или после двоеточия. Однострочная функция допустима. '
            'Эта проверка не гарантирует, что последующие отступы верны. '
            'Отдельный столбец учитывает `IndentationError` и `TabError`, '
            'если парсер сообщил о них первыми.',
            '- **Структурная завершённость.** В первой функции ищется '
            '`return` или `yield` со значением, кроме `None` и `...`. '
            'Вложенные функции и классы пропускаются. Если ошибка находится '
            'после функции, возможен отдельный разбор её неизменённого '
            'текста до следующего оператора верхнего уровня. Таких разборов '
            f'у Absolute {summary["absolute"]["prefix"]}, '
            f'у RoPE {summary["rope"]["prefix"]}. Они не увеличивают число '
            'полностью разобранных ответов. Один `return` не гарантирует '
            'завершения всех ветвей, особенно при остановке по лимиту.',
            '- **Соответствие теме.** Для функции с результатом проверяем '
            'чтение всех аргументов и характерные операции. Для `fibonacci` '
            'это сложение, для `factorial` умножение, в обоих случаях вместе '
            'с циклом или рекурсией. Для `is_prime` ищем остаток от деления '
            'и сравнение, для `binary_search` доступ к `arr` по индексу '
            'и сравнение. '
            'Эвристика может пропустить альтернативное решение или засчитать '
            'несвязанные операции. Без разбора функции оба признака равны '
            '`false`.',
            '- **Повторы.** В каждом продолжении считаем повторные вхождения '
            'BPE-токенов и перекрывающихся троек после первого вхождения. '
            'Исключаем запрос и финальный EOS. Складываем числа повторов '
            'и делим на общее число токенов или троек. Повторные отступы '
            'и знаки пунктуации также входят в подсчёт.',
            '',
            '## По функциям',
            '',
            '| Модель | Функция | Разобрано целиком | С отступом '
            '| В строке заголовка | С результатом | По теме |',
            '|:---|:---|---:|---:|---:|---:|---:|',
        ]
    )
    for row in data['summary_by_prompt']:
        lines.append(
            f'| {MODELS[row["architecture"]]} | `{row["prompt_id"]}` '
            f'| {row["syntax_valid"]}/{row["total"]} '
            f'| {row["indented_body"]} | {row["inline_body"]} '
            f'| {row["complete_function"]} | {row["prompt_match"]} |'
        )
    lines.extend(
        [
            '',
            '## По параметрам генерации',
            '',
            'В каждой строке по четыре ответа от каждой модели. Один ответ '
            'меняет долю на 25 процентных пунктов. Одного seed недостаточно '
            'для вывода об устойчивом преимуществе какой-либо настройки.',
            '',
            '| T | Top-k | Синтаксис · Absolute | Синтаксис · RoPE '
            '| По теме · Absolute | По теме · RoPE | Повтор троек · Absolute '
            '| Повтор троек · RoPE |',
            '|---:|---:|---:|---:|---:|---:|---:|---:|',
        ]
    )
    indexed = {
        (r['architecture'], r['temperature'], r['top_k']): r
        for r in data['summary_by_setting']
    }
    for temp, k in itertools.product(TEMPERATURES, TOP_K):
        a = indexed['absolute', temp, k]
        b = indexed['rope', temp, k]
        lines.append(
            f'| {temp} | {k} | {a["syntax_valid"]}/4 | {b["syntax_valid"]}/4 '
            f'| {a["prompt_match"]}/4 | {b["prompt_match"]}/4 '
            f'| {percent(a["repeated_trigram_fraction"])} '
            f'| {percent(b["repeated_trigram_fraction"])} |'
        )
    return '\n'.join(lines) + '\n'


def sample(model, tokenizer, prompt, temp, k, block_size):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(SEED)
    prompt_ids = tokenizer.encode(prompt).ids
    eos_id = tokenizer.token_to_id('[EOS]')
    device = next(model.parameters()).device
    input_ids = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    input_ids = input_ids.unsqueeze(0)
    with torch.no_grad():
        for _ in range(LIMIT):
            input_context = input_ids[:, -block_size:]
            logits = model(input_context)[:, -1, :]
            new_logits = logits / temp
            value, _ = torch.topk(new_logits, k=k)
            threshold = value[:, -1:]
            new_logits = new_logits.masked_fill(
                new_logits < threshold, float('-inf')
            )
            probs = F.softmax(new_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            if next_token.item() == eos_id:
                break
    ids = input_ids.squeeze(0).tolist()
    generated = ids[len(prompt_ids) :]
    ended = generated[-1] == eos_id
    return {
        'text': tokenizer.decode(ids),
        'new_token_ids': generated,
        'generated_tokens': len(generated),
        'stop': 'eos' if ended else 'limit',
        **repetitions(generated[:-1] if ended else generated),
    }


def main(root):
    import torch
    import yaml
    from tokenizers import Tokenizer

    sys.path.insert(0, str(root / 'src'))
    from model import LanguageModel

    config = yaml.safe_load((root / 'config.yaml').read_text(encoding='utf-8'))
    if not torch.cuda.is_available():
        raise RuntimeError('Expected CUDA for both experiments')
    expected = dict(
        seed=SEED,
        batches=10000,
        max_new_tokens=LIMIT,
        use_sdpa=True,
        tie_weights=False,
    )
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError('Unexpected experiment configuration')
    path = root / 'data' / 'tokenizer.json'
    tokenizer = Tokenizer.from_file(str(path))
    if tokenizer.token_to_id('[EOS]') is None:
        raise ValueError('Missing EOS')
    if tokenizer.get_vocab_size() != config['vocab_size']:
        raise ValueError('Tokenizer vocabulary mismatch')
    design = {
        'seed_per_generation': SEED,
        'prompts': PROMPTS,
        'temperatures': TEMPERATURES,
        'top_k': TOP_K,
        'max_new_tokens': LIMIT,
        'device': torch.cuda.get_device_name(),
        'dtype': 'float32',
        'torch': torch.__version__,
        'python': sys.version.split()[0],
        'tokenizer_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'eos_id': tokenizer.token_to_id('[EOS]'),
        'checkpoints': {},
    }
    rows = []
    for architecture in MODELS:
        path = root / 'data' / f'checkpoint_{architecture}.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['step'] != config['batches']:
            raise ValueError(f'Unexpected step in {path.name}')
        use_rope = architecture == 'rope'
        for key, value in {**expected, 'use_rope': use_rope}.items():
            saved = checkpoint.get('config', {})
            if key in saved and saved[key] != value:
                raise ValueError(f'{path.name} has unexpected {key}')
        design['checkpoints'][architecture] = {
            'name': path.name,
            'step': checkpoint['step'],
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        model = LanguageModel(
            config['vocab_size'],
            config['embedding_dim'],
            config['block_size'],
            config['num_heads'],
            config['num_layers'],
            use_sdpa=True,
            tie_weights=False,
            use_rope=use_rope,
            rope_theta=config['rope_theta'],
        )
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        del checkpoint
        model.to('cuda').eval()
        for name, prompt in PROMPTS.items():
            for temp, k in itertools.product(TEMPERATURES, TOP_K):
                output = sample(
                    model, tokenizer, prompt, temp, k, config['block_size']
                )
                rows.append(
                    {
                        'architecture': architecture,
                        'prompt_id': name,
                        'prompt': prompt,
                        'temperature': temp,
                        'top_k': k,
                        'seed': SEED,
                        **output,
                        **assess(output['text'], name),
                    }
                )
            print(f'{len(rows)}/96 {architecture} {name}', flush=True)
        del model
    data = {'design': design, **aggregate(rows), 'runs': rows}
    reports = root / 'reports'
    reports.mkdir(exist_ok=True)
    (reports / 'generation.json').write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    (reports / 'generation_comparison.md').write_text(
        report(data), encoding='utf-8', newline='\n'
    )
    print(json.dumps(data['summary_by_architecture'], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    main(parser.parse_args().project.resolve())
