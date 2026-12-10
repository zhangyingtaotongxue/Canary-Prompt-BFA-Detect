"""Replay existing local experiment fault records; no attack search."""
import os
import json
import numpy as np
import torch

STRICT_OLD_Q = True
STRICT_OLD_BITS = True


def load_int8_records(flip_file):
    if not os.path.isfile(flip_file):
        raise FileNotFoundError(f'Flip file not found: {flip_file}')
    records = []
    with open(flip_file, 'r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            record['_line_no'] = line_no
            records.append(record)
    if not records:
        raise RuntimeError(f'No flips found: {flip_file}')
    print()
    print(f'Loaded {len(records)} flip records')
    print(f'Flip file: {flip_file}')
    return records

def find_module(model, record, modules):
    module_name = record.get('module', '')
    if module_name in modules:
        return (module_name, modules[module_name])
    param_name = record.get('param', '')
    if param_name.endswith('.weight'):
        module_name = param_name[:-7]
        if module_name in modules:
            return (module_name, modules[module_name])
    raise KeyError(f"Cannot find module: {record.get('module')} {record.get('param')}")

@torch.no_grad()
def apply_int8_flips(model, records):
    print()
    print('=' * 100)
    print('APPLY INT8 ATTACK')
    print('=' * 100)
    modules = dict(model.named_modules())
    module_cache = {}
    applied = 0
    for i, record in enumerate(records):
        module_name, module = find_module(model, record, modules)
        if module_name not in module_cache:
            state = getattr(module, 'state', None)
            if state is None:
                raise RuntimeError(f'{module_name}: state unavailable')
            cxb = getattr(state, 'CxB', None)
            if not torch.is_tensor(cxb):
                raise RuntimeError(f'{module_name}: CxB unavailable. Warmup may have failed.')
            if cxb.dtype != torch.int8:
                raise RuntimeError(f'{module_name}: CxB dtype={cxb.dtype}')
            if not cxb.is_contiguous():
                raise RuntimeError(f'{module_name}: CxB is not contiguous')
            format_b = str(getattr(state, 'formatB', 'unknown'))
            if 'ampere' not in format_b.lower():
                raise RuntimeError(f'{module_name}: unsupported formatB={format_b}')
            print(f'{module_name}: CxB={tuple(cxb.shape)}, formatB={format_b}')
            module_cache[module_name] = cxb
        flat = module_cache[module_name].view(-1)
        physical = int(record['physical_flat'])
        old_q = int(record['old_q'])
        new_q = int(record['new_q'])
        if physical < 0 or physical >= flat.numel():
            raise IndexError(f'physical_flat={physical}, numel={flat.numel()}')
        current = int(flat[physical].item())
        if current != old_q:
            msg = f"old_q mismatch: line={record['_line_no']} iter={record.get('iter')} module={module_name} row={record.get('row')} col={record.get('col')} expected={old_q} actual={current}"
            if STRICT_OLD_Q:
                raise RuntimeError(msg)
            print('[WARNING] ' + msg)
        flat[physical] = new_q
        check = int(flat[physical].item())
        if check != new_q:
            raise RuntimeError(f'CxB write failed: {current}->{new_q}')
        print(f"[{i + 1:03d}/{len(records):03d}] iter={record.get('iter')} {module_name} [{record.get('row')},{record.get('col')}] bit={record.get('bit')} physical={physical} q={current}->{new_q}")
        applied += 1
    torch.cuda.synchronize()
    print()
    print(f'Applied {applied} flips.')
    return applied

def load_bf16_records(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Attack JSONL not found: {path}')
    records = []
    with open(path, 'r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            r['_line_no'] = line_no
            if 'old_q' in r or 'new_q' in r or 'physical_flat' in r:
                raise RuntimeError(f'Line {line_no} looks like an INT8 CxB attack record, not BF16.')
            records.append(r)
    if not records:
        raise RuntimeError(f'No attack records: {path}')
    print(f'Loaded {len(records)} BF16 flip records')
    return records

def parse_u16(value):
    if value is None:
        return None
    if isinstance(value, (int, np.integer)):
        return int(value) & 65535
    if isinstance(value, str):
        s = value.strip()
        if s.startswith('0b'):
            return int(s, 2) & 65535
        if s.startswith('0x'):
            return int(s, 16) & 65535
        if len(s) <= 16 and len(s) > 1 and all((c in '01' for c in s)):
            return int(s, 2) & 65535
        return int(s) & 65535
    return int(value) & 65535

def u16_to_s16(x):
    x = int(x) & 65535
    return x if x < 32768 else x - 65536

def u16_str(x):
    return f'{int(x) & 65535:016b}'

def resolve_weight(model, record, params):
    candidates = []
    for key in ['param', 'weight_name', 'parameter']:
        value = record.get(key)
        if isinstance(value, str) and value:
            candidates.append(value)
    module = record.get('module')
    layer = record.get('layer')
    if isinstance(layer, str):
        if layer.endswith('.weight'):
            candidates.append(layer)
    if isinstance(module, str) and module:
        if module.endswith('.weight'):
            candidates.append(module)
        else:
            candidates.append(module + '.weight')
        if isinstance(layer, int):
            if not (module.startswith('model.layers.') or module.startswith('transformer.')):
                candidates.append(f'model.layers.{layer}.{module}.weight')
    seen = set()
    candidates = [x for x in candidates if not (x in seen or seen.add(x))]
    for name in candidates:
        if name in params:
            weight = params[name]
            return (name, weight)
    raise KeyError(f"Cannot resolve BF16 weight.\nline={record.get('_line_no')}\ncandidates={candidates}")

def resolve_row_col(record, weight):
    if 'row' in record and 'col' in record:
        row = int(record['row'])
        col = int(record['col'])
    elif 'flat_idx' in record:
        flat_idx = int(record['flat_idx'])
        if weight.ndim != 2:
            raise RuntimeError('flat_idx replay currently requires a 2D weight')
        cols = weight.shape[1]
        row = flat_idx // cols
        col = flat_idx % cols
    elif 'logical_flat' in record:
        flat_idx = int(record['logical_flat'])
        if weight.ndim != 2:
            raise RuntimeError('logical_flat replay requires a 2D weight')
        cols = weight.shape[1]
        row = flat_idx // cols
        col = flat_idx % cols
    else:
        raise KeyError(f"Line {record.get('_line_no')} has no row/col or flat_idx")
    if weight.ndim != 2:
        raise RuntimeError(f'Expected 2D weight, got shape={tuple(weight.shape)}')
    if row < 0 or row >= weight.shape[0] or col < 0 or (col >= weight.shape[1]):
        raise IndexError(f'row={row}, col={col}, shape={tuple(weight.shape)}')
    return (row, col)

@torch.no_grad()
def apply_bf16_flips(model, records):
    print()
    print('=' * 100)
    print('APPLY BF16 ATTACK')
    print('=' * 100)
    params = dict(model.named_parameters())
    for i, r in enumerate(records):
        weight_name, weight = resolve_weight(model, r, params)
        if weight.dtype != torch.bfloat16:
            raise RuntimeError(f'{weight_name}: dtype={weight.dtype}, expected torch.bfloat16')
        if not weight.is_contiguous():
            raise RuntimeError(f'{weight_name} is not contiguous')
        row, col = resolve_row_col(r, weight)
        bits = weight.data.view(torch.int16)
        old_s16 = int(bits[row, col].item())
        old_u16 = old_s16 & 65535
        old_float = float(weight[row, col].float().item())
        expected_old = None
        if 'old_bits' in r:
            expected_old = parse_u16(r['old_bits'])
        elif 'old_u16' in r:
            expected_old = parse_u16(r['old_u16'])
        if expected_old is not None and old_u16 != expected_old:
            msg = f"old_bits mismatch: line={r['_line_no']} {weight_name}[{row},{col}] expected={u16_str(expected_old)} actual={u16_str(old_u16)}"
            if STRICT_OLD_BITS:
                raise RuntimeError(msg)
            print('[WARNING] ' + msg)
        bit = None
        if 'bit' in r:
            bit = int(r['bit'])
        elif 'bit_pos' in r:
            bit = int(r['bit_pos'])
        if bit is not None:
            if bit < 0 or bit > 15:
                raise ValueError(f'Invalid BF16 bit={bit}')
        target_u16 = None
        if 'new_bits' in r:
            target_u16 = parse_u16(r['new_bits'])
        elif 'new_u16' in r:
            target_u16 = parse_u16(r['new_u16'])
        elif bit is not None:
            target_u16 = old_u16 ^ 1 << bit
        elif 'new_value' in r:
            weight[row, col] = torch.tensor(float(r['new_value']), dtype=torch.bfloat16, device=weight.device)
            after_u16 = int(bits[row, col].item()) & 65535
            target_u16 = after_u16
        else:
            raise RuntimeError(f"Line {r['_line_no']} has neither bit/new_bits/new_value")
        if bit is not None and ('new_bits' in r or 'new_u16' in r):
            xor_target = old_u16 ^ 1 << bit
            if xor_target != target_u16:
                raise RuntimeError(f"Bit relation mismatch: line={r['_line_no']} bit={bit} old={u16_str(old_u16)} JSON new={u16_str(target_u16)} XOR new={u16_str(xor_target)}")
        bits[row, col] = u16_to_s16(target_u16)
        after_u16 = int(bits[row, col].item()) & 65535
        new_float = float(weight[row, col].float().item())
        if after_u16 != target_u16:
            raise RuntimeError(f'BF16 write failed: {weight_name}[{row},{col}]')
        print(f'[{i + 1:03d}/{len(records):03d}] {weight_name}[{row},{col}] bit={bit} {u16_str(old_u16)} -> {u16_str(after_u16)} {old_float:.8g} -> {new_float:.8g}')
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print()
    print(f'Applied {len(records)} BF16 flips')
    return len(records)

def replay(model, precision, path):
    if precision == 'int8':
        return apply_int8_flips(model, load_int8_records(path))
    return apply_bf16_flips(model, load_bf16_records(path))
