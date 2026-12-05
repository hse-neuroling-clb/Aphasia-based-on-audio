"""Train binary audio models on the frozen rotations and save per-chunk probabilities."""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import time
import wave

import numpy as np
import torch
from filelock import FileLock
from torch import nn
from torch.nn import functional as F

from rr_binary_acoustic_grid import ACOUSTIC_GRID, recording_input
from rr_binary_classical import evaluation, metrics
from rr_binary_features import ROOT, RESULTS, cohort, rows

MODEL_FRONTENDS = {'wav2vec2_base': 'wave', 'xlsr53': 'wave'}
MODEL_FRONTENDS.update({name: frontend for name, (_, frontend) in ACOUSTIC_GRID.items()})
MODELS = tuple(MODEL_FRONTENDS)
HUB_IDS = {'wav2vec2_base': 'facebook/wav2vec2-base', 'xlsr53': 'facebook/wav2vec2-large-xlsr-53'}
REVISIONS = {'wav2vec2_base': '0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8',
             'xlsr53': 'c3f9d884181a224a6ac87bf8885c84d1cff3384f'}
RATE = 16000
CHUNK = 10 * RATE
STRIDE = CHUNK
SOURCE_REVISION = '208e3a6683f473fedabfd3ce41a65758977fca7f'


def load_original_module(name, checkout):
    filename = checkout / 'models' / f'{name}.py'
    if not filename.is_file():
        raise FileNotFoundError(f'Original model source required: {filename} (commit {SOURCE_REVISION})')
    spec = importlib.util.spec_from_file_location(f'rr_original_{name}', filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SwishLogits(nn.Module):
    def __init__(self, base, variable_width=False):
        super().__init__()
        self.base = base
        self.base.softmax = nn.Identity()
        self.width_dependent_convs = tuple(
            layer for layer in base.modules() if isinstance(layer, nn.Conv1d) and layer.stride[0] > 1
        ) if variable_width else ()

    def forward(self, x, lengths):
        for layer in self.width_dependent_convs:
            pad = (x.shape[-1] - 1) * (layer.stride[0] - 1) + (layer.kernel_size[0] - 1) * layer.dilation[0]
            layer.padding = ((pad + 1) // 2,)
        return self.base(x).squeeze(-1)


class SpectrogramModel(nn.Module):
    def __init__(self, model, repeat_channels=False):
        super().__init__()
        self.model = model
        self.repeat_channels = repeat_channels

    def forward(self, x, lengths):
        image = x.unsqueeze(1)
        return self.model(image.repeat(1, 3, 1, 1) if self.repeat_channels else image)


class WaveClassifier(nn.Module):
    def __init__(self, name, model_cache, unfreeze_layers, full_finetune=False):
        super().__init__()
        from huggingface_hub import snapshot_download
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        path = Path(snapshot_download(HUB_IDS[name], revision=REVISIONS[name], local_files_only=True, cache_dir=model_cache))
        if not (path / 'config.json').is_file():
            raise FileNotFoundError(f'Checkpoint configuration missing in {path}')
        config = Wav2Vec2Config.from_pretrained(path, local_files_only=True)
        config.apply_spec_augment = False
        if full_finetune:
            config.layerdrop = 0.0
        if hasattr(config, 'gradient_checkpointing'):
            config.gradient_checkpointing = False
        self.encoder = Wav2Vec2Model(config)
        self.encoder.gradient_checkpointing_disable()
        weights = torch.load(path / 'pytorch_model.bin', map_location='cpu', weights_only=True)
        encoder_weights = {key.removeprefix('wav2vec2.'): val for key, val in weights.items() if key.startswith('wav2vec2.')}
        missing, unexpected = self.encoder.load_state_dict(encoder_weights, strict=False)
        if [k for k in missing if k != 'masked_spec_embed'] or unexpected:
            raise RuntimeError(f'Checkpoint keys differ: missing={missing}, unexpected={unexpected}')
        self.full_finetune = full_finetune
        if not full_finetune:
            self.encoder.requires_grad_(False)
            if unfreeze_layers:
                self.encoder.encoder.layers[-unfreeze_layers:].requires_grad_(True)
        self.head = nn.Sequential(nn.Linear(config.hidden_size, 256), nn.GELU(), nn.Dropout(.2), nn.Linear(256, 2))

    def normalized_wave(self, x, lengths):
        mask = torch.arange(x.shape[-1], device=x.device)[None, :] < lengths[:, None]
        count = lengths[:, None].clamp_min(1)
        mean = (x * mask).sum(1, keepdim=True) / count
        variance = ((x - mean).square() * mask).sum(1, keepdim=True) / count
        x = ((x - mean) / (variance + 1e-7).sqrt()) * mask
        return x, mask

    def forward(self, x, lengths):
        x, mask = self.normalized_wave(x, lengths)
        if self.full_finetune and bool(mask[:, -1].all()):
            return self.head(self.encoder(x).last_hidden_state.mean(1))
        hidden = self.encoder(x, attention_mask=mask.to(torch.long)).last_hidden_state
        valid = self.encoder._get_feature_vector_attention_mask(hidden.shape[1], mask)
        embedding = (hidden * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return self.head(embedding)


class WaveTail(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.encoder_tail = base.encoder.encoder.layers[-1]
        self.final_norm = base.encoder.encoder.layer_norm if base.encoder.config.do_stable_layer_norm else nn.Identity()
        self.head = base.head

    def forward(self, x, lengths):
        valid = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        mask = torch.zeros((len(x), 1, x.shape[1], x.shape[1]), device=x.device, dtype=x.dtype)
        mask.masked_fill_(~valid[:, None, None, :], torch.finfo(x.dtype).min)
        hidden = self.final_norm(self.encoder_tail(x, attention_mask=mask)[0])
        embedding = (hidden * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return self.head(embedding)


def load_frozen_prefix(args, x, lengths, entries, device, suffix=''):
    """Cache label-free penultimate activations once, then train the final layer."""
    folder = RESULTS / 'deep' / 'inputs'
    target = folder / f'{args.model}-prefix-v1{suffix}.npy'
    length_file = folder / f'{args.model}-prefix-v1{suffix}-lengths.npy'
    source_key = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    signature = dict(checkpoint=REVISIONS[args.model], chunk_source=source_key)
    marker = target.with_suffix('.json')
    if marker.is_file():
        if json.loads(marker.read_text(encoding='utf-8')) != signature:
            raise ValueError(f'Prefix cache does not match frozen audio: {marker}')
        return np.load(target, mmap_mode='r'), torch.from_numpy(np.load(length_file))
    model = WaveClassifier(args.model, args.model_cache, 1).eval().to(device)
    dimension = model.encoder.config.hidden_size
    steps = int(model.encoder._get_feat_extract_output_lengths(torch.tensor(CHUNK)))
    true_lengths = model.encoder._get_feat_extract_output_lengths(lengths)
    temp = target.with_suffix('.partial.npy')
    cache = np.lib.format.open_memmap(temp, mode='w+', dtype=np.float16, shape=(len(x), steps, dimension))
    tail = WaveTail(model).eval()
    with torch.inference_mode():
        for offset in range(0, len(x), args.prefix_batch_size):
            end = min(offset+args.prefix_batch_size, len(x))
            wave = x[offset:end].to(device, dtype=torch.float32) / 32768
            sample_lengths = lengths[offset:end].to(device)
            normalized, mask = model.normalized_wave(wave, sample_lengths)
            with amp(device):
                result = model.encoder(normalized, attention_mask=mask.long(), output_hidden_states=True)
                activation = result.hidden_states[-2]
                if offset == 0:
                    valid_lengths = true_lengths[offset:end].to(device)
                    expected = model(wave, sample_lengths)
                    actual = tail(activation.float(), valid_lengths)
                    if not torch.allclose(actual.float(), expected.float(), atol=.02, rtol=.03):
                        raise ValueError('Frozen-prefix and direct encoder outputs disagree')
            cache[offset:end] = activation.half().cpu().numpy()
            if offset // args.prefix_batch_size % 100 == 0:
                print(f'{args.model} frozen prefix: {end}/{len(x)} windows', flush=True)
    cache.flush()
    del cache, model, tail
    os.replace(temp, target)
    np.save(length_file, true_lengths.numpy())
    marker.write_text(json.dumps(signature), encoding='utf-8')
    return np.load(target, mmap_mode='r'), true_lengths


def create_model(name, args, frontend_width):
    architecture = ACOUSTIC_GRID[name][0] if name in ACOUSTIC_GRID else name
    if architecture == 'cnn':
        cnn = load_original_module('cnn', args.original_code).CNNModel(num_classes=2)
        return SpectrogramModel(cnn)
    if architecture == 'swishnet':
        base = load_original_module('swishnet', args.original_code).SwishNet(
            128, 2, input_size=frontend_width or 1, dropout_rate=.5)
        return SwishLogits(base, variable_width=frontend_width is None)
    if architecture == 'mobilenet_large':
        return SpectrogramModel(load_original_module('cnn', args.original_code).MobileNet(num_classes=2))
    base = WaveClassifier(name, args.model_cache, args.unfreeze_layers, getattr(args, 'full_finetune', False))
    if getattr(args, 'gradient_checkpointing', False):
        base.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return WaveTail(base) if args.frozen_prefix_cache else base


def chunk_starts(length):
    return list(range(0, length-CHUNK+1, STRIDE)) or [0]


def ext_records():
    audit = rows(ROOT / 'report/old_binary_split_audit/confirmed_label_errors.csv')
    return [dict(file_name=r['file_name'], audio='data/processed/audio/' + r['file_name'],
                 label='0', subject=r['subject']) for r in audit]


def read_waveform(path):
    with wave.open(str(path), 'rb') as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f'Unexpected audio format: {path.name}')
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2').copy()


def acoustic_transform(frontend):
    import torchaudio

    downsample = torchaudio.transforms.Resample(RATE, 8000)
    mel = dict(n_fft=512, win_length=512, hop_length=256, n_mels=128)
    extract = (torchaudio.transforms.MFCC(sample_rate=8000, n_mfcc=128, log_mels=True, melkwargs=mel)
               if frontend.endswith('mfcc') else torchaudio.transforms.MelSpectrogram(sample_rate=8000, **mel))

    def transform(batch):
        features = extract(downsample(batch.float() / 32768))
        if frontend.endswith('logmel'):
            features = (features + 1e-6).log()
        scale = features.std((1, 2), keepdim=True).clamp_min(1e-5)
        return ((features - features.mean((1, 2), keepdim=True)) / scale).half()

    return transform


def acoustic_features(frontend, source):
    transform = acoustic_transform(frontend)
    return torch.cat([transform(batch) for batch in source.split(32)])


def load_recordings(frontend, recordings, target):
    transform = acoustic_transform(frontend)
    features, entries = [], []
    for row in recordings:
        waveform = read_waveform(ROOT / row['audio'])
        if len(waveform) == 0:
            raise ValueError(f"Empty recording: {row['file_name']}")
        frames = transform(torch.from_numpy(waveform)[None])[0]
        features.append(F.pad(frames, (0, max(0, 8 - frames.shape[-1]))))
        entries.append(dict(file_name=row['file_name'], subject=row['subject'], label=int(row['label']),
                            start_sample=0, end_sample=len(waveform), full_chunk=False))
    result = dict(chunks=features, lengths=torch.tensor([x.shape[-1] for x in features]), entries=entries)
    atomic_checkpoint(result, target)
    print(f'{frontend}: cached {len(entries)} whole recordings', flush=True)
    return result


def load_chunks(frontend, recordings=None, suffix=''):
    if frontend not in MODEL_FRONTENDS.values():
        raise ValueError(f'Unsupported input frontend: {frontend}')
    folder = RESULTS / 'deep' / 'inputs'
    folder.mkdir(parents=True, exist_ok=True)
    whole = recording_input(frontend)
    timing = 'whole' if whole else '10s'
    target = folder / f'{frontend}-{timing}{suffix}.pt'
    if target.exists():
        result = torch.load(target, map_location='cpu', weights_only=True, mmap=True)
        return result['chunks'], result['lengths'], result['entries']
    if recordings is None:
        recordings = rows(cohort('full') / 'recordings.csv') + ext_records()
    if whole or frontend == 'mfcc_logmel':
        with FileLock(target.with_suffix('.lock'), timeout=1800):
            if target.exists():
                result = torch.load(target, map_location='cpu', weights_only=True, mmap=True)
                return result['chunks'], result['lengths'], result['entries']
            if whole:
                result = load_recordings(frontend, recordings, target)
            else:
                source, lengths, entries = load_chunks('wave', recordings, suffix)
                features = acoustic_features(frontend, source)
                result = dict(chunks=features, lengths=lengths, entries=entries)
                atomic_checkpoint(result, target)
                print(f'{frontend}: cached {len(entries)} windows', flush=True)
        return result['chunks'], result['lengths'], result['entries']
    frames, lengths, entries = [], [], []
    for row in recordings:
        waveform = read_waveform(ROOT / row['audio'])
        for start in chunk_starts(len(waveform)):
            segment = waveform[start:start+CHUNK]
            count = len(segment)
            if count == 0:
                raise ValueError('Empty recording')
            chunk = np.pad(segment, (0, CHUNK-count))
            frames.append(torch.from_numpy(chunk))
            lengths.append(count)
            entries.append(dict(file_name=row['file_name'], subject=row['subject'], label=int(row['label']),
                                start_sample=start, end_sample=start+count, full_chunk=(count == CHUNK)))
    source = torch.stack(frames)
    if frontend != 'wave':
        source = acoustic_features(frontend, source)
    result = dict(chunks=source, lengths=torch.tensor(lengths), entries=entries)
    temporary = target.with_suffix('.partial')
    torch.save(result, temporary)
    os.replace(temporary, target)
    print(f'{frontend}: cached {len(entries)} windows', flush=True)
    return source, result['lengths'], entries


def batches(indices, x, lengths, entries, device, batch_size):
    if isinstance(x, list):
        for i in indices:
            y = torch.tensor([entries[i]['label']], device=device)
            yield x[i][None].to(device=device, dtype=torch.float32), lengths[i:i+1].to(device), y
        return
    for group in torch.as_tensor(indices).split(batch_size):
        batch = torch.from_numpy(x[group.numpy()]) if isinstance(x, np.ndarray) else x[group]
        audio = batch.to(device=device, dtype=torch.float32)
        if x.dtype == torch.int16:
            audio = audio / 32768
        y = torch.tensor([entries[i]['label'] for i in group.tolist()], device=device)
        yield audio, lengths[group].to(device), y


def average_probabilities(records, by_file, probability):
    return np.array([probability[by_file[row['file_name']]].mean() for row in records])


def infer(model, indices, x, lengths, entries, device, batch_size):
    model.eval()
    results = []
    with torch.inference_mode():
        for audio, size, _ in batches(indices, x, lengths, entries, device, batch_size):
            with amp(device):
                logits = model(audio, size)
            results.extend(logits.float().softmax(1)[:, 1].cpu().tolist())
    return np.asarray(results)


def amp(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' and torch.cuda.is_bf16_supported() else nullcontext()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_optimizer(model, lr, device, full_finetune):
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4,
                            fused=True if full_finetune and device.type == 'cuda' else None)


def training_step(model, optimizer, update, x, lengths, entries, device, batch_size, verify=None, gradient_norms=None):
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for audio, size, y in batches(update, x, lengths, entries, device, batch_size):
        with amp(device):
            loss = F.cross_entropy(model(audio, size), y)
        (loss * (len(y) / len(update))).backward()
        losses.append(loss.detach())
    if verify == 'full':
        probes = [model.encoder.feature_extractor.conv_layers[0].conv.weight]
        probes.extend(block.attention.k_proj.weight for block in model.encoder.encoder.layers)
        if not all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0 for p in probes):
            raise RuntimeError('Full fine-tuning did not produce nonzero finite gradients throughout the encoder')
    elif verify == 'partial':
        trainable = [p for key, p in model.named_parameters() if key.startswith('encoder') and p.requires_grad]
        if not any(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable):
            raise RuntimeError('No finite gradients reached the trainable wav2vec encoder layer')
    norm = nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.)
    if gradient_norms is not None:
        gradient_norms.append(norm.detach())
    optimizer.step()
    return torch.stack(losses).mean().item()


def atomic_checkpoint(values, path):
    temporary = path.with_suffix('.partial')
    torch.save(values, temporary)
    temporary.replace(path)


def validation_rank(score):
    rank = float(score['balanced_accuracy']), float(score['auroc'])
    if not np.isfinite(rank).all():
        raise ValueError('Checkpoint selection requires finite recording validation BA and AUROC')
    return rank


def validation_diagnostics(gradient_norms, chunk_targets, chunk_probability, recording_probability):
    norms = torch.stack(gradient_norms).float().cpu().numpy()
    finite = norms[np.isfinite(norms)]
    predicted = np.where(chunk_targets == 1, chunk_probability, 1. - chunk_probability)
    loss = float(-np.log(np.clip(predicted, 1e-12, 1.)).mean())
    return dict(validation_chunk_log_loss=loss,
                validation_recording_probability_min=float(recording_probability.min()),
                validation_recording_probability_median=float(np.median(recording_probability)),
                validation_recording_probability_max=float(recording_probability.max()),
                validation_recording_positive_fraction=float((recording_probability > .5).mean()),
                gradient_norm_median=float(np.median(finite)) if finite.size else None,
                gradient_norm_max=float(finite.max()) if finite.size else None,
                gradient_norm_nonfinite_updates=int(len(norms) - len(finite)))


def train_model(args, x, lengths, entries, by_file, train, val, lr, seed, device, resume_path=None):
    set_seed(seed)
    name = args.model
    whole = isinstance(x, list)
    report_batches = args.full_finetune or (name in ACOUSTIC_GRID and name != 'swishnet')
    log_gpu_memory = device.type == 'cuda' and (report_batches and name != 'wav2vec2_base')
    if log_gpu_memory:
        torch.cuda.reset_peak_memory_stats(device)
    model = create_model(name, args, None if whole else x.shape[-1]).to(device)
    optimizer = make_optimizer(model, lr, device, args.full_finetune)
    train_indices = [i for row in train for i in by_file[row['file_name']]]
    val_indices = [i for row in val for i in by_file[row['file_name']]]
    val_chunk_targets = np.asarray([entries[i]['label'] for i in val_indices])
    class_n = Counter(int(r['label']) for r in train)
    weights = torch.tensor([1 / (class_n[entries[i]['label']] * len(by_file[entries[i]['file_name']])) for i in train_indices])
    generator = torch.Generator().manual_seed(seed)
    history, best, best_score = [], None, (-1, -1)
    first_epoch, best_epoch = 1, 0
    if resume_path is not None and resume_path.is_file():
        saved = torch.load(resume_path, map_location='cpu', weights_only=True)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'], device)
        generator.set_state(saved['sampler_rng'])
        history, best, best_epoch, best_score = (saved[k] for k in ('history', 'best', 'best_epoch', 'best_score'))
        first_epoch = args.epochs + 1 if saved['finished'] else len(history) + 1
        del saved
        print(f'{name} seed={seed} lr={lr:.4g}: restored {len(history)} epochs', flush=True)
    for epoch in range(first_epoch, args.epochs+1):
        model.train()
        order = torch.multinomial(weights, min(args.max_chunks or len(weights), len(weights)), replacement=True, generator=generator)
        selection = np.asarray(train_indices)[order.numpy()]
        losses = []
        gradient_norms = []
        update_size = args.batch_size * args.gradient_accumulation
        epoch_started = time.monotonic()
        interval, unit = (5, 'recordings') if whole else (25, 'chunks')
        for start in range(0, len(selection), update_size):
            verify = None
            if epoch == 1 and start == 0 and name in HUB_IDS:
                verify = 'full' if args.full_finetune else 'partial' if args.unfreeze_layers else None
            update = selection[start:start + update_size]
            losses.append(training_step(model, optimizer, update, x, lengths, entries, device, args.batch_size,
                                        verify, gradient_norms))
            if report_batches and (len(losses) == 1 or len(losses) % interval == 0):
                elapsed = time.monotonic() - epoch_started
                print(f'{name} seed={seed} lr={lr:.4g} epoch={epoch}: '
                      f'{start + len(update)}/{len(selection)} training {unit} in {elapsed:.1f}s', flush=True)
        optimizer.zero_grad(set_to_none=True)
        p = np.full(len(entries), np.nan)
        p[val_indices] = infer(model, val_indices, x, lengths, entries, device, args.batch_size)
        recording_probability = average_probabilities(val, by_file, p)
        score = metrics([r['label'] for r in val], recording_probability)
        score.update(validation_diagnostics(gradient_norms, val_chunk_targets, p[val_indices], recording_probability))
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), **score))
        detail = f'validation BA={score["balanced_accuracy"]:.4f}, AUROC={score["auroc"]:.4f}'
        print(f'{name} seed={seed} lr={lr:.4g} epoch={epoch}: {detail}', flush=True)
        if log_gpu_memory:
            reserved = torch.cuda.max_memory_reserved(device) / 2**30
            allocated = torch.cuda.max_memory_allocated(device) / 2**30
            print(f'{name} lr={lr:.4g} epoch={epoch}: PyTorch peak VRAM reserved {reserved:.2f} GiB, '
                  f'allocated {allocated:.2f} GiB', flush=True)
        rank = validation_rank(score)
        if rank > best_score:
            best_score, best_epoch = rank, epoch
            names = set(model.state_dict()) if args.full_finetune or name not in HUB_IDS else {
                n for n, p in model.named_parameters() if p.requires_grad}
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items() if key in names}
        finished = epoch - best_epoch >= args.patience or epoch == args.epochs
        if resume_path is not None:
            complete_model = args.full_finetune or name not in HUB_IDS
            current = best if epoch == best_epoch and complete_model else model.state_dict()
            atomic_checkpoint(dict(model=current, optimizer=optimizer.state_dict(), best=best,
                                   history=json.loads(json.dumps(history)),
                                   best_epoch=best_epoch, best_score=best_score, finished=finished,
                                   torch_rng=torch.get_rng_state(), sampler_rng=generator.get_state(),
                                   cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None), resume_path)
        if finished:
            break
    model.load_state_dict(best, strict=args.full_finetune or name not in HUB_IDS)
    return model, best, history, best_epoch


def chunk_bias(records, entries, by_file, probability, **tags):
    rng_seeds = range(1701, 1711)
    outputs, scores = [], []
    for mode, threshold in (('per_count', None), ('common_4', 4)):
        for count in (2, 3, 4):
            pairs = [(r, [i for i in by_file[r['file_name']] if entries[i]['full_chunk']]) for r in records]
            eligible = [(r, idx) for r, idx in pairs if len(idx) >= (threshold or count)]
            data = [r for r, _ in eligible]
            if not data:
                continue
            ref, report = evaluation(data, [probability[idx].mean() for _, idx in eligible], **tags,
                window_comparison=mode, windows=count, sampling_seed='', aggregation='all_complete')
            outputs.extend(ref)
            scores.extend(report)
            for seed in rng_seeds:
                selected = []
                for row, indices in eligible:
                    key = f'{seed}/{row["file_name"]}'.encode()
                    mixed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')
                    selected.append(np.random.default_rng(mixed).choice(indices, count, replace=False))
                pred, report = evaluation(data, [probability[idx].mean() for idx in selected], **tags,
                    window_comparison=mode, windows=count, sampling_seed=seed, aggregation='sampled')
                outputs.extend(pred)
                scores.extend(report)
    return outputs, scores
