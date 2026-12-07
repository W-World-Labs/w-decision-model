"""Shared local model selection and source-level training compatibility check."""
import argparse
import json
from pathlib import Path


MODEL_PROFILES = {
    'main': dict(model_id='Qwen/Qwen4-35B-A3B', model_type='qwen4_moe',
                 hidden_size=2048, num_hidden_layers=40,
                 training_blocker='The Transformers 5.27 Qwen4 recipe is under qualification. '
                 'Full-checkpoint training, recovery and reload must pass before enabling main.'),
    'test': dict(model_id='Qwen/Qwen3.5-4B', model_type='qwen3_5',
                 hidden_size=2560, num_hidden_layers=32, training_blocker=None),
    'test-9b': dict(model_id='Qwen/Qwen3.5-9B', model_type='qwen3_5',
                    hidden_size=4096, num_hidden_layers=32, training_blocker=None),
}


def add_model_arguments(parser):
    parser.add_argument('--model-profile', choices=MODEL_PROFILES, default='main',
                        help='main: Qwen4-35B-A3B; test: Qwen3.5-4B; test-9b: Qwen3.5-9B. No automatic fallback.')
    parser.add_argument('--base', help='Existing original BF16 checkpoint directory; never downloaded.')


def model_base(profile, base=None):
    return str(Path(base) if base else Path('/private/models') / MODEL_PROFILES[profile]['model_id'])


def tokenizer_directory(base):
    """Use Qwen's official fast compatibility tokenizer for exact span offsets."""
    root=Path(base);config=root/'config.json'
    if config.is_file() and json.loads(config.read_text()).get('model_type')=='qwen4_moe':
        return root/'tokenizer-compat'
    return root


def require_training_support(profile):
    blocker = MODEL_PROFILES[profile]['training_blocker']
    if blocker:
        raise SystemExit(MODEL_PROFILES[profile]['model_id'] + ': ' + blocker)


def verify_model_config(profile, base):
    """Reject accidental cross-model runs before allocating or saving anything."""
    expected = MODEL_PROFILES[profile]
    config = json.loads((Path(base) / 'config.json').read_text())
    text = config.get('text_config', config)
    actual = dict(model_type=config['model_type'], hidden_size=text['hidden_size'],
                  num_hidden_layers=text['num_hidden_layers'])
    for key, value in actual.items():
        if value != expected[key]:
            raise ValueError(f'{expected["model_id"]}: checkpoint {key}={value!r}, expected {expected[key]!r}')
    if config.get('quantization_config') or text.get('quantization_config'):
        raise ValueError('Mind requires the original BF16 checkpoint, not a quantized checkpoint.')
    return actual


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    args = parser.parse_args()
    profile = MODEL_PROFILES[args.model_profile]
    report = dict(profile=args.model_profile, **profile, base=model_base(args.model_profile, args.base),
                  scope='Source compatibility only; no model loading, GPU access or training.',
                  runtime_verified=False)
    if args.base:
        report['checkpoint_config'] = verify_model_config(args.model_profile, args.base)
    print(json.dumps(report, indent=2))
    raise SystemExit(2 if profile['training_blocker'] else 0)
