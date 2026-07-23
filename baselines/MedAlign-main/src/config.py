import os


def _env_int(name, default):
    return int(os.environ.get(name, default))


def _env_float(name, default):
    return float(os.environ.get(name, default))


def _env_bool(name, default):
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() in {'1', 'true', 'yes', 'on'}


_DATASET = os.environ.get('BASELINE_DATASET', 'MIMIC-III')


class MedAlignConfig():
    MODEL = os.environ.get('BASELINE_MODEL_NAME', 'MedAlign')
    TASK = 'MIV' if 'IV' in _DATASET.upper() or _DATASET.strip() == '4' else 'MIII'
    RATIO = 2/3

    SEED = _env_int('BASELINE_SEED', 2023)
    USE_CUDA = _env_bool('BASELINE_USE_CUDA', True)
    GPU = os.environ.get('BASELINE_GPU', '0')
    EPOCH = _env_int('BASELINE_EPOCHS', 1000)
    DIM = _env_int('BASELINE_DIM', 64)
    LR = _env_float('BASELINE_LR', 5e-4)
    BATCH = _env_int('BASELINE_BATCH_SIZE', 32)
    WD = _env_float('BASELINE_WEIGHT_DECAY', 0)
    DDI = _env_float('BASELINE_TARGET_DDI', 0.06)
    KP = _env_float('BASELINE_KP', 0.08)
    HIST = _env_int('BASELINE_HISTORY', 3)

    ROOT = os.environ.get('BASELINE_MEDALIGN_DATA') or os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'data', os.environ.get('BASELINE_DATASET', 'MIMIC-III'), 'medalign'))
    LOG = os.environ.get('BASELINE_LOG_DIR', '../log/')

config = vars(MedAlignConfig)
config = {k:v for k,v in config.items() if not k.startswith('__')}
