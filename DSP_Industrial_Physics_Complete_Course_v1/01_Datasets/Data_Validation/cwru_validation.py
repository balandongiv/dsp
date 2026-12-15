"""Verify retrieval and MATLAB parsing only; do not infer units, rate or licence."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
from urllib.request import urlopen
import scipy
from scipy.io import loadmat

url = 'https://engineering.case.edu/sites/default/files/97.mat'
with urlopen(url, timeout=30) as response:
    raw = response.read()
    http_status = response.status
    final_url = response.url
arrays = loadmat(BytesIO(raw))
report = {
    'check_utc': datetime.now(timezone.utc).isoformat(),
    'url': url,
    'final_url': final_url,
    'http_status': http_status,
    'bytes': len(raw),
    'sha256': sha256(raw).hexdigest(),
    'variables': {key: {'shape': list(value.shape), 'dtype': str(value.dtype)}
                  for key, value in arrays.items() if not key.startswith('__')},
    'python_version': platform.python_version(),
    'scipy_version': scipy.__version__,
    'result': 'DOWNLOAD_AND_MATLAB_PARSE_SUCCEEDED',
    'limitations': [
        'Sampling frequency was not verified.',
        'Physical amplitude units and calibration were not verified.',
        'Licence and redistribution permission were not verified.',
        'No fault diagnostic validity or classroom notebook readiness established.',
        'Binary was inspected in memory; dataset binary is not redistributed.'
    ]
}
output = Path(__file__).with_suffix('.json')
output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2))
