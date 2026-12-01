const form = document.querySelector('#predictForm');
const sequenceInput = document.querySelector('#sequence');
const count = document.querySelector('#residueCount');
const error = document.querySelector('#error');
const submit = document.querySelector('#submitBtn');
const Q8_CODES = 'LTSHIGEB';
const Q8_NAMES = ['Loop / irregular', 'Turn', 'Bend', 'Alpha helix', 'Pi helix', '3-10 helix', 'Beta strand', 'Beta bridge'];
const VALID_AMINO_ACIDS = new Set('ACDEFGHIKLMNPQRSTVWXY');

function cleanSequence() {
  return sequenceInput.value.toUpperCase().replace(/\s/g, '');
}

function updateCount() {
  const length = cleanSequence().length;
  count.textContent = `${length.toLocaleString()} ${length === 1 ? 'residue' : 'residues'}`;
}

function renderTrack(id, letters, names, kind) {
  const track = document.getElementById(id);
  track.replaceChildren(...letters.split('').map((letter, index) => {
    const cell = document.createElement('span');
    const stateName = kind === 'Q8'
      ? names[index]
      : kind === 'Q3'
        ? ({ C: 'Coil', H: 'Helix', E: 'Strand' })[letter]
        : 'Amino acid';
    cell.className = 'track-cell';
    cell.textContent = letter;
    cell.title = `Residue ${index + 1} · ${stateName}${kind === 'AA' ? '' : ` · ${letter}`}`;
    return cell;
  }));
}

sequenceInput.addEventListener('input', updateCount);
document.querySelector('#clearBtn').addEventListener('click', () => {
  sequenceInput.value = '';
  updateCount();
  error.textContent = '';
  sequenceInput.focus();
});

fetch('/api/status')
  .then(response => response.json())
  .then(status => {
    const ready = Object.values(status.models).some(Boolean);
    document.querySelector('#apiStatus').textContent = ready
      ? `Models ready · ${status.device}`
      : 'Train a model to enable predictions';
    document.querySelector('.status i').style.background = ready ? '#5c8c63' : '#c69d43';
  })
  .catch(() => {
    document.querySelector('#apiStatus').textContent = 'Open the app to enable predictions';
  });

document.querySelectorAll('[data-copy]').forEach(button => {
  button.addEventListener('click', async () => {
    const target = document.getElementById(button.dataset.copy);
    if (!target.textContent) return;
    try {
      await navigator.clipboard.writeText(target.textContent);
      button.textContent = 'Copied';
      window.setTimeout(() => { button.textContent = 'Copy'; }, 1200);
    } catch {
      error.textContent = 'Clipboard access is unavailable in this browser.';
    }
  });
});

form.addEventListener('submit', async event => {
  event.preventDefault();
  error.textContent = '';
  const sequence = cleanSequence();
  if (!sequence) {
    error.textContent = 'Invalid sequence format. Enter a protein sequence using one-letter amino acid codes.';
    return;
  }
  if (sequence.length > 2000) {
    error.textContent = 'Invalid sequence format. Sequences must contain 2,000 residues or fewer.';
    return;
  }
  const invalidSymbols = [...new Set([...sequence].filter(letter => !VALID_AMINO_ACIDS.has(letter)))];
  if (invalidSymbols.length) {
    error.textContent = `Invalid sequence format. Unsupported character(s): ${invalidSymbols.join(' ')}. Use amino acid codes A–Y, plus X for unknown.`;
    return;
  }

  submit.disabled = true;
  submit.textContent = 'Predicting…';
  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sequence, model: document.querySelector('#model').value }),
    });
    const body = await response.text();
    let data = null;
    try { data = body ? JSON.parse(body) : null; } catch { /* handled below */ }

    if (!response.ok) {
      if (!data) {
        throw new Error(response.status === 404
          ? 'Prediction API route was not found. Serve the frontend from the application server.'
          : `Prediction API returned HTTP ${response.status}.`);
      }
      const detail = Array.isArray(data.detail)
        ? data.detail.map(issue => issue.msg).join('; ')
        : data.detail;
      throw new Error(detail || 'Prediction failed.');
    }
    if (!data) throw new Error('Prediction API returned an empty response. Check the application server logs.');

    renderTrack('q8Track', data.q8, data.q8_names, 'Q8');
    renderTrack('q3Track', data.q3, data.q3_names, 'Q3');
    renderTrack('aaTrack', data.sequence, [], 'AA');
    document.querySelector('#q8Sequence').textContent = data.q8;
    document.querySelector('#q3Sequence').textContent = data.q3;
    document.querySelector('#resultMeta').textContent = `${data.length} RESIDUES · ${data.model.toUpperCase()} · ${(data.confidence.reduce((sum, value) => sum + value, 0) / data.length * 100).toFixed(1)}% MEAN Q8 CONFIDENCE`;
    document.querySelector('#key').innerHTML = Q8_NAMES.map((name, index) => `<span><b>${Q8_CODES[index]}</b>${name}</span>`).join('');
    document.querySelector('#results').hidden = false;
    document.querySelector('#results').scrollIntoView({ behavior: 'smooth', block: 'start' });

    document.querySelector('#downloadBtn').onclick = () => {
      const rows = [
        'position,amino_acid,q8,q8_name,q3,q3_name,q8_confidence',
        ...Array.from({ length: data.length }, (_, index) => [
          index + 1, data.sequence[index], data.q8[index], data.q8_names[index],
          data.q3[index], data.q3_names[index], data.confidence[index],
        ].join(',')),
      ];
      const blob = new Blob([rows.join('\n')], { type: 'text/csv' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'protein-structure-prediction.csv';
      link.click();
      URL.revokeObjectURL(url);
    };
  } catch (exception) {
    error.textContent = exception instanceof TypeError
      ? 'Could not reach the prediction service. Check that the application is running and try again.'
      : exception.message;
  } finally {
    submit.disabled = false;
    submit.innerHTML = 'Predict structure <span>→</span>';
  }
});
