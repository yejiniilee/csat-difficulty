// usage: node tests/parity_node.js <texts.json> <out.json>
const fs = require('fs'), path = require('path');
const F = require('../demo/features.js');
const LEX = path.join(__dirname, '..', 'data', 'lexicon');
const ZIPF = {};
fs.readFileSync(path.join(LEX, 'zipf_en_top60k.tsv'), 'utf8').split('\n').slice(1).forEach(l => { if (l) { const [w, z] = l.split('\t'); ZIPF[w] = parseFloat(z); } });
const ex = F.makeExtractor({
  SYL_EXC: JSON.parse(fs.readFileSync(path.join(LEX, 'syllable_exceptions_cmu.json'))),
  SYL_PROJECT: JSON.parse(fs.readFileSync(path.join(LEX, 'syllable_corrections_project.json'))),
  ZIPF });
const texts = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const out = {};
for (const [k, t] of Object.entries(texts)) { const f = ex.ruleFeatures(t); delete f._tokens; delete f._sentences; out[k] = f; }
fs.writeFileSync(process.argv[3], JSON.stringify(out));
