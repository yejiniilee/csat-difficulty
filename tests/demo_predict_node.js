// usage: node tests/demo_predict_node.js <items.json> <out.json>  — same math as demo/index.html
const fs = require('fs'), path = require('path');
const F = require('../demo/features.js');
const D = path.join(__dirname, '..', 'demo', 'data');
const LEX = JSON.parse(fs.readFileSync(path.join(D, 'lexicon.json')));
const MODEL = JSON.parse(fs.readFileSync(path.join(D, 'model.json')));
const EX = F.makeExtractor(LEX);
function predict(part, type, x) { let z = part.intercept; part.categories.forEach((c, i) => { if (c === type) z += part.coef[i]; });
  part.numeric.forEach((f, j) => { z += part.coef[part.categories.length + j] * (x[f] - part.mean[j]) / part.scale[j]; }); return z; }
const items = JSON.parse(fs.readFileSync(process.argv[2]));
const out = {};
for (const it of items) {
  const f = EX.ruleFeatures(it.passage); f.points = it.points; f.option_mean_words = it.option_mean_words;
  out[it.item_id] = { pL: 1 / (1 + Math.exp(-predict(MODEL.models.LITE.cls, it.item_type, f))), rL: predict(MODEL.models.LITE.reg, it.item_type, f) };
}
fs.writeFileSync(process.argv[3], JSON.stringify(out));
