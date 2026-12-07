// Testes da calculadora de preço (docs/calc.js). Rodar: node --test tests/
const test = require('node:test');
const assert = require('node:assert');
const { decompor, precoIdeal, CANAIS } = require('../docs/calc.js');

const ent = { custo: 30, embalagem: 2, frete: 0, outros: 0, imposto: 4 };

test('decompor fecha a conta: custo + taxas + imposto + lucro = preço', () => {
  for (const canal of Object.keys(CANAIS)) {
    for (const p of [5, 15, 50, 85, 150, 400]) {
      const d = decompor(p, canal, ent, { mlCustoFixo: true });
      assert.ok(Math.abs(d.custo + d.taxas + d.imposto + d.lucro - p) < 1e-9, canal + ' ' + p);
    }
  }
});

test('Shopee: faixa até R$ 79,99 cobra 20% + R$ 4,50', () => {
  const d = decompor(50, 'shopee', { custo: 0 });
  assert.strictEqual(d.comissao, 10);
  assert.strictEqual(d.fixa, 4.5);
});

test('Shopee: acima de R$ 200 cobra 14% + R$ 26', () => {
  const d = decompor(300, 'shopee', { custo: 0 });
  assert.strictEqual(d.comissao, 42);
  assert.strictEqual(d.fixa, 26);
});

test('Mercado Livre sem custo fixo quando o envio é por Coleta/Agência/Full', () => {
  const d = decompor(40, 'mlClassico', { custo: 0 }, { mlCustoFixo: false });
  assert.strictEqual(d.fixa, 0);
  const d2 = decompor(40, 'mlClassico', { custo: 0 }, { mlCustoFixo: true });
  assert.strictEqual(d2.fixa, 6.65);
});

test('preço ideal entrega a margem pedida em todos os canais', () => {
  for (const canal of Object.keys(CANAIS)) {
    for (const custo of [3, 20, 60, 70, 150]) {
      const e = { ...ent, custo };
      const r = precoIdeal(canal, e, 20, { mlCustoFixo: true });
      assert.ok(r, canal + ' custo ' + custo);
      assert.ok(r.margem >= 19.95, `${canal} custo ${custo}: margem ${r.margem}`);
      // um centavo a menos já não entrega a margem (é o menor preço possível)
      const menos = decompor(r.preco - 0.01, canal, e, { mlCustoFixo: true });
      assert.ok(menos.margem < 20 || r.faixa !== menos.faixa, `${canal} custo ${custo} não é o menor`);
    }
  }
});

test('margem impossível devolve null', () => {
  assert.strictEqual(precoIdeal('shopee', ent, 90, {}), null);
});

test('comissão editável é respeitada', () => {
  const d = decompor(100, 'direto', { custo: 0 }, { comissao: { direto: 5 } });
  assert.strictEqual(d.comissao, 5);
});
