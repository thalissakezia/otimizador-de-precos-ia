(() => {
  const { CANAIS, decompor, precoIdeal } = window.Calc;
  const $ = id => document.getElementById(id);
  const brl = v => v.toLocaleString('pt-BR', { style: 'currency', currency: 'BRL' });
  const pct = v => v.toLocaleString('pt-BR', { maximumFractionDigits: 1 }) + '%';
  const lerNum = id => {
    const t = String($(id).value).replace(/[^\d,.-]/g, '');
    const n = parseFloat(t.includes(',') ? t.replace(/\./g, '').replace(',', '.') : t);
    return Number.isFinite(n) && n >= 0 ? n : 0;
  };
  const PARTES = [
    ['custo', 'Custos', 'var(--c-custo)'],
    ['taxas', 'Taxas do canal', 'var(--c-taxa)'],
    ['imposto', 'Imposto', 'var(--c-imposto)'],
    ['lucro', 'Seu lucro', 'var(--c-lucro)'],
  ];
  let escolhido = 'shopee';
  let imposto = 0;

  function entradas() {
    return {
      ent: { custo: lerNum('custo'), embalagem: lerNum('embalagem'), frete: lerNum('frete'), outros: lerNum('outros'), imposto },
      opc: {
        mlCustoFixo: $('mlFixo').checked,
        comissao: { mlClassico: lerNum('c-mlClassico'), mlPremium: lerNum('c-mlPremium'), direto: lerNum('c-direto') },
      },
      margem: +$('margem').value,
    };
  }

  function barra(d) {
    const tot = d.preco;
    const segs = PARTES.filter(([k]) => d[k] > 0.004).map(([k, n, c]) =>
      `<span style="flex:${(d[k] / tot).toFixed(4)};background:${c}" title="${n}: ${brl(d[k])}"></span>`).join('');
    return `<div class="barra" role="img" aria-label="${PARTES.map(([k, n]) => `${n} ${brl(d[k])}`).join(', ')}">${segs}</div>`;
  }

  function desenhar() {
    const { ent, opc, margem } = entradas();
    $('margem-out').textContent = margem + '%';
    const res = Object.keys(CANAIS).map(k => [k, precoIdeal(k, ent, margem, opc)]);
    const validos = res.filter(([, r]) => r);
    const menor = validos.length ? Math.min(...validos.map(([, r]) => r.preco)) : null;

    $('lista').innerHTML = res.map(([k, r]) => {
      const c = CANAIS[k];
      const ativo = k === escolhido;
      const preco = r ? brl(r.preco) : '—';
      const extra = r ? (r.fixa > 0 ? `${pct(r.faixa.comissao)} + ${brl(r.fixa)} por item` : `${pct(r.faixa.comissao)} de comissão`) : 'Margem impossível neste canal';
      const tag = r && r.preco === menor ? '<em class="tag">menor preço</em>' : '';
      return `<button type="button" class="canal${ativo ? ' ativo' : ''}" data-canal="${k}" aria-pressed="${ativo}">
        <span class="nome">${c.nome} ${tag}<small>${extra}</small></span>
        <span class="preco">${preco}</span></button>`;
    }).join('');

    const r = (res.find(([k]) => k === escolhido) || [])[1];
    const c = CANAIS[escolhido];
    if (!r) {
      $('recibo').innerHTML = `<p class="vazio">Com ${margem}% de lucro, as taxas e o imposto passam de 100% do preço em ${c.nome}. Baixe a margem ou o custo.</p>`;
    } else {
      const linhas = [
        ['Custo do produto', ent.custo], ['Embalagem', ent.embalagem], ['Frete', ent.frete], ['Outros custos', ent.outros],
        [`Comissão ${pct(r.faixa.comissao)}`, r.comissao], ['Tarifa por item', r.fixa], [`Imposto ${pct(ent.imposto)}`, r.imposto],
      ].filter(([, v]) => v > 0.004);
      $('recibo').innerHTML = `
        <div class="recibo-topo"><span>Preço sugerido · ${c.nome}</span><small>${c.detalhe}</small></div>
        <div class="grande-preco">${brl(r.preco)}</div>
        ${barra(r)}
        <ul class="legenda">${PARTES.map(([k, n, cor]) => `<li><i style="background:${cor}"></i>${n} <b>${brl(r[k])}</b></li>`).join('')}</ul>
        <dl class="linhas">${linhas.map(([n, v]) => `<div><dt>${n}</dt><dd>− ${brl(v)}</dd></div>`).join('')}
          <div class="total"><dt>Sobra para você</dt><dd>${brl(r.lucro)} <small>(${pct(r.margem)})</small></dd></div></dl>`;
    }

    // Simulação com preço atual
    const p = lerNum('preco-atual');
    $('sim').innerHTML = Object.keys(CANAIS).map(k => {
      if (!p) return '';
      const d = decompor(p, k, ent, opc);
      const neg = d.lucro < 0;
      return `<div class="sim${neg ? ' neg' : ''}"><span>${CANAIS[k].nome}</span><b>${neg ? '−' : ''}${brl(Math.abs(d.lucro))}</b><small>${neg ? 'prejuízo' : 'lucro'} · ${pct(d.margem)}</small></div>`;
    }).join('');
  }

  document.addEventListener('input', e => { if (e.target.closest('form, .simular')) desenhar(); });
  $('mlFixo').addEventListener('change', desenhar);
  $('lista').addEventListener('click', e => {
    const b = e.target.closest('.canal'); if (!b) return;
    escolhido = b.dataset.canal; desenhar();
  });
  document.querySelectorAll('[data-imposto]').forEach(b => b.addEventListener('click', () => {
    document.querySelectorAll('[data-imposto]').forEach(x => x.setAttribute('aria-checked', x === b));
    const v = b.dataset.imposto;
    $('l-imposto').classList.toggle('oculto', v !== 'outro');
    if (v === 'outro') { $('imposto').focus(); imposto = lerNum('imposto'); } else { imposto = +v; }
    desenhar();
  }));
  $('imposto').addEventListener('input', () => { imposto = lerNum('imposto'); });
  desenhar();
})();
