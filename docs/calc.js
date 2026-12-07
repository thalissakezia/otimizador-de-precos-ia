// Cálculo de preço e margem por canal de venda.
// Funções puras: usadas pela página (window.Calc) e pelos testes (node).
(function (raiz) {
  // Taxas conferidas em dezembro de 2026 em guias de vendedores que citam as
  // centrais de ajuda da Shopee e do Mercado Livre. Podem mudar: a página deixa
  // a pessoa editar comissão e tarifa.
  const CANAIS = {
    shopee: {
      nome: 'Shopee',
      detalhe: 'CNPJ, ou CPF com até 450 pedidos em 90 dias',
      faixas: [
        { ate: 8.99, comissao: 20, metade: true, fixo: 0 },
        { ate: 79.99, comissao: 20, fixo: 4.5 },
        { ate: 99.99, comissao: 14, fixo: 16 },
        { ate: 199.99, comissao: 14, fixo: 20 },
        { ate: Infinity, comissao: 14, fixo: 26 },
      ],
    },
    shopeeCpf: {
      nome: 'Shopee CPF',
      detalhe: 'CPF com mais de 450 pedidos em 90 dias (+R$ 3 por item)',
      faixas: [
        { ate: 8.99, comissao: 20, metade: true, fixo: 3 },
        { ate: 79.99, comissao: 20, fixo: 7.5 },
        { ate: 99.99, comissao: 14, fixo: 19 },
        { ate: 199.99, comissao: 14, fixo: 23 },
        { ate: Infinity, comissao: 14, fixo: 29 },
      ],
    },
    mlClassico: {
      nome: 'Mercado Livre Clássico',
      detalhe: 'Comissão de 10,5% a 14% conforme a categoria',
      comissaoEditavel: 12,
      faixas: mlFaixas,
    },
    mlPremium: {
      nome: 'Mercado Livre Premium',
      detalhe: 'Comissão de 13,5% a 19%, parcelado sem juros',
      comissaoEditavel: 17,
      faixas: mlFaixas,
    },
    direto: {
      nome: 'Venda direta',
      detalhe: 'WhatsApp, loja física ou site: só a taxa do cartão ou Pix',
      comissaoEditavel: 3,
      faixas: () => [{ ate: Infinity, comissao: null, fixo: 0 }],
    },
  };

  // Mercado Livre: custo fixo abaixo de R$ 79 só quando o envio é Flex ou por
  // conta própria (desde 02/03/2026). Coleta, Agência e Full não pagam.
  function mlFaixas(opc) {
    if (!opc.mlCustoFixo) return [{ ate: Infinity, comissao: null, fixo: 0 }];
    return [
      { ate: 12.49, comissao: null, metade: true, fixo: 0 },
      { ate: 18.99, comissao: null, fixo: 6.25 },
      { ate: 48.99, comissao: null, fixo: 6.65 },
      { ate: 78.99, comissao: null, fixo: 7.75 },
      { ate: Infinity, comissao: null, fixo: 0 },
    ];
  }

  function faixasDe(canal, opc) {
    const c = CANAIS[canal];
    const f = typeof c.faixas === 'function' ? c.faixas(opc) : c.faixas;
    const pct = (opc.comissao && opc.comissao[canal] != null) ? opc.comissao[canal] : c.comissaoEditavel;
    return f.map(x => ({ ...x, comissao: x.comissao == null ? pct : x.comissao }));
  }

  // Decompõe um preço de venda em custo, taxas, imposto e lucro.
  function decompor(preco, canal, ent, opc = {}) {
    const fx = faixasDe(canal, opc);
    const faixa = fx.find(f => preco <= f.ate + 1e-9);
    const custo = ent.custo + (ent.embalagem || 0) + (ent.frete || 0) + (ent.outros || 0);
    const comissao = preco * faixa.comissao / 100;
    const fixa = faixa.fixo + (faixa.metade ? preco / 2 : 0);
    const imposto = preco * (ent.imposto || 0) / 100;
    const lucro = preco - custo - comissao - fixa - imposto;
    return { preco, custo, comissao, fixa, taxas: comissao + fixa, imposto, lucro, margem: preco > 0 ? lucro / preco * 100 : 0, faixa };
  }

  // Menor preço que entrega a margem pedida (lucro / preço) no canal.
  // Como a tarifa fixa muda por faixa de preço, testa cada faixa e fica com o
  // primeiro preço que cabe na própria faixa.
  function precoIdeal(canal, ent, margem, opc = {}) {
    const fx = faixasDe(canal, opc);
    const custo = ent.custo + (ent.embalagem || 0) + (ent.frete || 0) + (ent.outros || 0);
    let piso = 0;
    for (const f of fx) {
      const divisor = 1 - (f.comissao + (ent.imposto || 0) + margem) / 100;
      if (divisor <= 0) { piso = f.ate; continue; }
      // Faixas em que a tarifa é metade do preço: essa metade entra no divisor.
      const div = f.metade ? divisor - 0.5 : divisor;
      if (div <= 0) { piso = f.ate; continue; }
      let p = (custo + f.fixo) / div;
      p = Math.ceil(p * 100) / 100;
      if (p < piso) p = Math.ceil((piso + 0.01) * 100) / 100;
      if (p <= f.ate + 1e-9) {
        const d = decompor(p, canal, ent, opc);
        if (d.margem >= margem - 0.05) return d;
      }
      piso = f.ate;
    }
    return null;
  }

  const api = { CANAIS, decompor, precoIdeal };
  if (typeof module !== 'undefined') module.exports = api; else raiz.Calc = api;
})(typeof window !== 'undefined' ? window : globalThis);
