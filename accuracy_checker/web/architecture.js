// Logical model map, not a kernel trace. Config describes modules; measurements
// stay attached to their own probe, run and layer even if a layer is absent.
const attentionName={kda:'KDA',gated_mla:'Gated MLA',gated_dsa:'Gated DSA',
  csa_ratio_1:'SWA + CSA 1:1',csa_ratio_2:'SWA + CSA 2:1',full_attention:'Full Attention',sliding_attention:'SWA',linear_attention:'Linear Attn',
  mla:'MLA',mla_dsa:'MLA + DSA',compressed_sparse_attention:'CSA',heavily_compressed_attention:'HCA',
  indexed_attention:'Indexed Attn'};
function graphData(){
  const ev=R.model_evidence||{},q=ev.quant||{};
  const arch=q.num_hidden_layers?q:ev.ref||{};
  const measured=new Map((R.l1_layers||[]).filter(l=>l.layer_idx>=0).map(l=>[l.layer_idx,l]));
  const patches=new Map((R.l2_results||[]).map(l=>[l.layer_idx,l]));
  const indices=new Set([...measured.keys(),...patches.keys()]);
  // Ignore arbitrary/invalid layer counts in external archive files.
  if(Number.isInteger(arch.num_hidden_layers)&&arch.num_hidden_layers<=2048){
    for(let i=0;i<arch.num_hidden_layers;i++)indices.add(i);
  }
  return {arch,indices:[...indices].sort((a,b)=>a-b),measured,patches,input:ev.input||{}};
}
function drawGraph(g,idx,selected){
  const {arch:a,measured,patches,input}=g,l=measured.get(idx),p=patches.get(idx),probes=l?.activation_profile||{};
  const attn=a.attention?.[idx],ffn=a.ffn?.[idx],moe=ffn==='moe'||ffn==='hash_moe'||p?.subgraphs?.some(s=>/experts|router/.test(s.name));
  const attnName=attn==='indexed_attention'&&a.model_type?.startsWith('qwen4')?'QSA':attentionName[attn]||attn||'Attention';
  const ffnName=moe?(ffn==='hash_moe'?'Hash MoE':'MoE'):(ffn==='dense'?'Dense FFN':'FFN');
  const logits=R.insights?.logits||{},trace=R.insights?.trace||{},sample=R.sampling_traces?.length;
  const head=R.model_evidence?.execution?.lm_head,probe=head?.probe;
  const headTip=[head?.weight_type,lmHeadStatus(head),
    probe?.combined?'同输入输出头误差 '+pct(probe.combined.rel_l2,3):null,
    Number.isFinite(probe?.patch_recovery)?'换回 Ref 头恢复 '+pct(probe.patch_recovery):null,
    probe?.skipped_reason].filter(Boolean).join(' · ');
  const emb=R.l1_layers?.find(r=>r.layer_idx===-1);
  const observed=s=>s?.ref?.tokens||s?.quant?.tokens;
  const patch=pattern=>p?.subgraphs?.filter(s=>pattern.test(s.name)&&s.patch_recovery!=null)||[];
  const ap=patch(/attn|attention/),fp=patch(/mlp|ffn|experts|moe/);
  const sweep=(site,name,pats)=>{
    const ref=probes[site]?.ref,q=probes[site]?.quant;
    const desc=[['Ref',ref],['Quant',q]].filter(([,s])=>s?.tokens).map(([label,s])=>label+' 峰值 / RMS '+fix(s.peak_over_rms,2)+'× · '+s.outlier_tokens+'/'+s.tokens+' 个 token 超阈值');
    if(pats.length)desc.push(pats.map(s=>s.name+' 恢复 '+pct(s.patch_recovery)).join('，'));
    if(!desc.length)desc.push('该层没有这一测点的激活或替换实验。');
    return desc.join('　');
  };
  const prior=ids=>Array.isArray(ids)?ids.filter(i=>Number.isInteger(i)&&i<=idx).at(-1):null;
  const kv=prior(a.kv_source_layer_ids),index=prior(a.index_source_layer_ids);
  const shared=attn?.startsWith('csa_ratio_')?[
    kv!=null?'压缩 KV 来自 L'+kv:'',
    index!=null?'索引来自 L'+index:'',
    Number.isInteger(a.candidate_source_layer_id)&&idx>=a.candidate_source_layer_id?
      '启用候选裁剪时使用 L'+a.candidate_source_layer_id+' 的候选块':'',
  ].filter(Boolean):[];
  if((attn==='gated_dsa'||shared.length)&&a.index_topk)shared.push('索引 Top-K '+fmtCount(a.index_topk));
  const subA=kv!=null&&index!=null&&shared.length?'KV L'+kv+' · 索引 L'+index:attn==='gated_dsa'&&a.index_topk?'Top-K '+fmtCount(a.index_topk):attn==='kda'?'线性注意力':attn==='sliding_attention'&&a.sliding_window?'窗口 '+fmtCount(a.sliding_window):a.num_attention_heads&&a.num_key_value_heads?a.num_attention_heads+' Q · '+a.num_key_value_heads+' KV':observed(probes.attention_input)?'已采集输入':'投影与聚合';
  const subF=moe&&a.num_experts_per_tok&&a.num_experts?'选 '+a.num_experts_per_tok+' / '+a.num_experts:moe?'路由与专家':observed(probes.ffn_input)?'已采集输入':'前馈计算';
  const nodes=[
    {label:'Token IDs',desc:input.token_count?fmtCount(input.token_count)+' tokens':'输入序列',kind:'ids',has:input.sha256,
      tip:input.sha256?'已记录最终 token 序列的 SHA-256。核对两次运行的输入指纹后再比较。':'缺少最终 token 指纹。相同文本经不同模板渲染后可能得到不同 ID。',target:'evidence'},
    {label:'Embedding',desc:a.hidden_size?'d = '+fmtCount(a.hidden_size):'词嵌入',kind:'embed',has:emb?.cos_sim!=null,
      tip:emb?.cos_sim!=null?'嵌入对齐 cos '+fix(emb.cos_sim,7)+'，相对 L2 '+pct(emb.rel_l2,3)+'。检查旋转时注意比较坐标。':'本次未单独记录嵌入对齐数据。',target:'evidence'},
    {label:attnName,desc:subA,kind:'attn',has:observed(probes.attention_input)||ap.length,
      tip:[...shared,sweep('attention_input',attnName,ap)].join('　'),site:'attention_input',target:observed(probes.attention_input)?'l1':ap.length?'l2':'evidence'},
    {label:ffnName,desc:subF,kind:'moe',has:observed(probes.ffn_input)||fp.length,
      tip:sweep('ffn_input',ffnName,fp),site:'ffn_input',target:observed(probes.ffn_input)?'l1':fp.length?'l2':'evidence'},
    {label:'Block 输出',desc:l?.rel_l2!=null?'L2 '+pct(l.rel_l2,2):p?.base_l2!=null?'基线 '+pct(p.base_l2,2):'Hidden state',kind:'out',has:l?.cos_sim!=null||p?.base_l2!=null,
      tip:l?'cos '+fix(l.cos_sim,6)+'　相对 L2 '+pct(l.rel_l2,2)+'　SNR '+fix(l.snr,2)+' dB'+(observed(probes.block_output)?'　'+sweep('block_output','',[]):''):p?'输入替换恢复 '+pct(p.input_recovery)+'　子图干预边界 '+(p.impact_boundary||'未确定'):'本层没有单独记录的输出对齐数据。',site:'block_output',target:l?'l1':p?'l2':'evidence'},
    {label:'LM Head',desc:head?.activation_applied?'输入 QDQ':logits.count?fmtCount(logits.count)+' 个位置':a.vocab_size?'V = '+fmtCount(a.vocab_size):'词表投影',kind:'head',has:logits.count||trace.compared||probe||head?.activation_applied,
      tip:headTip||(logits.count?'末层之后的词表结果。'+(logits.max_kl!=null?'优先复核 P'+logits.max_kl_position+'，KL '+fix(logits.max_kl,5)+'。':'仅依据已记录的候选与排名复核。'):trace.compared?'逐步对照模型输出与投影值，核查 final_logit_softcapping。':'本次没有可比的词表分数。'),target:logits.count||trace.compared||probe?'logits':'evidence'},
    {label:sample?'选词':'预测分布',desc:sample?'采样链路':logits.count?'Top-K':'未采集',kind:'prob',has:sample||logits.compared,
      tip:sample?'展示 Transformers 处理器执行顺序和最终所选 token。':logits.count?'固定输入下的位置预测不等同于实际逐步生成。':'未采集实际选择或分布。',target:sample||logits.count?'logits':'evidence'}
  ];
  const xs=[69,205,359,505,651,805,941];
  const glyph=[
    '<path d="M-11 -6h4m-4 0v12h4m18-12H7m4 0v12H7M-3 0h1M2 0h1"/>',
    [-8,0,8].map(x=>[-6,0,6].map(y=>`<rect x="${x-1}" y="${y-1}" width="2" height="2"/>`).join('')).join(''),
    '<path d="M-10 -7 10 7M-10 7 10-7M-10 0H10M-10-7H10M-10 7H10"/><path stroke-width="3" stroke-dasharray="1 6" d="M-10-7V8M10-7V8"/>',
    moe?'<path d="M-10 0H-5L4-7H10M-5 0H10M-5 0 4 7H10"/><path stroke-width="4" stroke-dasharray="1 6" d="M10-7V8"/>':'<path d="m-10-4 10-4 10 4-10 4zM-10 0l10 4 10-4M-10 4l10 4 10-4"/>',
    '<path d="M-12 0h5l4-7L2 8l4-8h6"/>','<path d="M-10-7h3L7 0  -7 7h-3m0-7H11m-3-3 3 3-3 3"/>',
    '<path stroke-width="3" d="M-10 7V1M-5 7V-7M0 7V-3M5 7V0M10 7V3"/>'
  ];
  const labels=nodes.map((n,j)=>{
    const v=n.has?'measured':'missing';
    return `<g transform="translate(${xs[j]},92)" data-node="${j}" tabindex="0" role="button" aria-pressed="${j===selected}" aria-label="${esc(n.label+' · '+n.desc)}" class="part ${v}">
      <rect x="-56" y="-40" width="112" height="80" rx="10"/><circle cx="43" cy="-28" r="3"/>
      <g stroke="currentColor" stroke-width="1.5" transform="translate(0,-19)" fill="none" stroke-linecap="round" stroke-linejoin="round">${glyph[j]}</g>
      <text y="7" font-size="${n.label.length>12?11:13}" font-weight="650">${esc(n.label.slice(0,16))}</text><text y="26" font-size="11" class="subtext">${esc(n.desc)}</text></g>`;
  }).join('');
  const paths=xs.slice(1).map((x,i)=>`<path d="M${xs[i]+56} 92H${x-59}" marker-end="url(#arrow)"/>`).join('');
  const pleFormats=a.ple_formats_by_layer?.[idx]||[];
  const pleLabel=pleFormats.length===1?'PLE · '+pleFormats[0]:'PLE';
  const label='Decoder  /  L'+idx+(a.ple_layers?.includes(idx)?'   + '+pleLabel:'')
    +(a.engram_layer_ids?.includes(idx)?'   + Engram':'')+(a.attn_res_block_size?'   · AttnRes':'');
  const svg=`<svg id="network" xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 1010 166" role="group" aria-label="模型逻辑结构">
    <defs><marker id="arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0 6 3 0 6Z" fill="#8499b0"/></marker></defs>
    <rect x="285" y="10" width="440" height="145" fill="#edf4fc" stroke="#c8d9ee" stroke-dasharray="5 3" rx="15"/>
    <text x="305" y="35" fill="#335575" font-size="13" font-weight="650">${esc(label)}</text>
    <text x="701" y="35" fill="#536e90" text-anchor="end" font-size="11">${esc(a.num_hidden_layers?fmtCount(a.num_hidden_layers)+' 层':'已记录 '+g.indices.length+' 层')}</text>
    <g stroke="#8499b0" fill="none" stroke-width="1.4">${paths}</g>${labels}</svg>`;
  return {svg,nodes};
}
function renderArchitecture(){
  const g=graphData(),{arch,indices,measured,patches}=g, root=el('architecture');
  root.innerHTML='';showModule('architecture',indices.length);
  if(!indices.length)return;
  const ins=R.insights.layers||{},start=[ins.drop_layer,ins.peak_layer,R.insights.patch?.layer].find(n=>indices.includes(n));
  let cursor=Math.max(0,indices.indexOf(start)),selected=measured.size||patches.size?4:2,timer=null;
  const count=t=>arch.attention?.filter(x=>x===t).length;
  const types=Object.keys(attentionName).filter(t=>count(t));
  const description=arch.source||'历史测点视图 · 未记录配置，层内模块仅作示意';
  const label=t=>t==='indexed_attention'&&arch.model_type?.startsWith('qwen4')?'QSA':attentionName[t];
  const palette=['#2a76b8','#29a994','#7865be','#a57347','#758a99'];
  const color=t=>palette[types.indexOf(t)]||'#c7d3e1';
  const legend=types.map(t=>`<span style="--cat:${color(t)}">${label(t)} × ${count(t)}</span>`).join('');
  const schedule=types.length>1?indices.map((k,i)=>{
    const t=arch.attention[k],title='L'+k+' · '+(label(t)||'未标注')+(arch.engram_layer_ids?.includes(k)?' · Engram':'');
    return `<button data-slot="${i}" aria-label="${esc(title)}" title="${esc(title)}" style="--cat:${color(t)}"></button>`;
  }).join(''):'';
  const ceiling=Math.max(1e-8,...indices.map(i=>measured.get(i)?.rel_l2||patches.get(i)?.base_l2||0));
  const bars=indices.map((k,i)=>{
    const l=measured.get(k),err=l?.rel_l2??patches.get(k)?.base_l2;
    return `<button data-idx="${i}" aria-label="L${k} 相对 L2 ${pct(err,2)}" title="L${k} · ${esc(arch.attention?.[k]||'')} · 相对 L2 ${pct(err,2)}">
      <i style="height:${err==null?6:Math.max(7,err/ceiling*100)}%;background:${l?.cos_sim!=null?cosTier(l.cos_sim):err==null?'#dbe3ec':'#6476ad'}"></i></button>`;
  }).join('');
  root.innerHTML=`<div class="pane-head"><div><h2>模型架构</h2><small>${esc(description)}</small></div>
    <div class="transport"><select aria-label="架构图当前层">${indices.map((k,i)=>`<option value="${i}">Layer ${k}</option>`).join('')}</select>
    <button data-back aria-label="上一层">‹</button><button class="primary" data-animate></button><button data-after aria-label="下一层">›</button>
    <button data-export aria-label="导出当前架构 SVG" title="导出当前架构 SVG">${icon('download')}</button></div></div>
    <div class="net-scroll"><div data-diagram></div></div>
    <div class="inspector"></div>
    ${legend?'<div class="attn-legend">注意力类型'+legend+'</div>':''}
    ${schedule?'<div class="attn-strip" aria-label="按注意力类型浏览层">'+schedule+'</div>':''}
    <div class="rail" aria-label="按层选择">${bars}</div>
    <div class="rail-axis"><span>L${indices[0]}</span><span>${measured.size?'高度 · 相对 L2　 色阶 · 层输出余弦':patches.size?'蓝色为已测基线误差':'按配置顺序浏览层'}　 ·　灰色未测</span><span>L${indices[indices.length-1]}</span></div>
    <div class="graph-key"><span>实心点有观测</span><span>空心点无观测</span>点击节点查看证据。逻辑图省略残差、归一化及部分并行支路。</div>`;
  const at=s=>root.querySelector(s),picker=at('select'),diagram=at('[data-diagram]'),info=at('.inspector'),play=at('[data-animate]');
  if(indices.length===1||!measured.size&&!patches.size){
    at('.rail').hidden=true;at('.rail-axis').hidden=!schedule;
    if(schedule)at('.rail-axis').children[1].textContent='按配置顺序浏览层';
  }
  if(indices.length===1)at('[data-back]').hidden=at('[data-after]').hidden=play.hidden=true;
  const rows=['.rail','.attn-strip'].map(at).filter(r=>r&&!r.hidden);
  const rowButtons=rows.map(row=>row.querySelectorAll('button'));
  function paint(focus=false){
    const idx=indices[cursor], graph=drawGraph(g,idx,selected), node=graph.nodes[selected];
    picker.value=String(cursor);at('[data-back]').disabled=cursor===0;at('[data-after]').disabled=cursor===indices.length-1;
    play.disabled=indices.length<2;
    diagram.innerHTML=graph.svg;
    diagram.querySelectorAll('[data-node]').forEach((part,j)=>{
      part.onclick=()=>{stop();selected=j;paint(true);};
      part.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();part.onclick();}};
    });
    if(focus)diagram.querySelector('[aria-pressed="true"]').focus({preventScroll:true});
    info.innerHTML=`<b>${esc(node.label)}</b><span>${esc(node.tip)}</span><button>${({l1:'查看本层',l2:'查看替换实验',logits:'查看分数',evidence:'核对配置'})[node.target]} ${icon('arrow',14)}</button>`;
    at('.inspector button').onclick=()=>{stop();if(node.target==='l1')jumpLayer(idx,node.site);else visitEvidence({target:node.target,layer:idx});};
    rows.forEach((rail,j)=>{
      rail.querySelector('[aria-current]')?.removeAttribute('aria-current');
      const b=rowButtons[j][cursor];b.setAttribute('aria-current','true');
      if(b.offsetLeft<rail.scrollLeft||b.offsetLeft+b.offsetWidth>rail.scrollLeft+rail.clientWidth)rail.scrollLeft=b.offsetLeft-rail.clientWidth/2;
    });
  }
  function stop(){
    clearInterval(timer);timer=null;flowTimers.delete(stop);
    play.innerHTML=icon('run',14)+'播放';root.classList.remove('playing');
  }
  function move(n){stop();cursor=clamp(n,0,indices.length-1);paint();}
  rowButtons.forEach(buttons=>buttons.forEach((b,i)=>b.onclick=()=>{
    if(b.hasAttribute('data-slot'))selected=2;
    move(i);
  }));
  picker.onchange=()=>move(+picker.value);at('[data-back]').onclick=()=>move(cursor-1);at('[data-after]').onclick=()=>move(cursor+1);
  play.onclick=()=>{
    if(timer)return stop();
    if(cursor===indices.length-1)move(0);
    play.innerHTML=icon('pause',14)+'暂停';root.classList.add('playing');flowTimers.add(stop);
    timer=setInterval(()=>{if(document.hidden)return stop();cursor++;paint();if(cursor===indices.length-1)stop();},800);
  };
  at('[data-export]').onclick=()=>{
    const clone=at('#network').cloneNode(true);
    clone.setAttribute('width','1212');clone.setAttribute('height','199');
    const keys=['fill','stroke','stroke-width','text-anchor','font-size','font-family','font-weight'];
    const source=at('#network').querySelectorAll('*');
    clone.querySelectorAll('*').forEach((n,i)=>{
      const css=getComputedStyle(source[i]);for(const k of keys)n.setAttribute(k,css.getPropertyValue(k));
      n.removeAttribute('tabindex');n.removeAttribute('role');
    });
    const blob=new Blob([new XMLSerializer().serializeToString(clone)],{type:'image/svg+xml'});
    const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='architecture-L'+indices[cursor]+'.svg';a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };
  move(cursor);
}
