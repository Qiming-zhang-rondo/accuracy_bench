// Same checkpoint / different requests answers a different question from
// holding actual IDs fixed across recipes. Never silently substitute prompt text.
function validLayerRun(r){
  return r.insights?.layers?.valid>0&&!['FAILED','INVALID_RUN'].includes(r.run_status)&&
    r.insights?.tone!=='invalid'&&!r.model_evidence?.input?.mismatch&&r.overview?.ref_model_path;
}
function sameRecipe(a,b){
  const x=a.overview,y=b.overview,e=a.model_evidence||{},f=b.model_evidence||{};
  if(!x.quant_model_path||!x.comparison_scope||x.comparison_scope==='unknown')return false;
  const fields=['ref_model_path','quant_model_path','quant_method','comparison_scope','activation_quant_enabled',
    'activation_quant_type','activation_quant_backend','activation_quant_group_size'];
  return fields.every(k=>x[k]===y[k])&&['dtype','rotation_requested'].every(k=>e.execution?.[k]===f.execution?.[k])&&
    ['weight_type','activation_applied','activation_type'].every(k=>e.execution?.lm_head?.[k]===f.execution?.lm_head?.[k]);
}
function samePrefix(a,b){
  const x=a.model_evidence?.input,y=b.model_evidence?.input;
  return !!(x?.sha256&&y?.sha256&&x.hash_format&&x.hash_format===y.hash_format&&x.token_count===y.token_count&&
    x.sha256===y.sha256&&a.overview.ref_model_path===b.overview.ref_model_path);
}
function renderComparisons(){
  const root=el('run-comparison');
  root.innerHTML='';
  if(!validLayerRun(R))return;
  const peers=runList.map((r,i)=>({r,i})).filter(({r,i})=>i!==activeRun&&validLayerRun(r));
  let batch=peers.filter(({r})=>sameRecipe(R,r));
  const ab=peers.filter(({r})=>samePrefix(R,r));
  if(batch.every(({r})=>samePrefix(R,r)))batch=[];
  if(!batch.length&&!ab.length)return;
  showModule('compare',true);
  root.innerHTML=`<div class="pane-head"><div><h2>跨运行对照</h2><small>检查低谷能否在多次运行中复现，或固定输入验证方案变化。</small></div>
    <select id="group-kind" aria-label="跨运行对照方式">${batch.length?'<option value="batch">同模型 · 逐层分布</option>':''}
      ${ab.length?'<option value="pair">同输入 ID · 方案对照</option>':''}</select></div><div id="group-view"></div>`;
  const draw=()=>{
    const container=el('group-view');
    if(el('group-kind').value==='pair')renderPair(container,ab);
    else renderBatch(container,[{r:R,i:activeRun},...batch]);
  };
  el('group-kind').onchange=draw;draw();
}
function renderPair(root,peers){
  root.innerHTML=`<label class="line-control">基线报告 <select aria-label="选择对照基线">
    ${peers.map(({r,i})=>`<option value="${i}">${esc(archive[i]?.ts)} · ${esc(r.overview.model_name)}</option>`).join('')}</select></label><div class="pair-detail"></div>`;
  const picker=root.querySelector('select');
  const change=()=>{
    const base=runList[+picker.value],a=base.insights,b=R.insights;
    const rows=[];
    const row=(label,x,y,fmt=fmtNumber)=>{
      if(!Number.isFinite(x)||!Number.isFinite(y))return;
      rows.push(`<tr><td>${esc(label)}</td><td>${fmt(x)}</td><td>${fmt(y)}</td><td>${y>x?'+':''}${fmt(y-x)}</td></tr>`);
    };
    function fmtNumber(n){return fix(n,6);}
    const baseMap=new Map(base.l1_layers.filter(l=>l.layer_idx>=0).map(l=>[l.layer_idx,l.rel_l2]));
    const paired=R.l1_layers.filter(l=>l.layer_idx>=0&&Number.isFinite(l.rel_l2)&&Number.isFinite(baseMap.get(l.layer_idx))).map(l=>({k:l.layer_idx,from:baseMap.get(l.layer_idx),to:l.rel_l2}));
    if(paired.length){
      const end=paired.reduce((x,y)=>x.k>y.k?x:y);
      const changed=paired.reduce((x,y)=>Math.abs(x.to-x.from)>Math.abs(y.to-y.from)?x:y);
      row('最后共同测点 L'+end.k+' 相对 L2',end.from,end.to);
      if(end.k!==changed.k)row('变化最大 L'+changed.k+' 相对 L2',changed.from,changed.to);
    }
    const ps=base.logits,qs=R.logits;
    const aligned=ps?.position_mode==='prompt_prefill'&&qs?.position_mode===ps.position_mode&&
      !ps.display_sampled&&!qs.display_sampled&&ps.token_positions?.length>0&&
      ps.token_positions.length===qs.token_positions?.length&&ps.token_positions.every((v,i)=>v===qs.token_positions[i]);
    if(aligned){
      const n=ps.token_positions.length;
      if(a.logits.compared===n&&b.logits.compared===n)row('Top-1 翻转数',a.logits.flips,b.logits.flips,String);
      if(a.logits.kl_count===n&&b.logits.kl_count===n){
        row('平均 KL',a.logits.mean_kl,b.logits.mean_kl);row('最大 KL',a.logits.max_kl,b.logits.max_kl);
      }
    }
    root.querySelector('.pair-detail').innerHTML=`<div class="limit">${icon('check')}<span>两份输入 ID 哈希与 Ref 路径一致。请核对权重版本、激活和旋转设置，多个变量同时变化时无法单独归因。${aligned?'':'未确认完全相同的 prefill 位置，跳过分布差值。'}</span></div>
      <div class="table-scroll"><table class="grid-tbl"><thead><tr><th>指标</th><th>基线 · ${esc(scopeLabel(base.overview,base.model_evidence?.execution?.lm_head))}</th><th>当前 · ${esc(scopeLabel(R.overview,R.model_evidence?.execution?.lm_head))}</th><th>当前 − 基线</th></tr></thead><tbody>${rows.join('')||'<tr><td colspan="4">未找到可配对的测点</td></tr>'}</tbody></table></div>`;
  };
  picker.onchange=change;change();
}
function renderBatch(root,cohort){
  const seen=new Set(),runs=cohort.filter(({r})=>{
    const sha=r.model_evidence?.input?.sha256;
    if(!sha)return true;
    if(seen.has(sha))return false;
    seen.add(sha);return true;
  });
  const unknown=runs.length-seen.size;
  if(runs.length<2){root.innerHTML='<p class="limit">同配置下的已知输入 ID 完全重复，已去重。可选择同输入 ID 对照。</p>';return;}
  const groups=new Map();
  runs.forEach(({r})=>{
    const key=r.insights.layers.drop_layer;
    if(key!=null)groups.set(key,(groups.get(key)||0)+1);
  });
  const peaks=[...groups].sort((a,b)=>b[1]-a[1]||a[0]-b[0]);
  const samples=runs.slice(0,24);
  const recurring=frequentChannels(runs);
  const common=[...new Set(samples.flatMap(({r})=>r.l1_layers.map(l=>l.layer_idx).filter(k=>k>=0)))].sort((a,b)=>a-b);
  root.innerHTML=`<div class="limit">${icon('layers')}<span>按 Ref / Quant 路径与记录的量化设置分组，共 ${runs.length} 份。${unknown?unknown+' 份缺少 ID 指纹，不能确认输入是否独立。':'已按最终输入 ID 去重。'} 同路径不能保证权重文件未变。</span></div>
    <div class="band-summary">最大相邻降幅出现次数 ${peaks.slice(0,6).map(([id,n])=>`<strong>L${id} · ${n}</strong>`).join('')||'无有效降幅'}</div>
    <div class="heat-scroll"><div class="heat-table"></div></div>
    <small>逐层余弦　绿 ≥ 0.99　橙 ≥ 0.95　红 &lt; 0.95　灰色缺测。选择报告名切换运行，点击色块定位该层。${runs.length>24?'图中显示前 24 份，统计覆盖本组全部运行。':''}</small>`;
  if(recurring.length){
    const pane=document.createElement('div');
    const layers=[...new Set(recurring.map(c=>c.k))].sort((a,b)=>a-b);
    pane.innerHTML=`<div class="pane-head" style="margin-top:18px"><h3>多条输入重复出现的离群通道</h3>
      <select aria-label="按层查看重复离群通道"><option value="">全部层 · 命中前五</option>
      ${layers.map(k=>`<option value="${esc(k)}">Layer ${esc(k)}</option>`).join('')}</select></div>
      <div class="table-scroll"><table class="grid-tbl"><thead><tr><th>测点</th><th>坐标空间</th><th>通道</th><th>进入前五的输入 / 有效输入</th><th>入榜样本中的命中</th></tr></thead><tbody></tbody></table></div>
      <small>仅统计带输入指纹的记录。按测点、通道维数、坐标空间与筛查阈值分组。未进入前五的运行没有该通道的完整读数。</small>`;
    const select=pane.querySelector('select');
    const drawChannels=()=>{
      const rows=select.value?recurring.filter(c=>String(c.k)===select.value):recurring.slice(0,5);
      pane.querySelector('tbody').innerHTML=rows.map(c=>`<tr><td>L${esc(c.k)} · ${esc(probeLabels[c.site]||c.site)}</td><td>${esc(c.space)}</td><td>#${esc(c.ch)}</td><td>${c.n} / ${c.available}</td><td>${c.hits} / ${c.total} · ${pct(c.hits/c.total)}</td></tr>`).join('');
    };
    select.onchange=drawChannels;
    drawChannels();
    root.appendChild(pane);
  }
  const table=root.querySelector('.heat-table');
  table.style.minWidth=Math.max(540,common.length*5+270)+'px';
  table.innerHTML=`<div class="heat-labels"><span>运行</span><div><span>L${common[0]}</span><span>L${common[common.length-1]}</span></div><span>最大降幅</span><span>峰值 KL</span></div>`;
  samples.forEach(({r,i})=>{
    const row=document.createElement('div'),byId=new Map(r.l1_layers.map(l=>[l.layer_idx,l]));
    const title=r.overview.model_name||archive[i]?.dir;
    row.className='heat-row'+(r===R?' current':'');
    row.innerHTML=`<button class="heat-name" title="${esc(title)}">${esc(title)}</button><div class="heat-cells"></div>
      <span>${layerName(r.insights.layers.drop_layer)}</span><span>${fix(r.insights.logits.max_kl,3)}</span>`;
    row.querySelector('button').onclick=()=>window.__switchReport(i);
    const heat=row.querySelector('.heat-cells');
    heat.innerHTML=common.map(k=>{
      const v=byId.get(k)?.cos_sim;
      return `<button style="background:${v==null?'#dae2ec':cosTier(v)}" data-layer-id="${k}" title="L${k} · cos ${fix(v,6)}" aria-label="L${k} cos ${fix(v,6)}" ${v==null?'disabled':''}></button>`;
    }).join('');
    heat.onclick=e=>{if(e.target.dataset.layerId!=null){const k=Number(e.target.dataset.layerId);if(i!==activeRun)window.__switchReport(i);jumpLayer(k);}};
    table.appendChild(row);
  });
}



// Count repeated *listed* channels only. Missing Top-5 entries cannot be
// interpreted as zero hits. Prevent duplicate prompts and mixed coordinates.
function frequentChannels(runs){
  const counts=new Map(),coverage=new Map();
  for(const {r} of runs){
    if(!r.model_evidence?.input?.sha256)continue;
    for(const l of r.l1_layers||[]){
      for(const [site,sides] of Object.entries(l.activation_profile||{})){
        for(const [side,a] of Object.entries(sides)){
          if(!a?.space||!a?.module||!a.channels||a.error||!a.threshold||!a.tokens)continue;
          const group=JSON.stringify([l.layer_idx,site,side,a.module,a.space,a.channels,a.threshold]);
          coverage.set(group,(coverage.get(group)||0)+1);
          for(const c of a.top_channels||[]){
            const key=group+'#'+c.channel;
            const entry=counts.get(key)||{group,k:l.layer_idx,site,side,ch:c.channel,space:a.space,n:0,hits:0,total:0};
            entry.n++;entry.hits+=c.hits;entry.total+=a.tokens;
            counts.set(key,entry);
          }
        }
      }
    }
  }
  return [...counts.values()].filter(c=>c.n>=2)
    .sort((a,b)=>b.n-a.n||b.hits/b.total-a.hits/a.total)
    .map(c=>({...c,available:coverage.get(c.group)}));
}
