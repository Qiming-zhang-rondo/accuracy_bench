// Offline report shell. A run's facts and the selected drill-down are independent.
const runList=window.__REPORTS__||[R], archive=window.__SIDEBAR__||[];
let activeRun=0;
function icon(name,size=16){
  const paths={
    copy:'M9 9h11v12H9z M5 15H3V3h11v2',print:'M6 9V3h12v6 M6 18H3V9h18v9h-3 M6 14h12v7H6z M17 11h1',
    chart:'M3 4v16h18 M7 15l4-5 4 3 6-8',layers:'M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5',
    graph:'M8 3h8v5H8z M12 8v5 M5 16v-3h14v3 M2 16h6v5H2z M16 16h6v5h-6z',
    split:'M3 6h5c4 0 4 12 8 12h5 M18 15l3 3-3 3 M3 18h5c4 0 4-12 8-12h5 M18 3l3 3-3 3',
    run:'M5 4l15 8-15 8z',file:'M5 3h10l4 4v14H5z M9 12h6 M9 16h4 M14 3v5h5',arrow:'M4 12h16m-6-6 6 6-6 6',
    bars:'M4 19V9m5 10V4m5 15v-7m5 7V7',pause:'M8 5v14M16 5v14',check:'M4 13l5 5L20 6',
    info:'M12 11v5m0-9v.5 M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0',target:'M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0 M8 12a4 4 0 1 0 8 0 4 4 0 1 0-8 0',
    search:'M16 16l5 5 M3 10.5a7.5 7.5 0 1 0 15 0 7.5 7.5 0 1 0-15 0',
    download:'M12 3v12 M6 10l6 6 6-6 M4 17v4h16v-4'
  };
  return `<svg aria-hidden="true" width="${size}" height="${size}" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`;
}
function modeOf(r){
  return (r.run_mode||((r.l1_layers||[]).length?((r.l2_results||[]).length?'full':'l1'):
    r.l2_results?.length?'l2':r.overview?.boundary_result||r.sampling_traces?.length?'boundary':'report')).toUpperCase();
}
function lmHeadStatus(head){
  if(typeof head?.activation_applied!=='boolean')return '';
  return head.activation_applied?'LM Head 输入量化已执行':'LM Head 输入量化未执行';
}
function scopeLabel(o,head){
  const scope=({weight_plus_activation_qdq:'权重 + 激活 QDQ',weight_only:'仅权重'})[o.comparison_scope]||'口径未记录';
  const status=lmHeadStatus(head);
  return status?'Decoder '+scope+' · '+status:scope;
}
const layerName=id=>id==null?'—':'L'+id;
const fmtCount=n=>n==null?'—':Number(n).toLocaleString('en-US');
function renderSidebar(){
  const filter=el('filter-mode'),search=el('search-runs');
  [...new Set(archive.map(r=>r.run_mode))].forEach(m=>filter.add(new Option(m,m)));
  el('sidebar-list').innerHTML=archive.map((r,i)=>{
    const mode=r.run_mode||'REPORT',st=r.run_status||'';
    const tone=st.indexOf("INCONCLUSIVE")>=0?'warn':/INVALID|FAILED/.test(st)?'bad':'';
    const meta=[r.first_div!=null?'首个候选 L'+r.first_div:'',r.logits_positions?fmtCount(r.logits_positions)+' 个位置':'',tone?st:''].filter(Boolean);
    return `<button class="sidebar-item" data-idx="${i}" oncontextmenu="return __openHistoryMenu(event,${i})">
      <span class="si-ts"><b class="si-badge mode mode-${esc(mode.toLowerCase())}">${esc(mode)}</b>${esc(r.ts)}</span>
      <span class="si-model" title="${esc(r.model_name)}">${esc(r.model_name||r.dir)}</span>
      <span class="si-meta ${tone}">${esc(meta.join(' · ')||r.boundary)}</span></button>`;
  }).join('');
  const rows=Array.from(document.querySelectorAll('.sidebar-item'));
  rows.forEach((e,i)=>e.onclick=()=>window.__switchReport(i));
  function filterList(){
    let count=0;
    const q=search.value.trim().toLowerCase();
    archive.forEach((r,i)=>{
      const visible=(!filter.value||r.run_mode===filter.value)&&[r.model_name,r.dir,r.ts,r.run_mode].join(' ').toLowerCase().includes(q);
      rows[i].hidden=!visible;
      if(visible)count++;
    });
    el('archive-total').textContent=count+' / '+archive.length;
  }
  search.oninput=filter.onchange=filterList;
  filterList();
}
function initWorkspace(){
  document.querySelectorAll('.ab-symbol').forEach(n=>n.innerHTML=`<svg viewBox="0 0 32 32" width="32" height="32" aria-hidden="true"><path fill="#55debd" d="M2 24 14 3h5L7 24z"/><path fill="#b6f7e8" d="M10 24 20 7l10 17h-6l-4-7-4 7z"/></svg>`);
  el('copy-summary').innerHTML=icon('copy')+'复制诊断摘要';
  el('copy-summary').onclick=e=>copyReportText(diagnosisText(),e.currentTarget);
  el('print-report').innerHTML=icon('print')+'打印';
  el('print-report').onclick=()=>window.print();
  if(archive.length){
    el('archive').hidden=false;
    document.body.classList.add('with-history');
    renderSidebar();
  }
  window.__switchReport=(idx,initial=false)=>{
    if(!runList[idx])return;
    activeRun=idx;R=window.__REPORT__=runList[idx];
    document.querySelectorAll('.sidebar-item').forEach((b,i)=>{
      b.classList.toggle('active',idx===i);b.setAttribute('aria-current',idx===i?'page':'false');
    });
    if(!initial)window.scrollTo({top:0,behavior:'instant'});
    boot();
    if(initial&&location.hash) {
      const dest=el(location.hash.slice(1));
      if(dest&&!dest.hidden)dest.scrollIntoView({behavior:'instant'});
    }
  };
  window.__switchReport(Math.max(0,runList.indexOf(R)),true);
}
function showModule(name,visible){
  const id=name+'-section';
  el(id).hidden=!visible;
  document.querySelector('a[data-target="'+id+'"]').hidden=!visible;
}
function prepareWorkspace(){
  const o=R.overview||{},mode=modeOf(R),sampling=!!R.sampling_traces?.length;
  const model=o.model_name||o.quant_model_path?.split('/').pop()||'精度对齐报告';
  const ev=R.model_evidence||{}, input=ev.input||{}, arch=ev.quant||{};
  el('run-title').textContent=model;document.title=model+' · Accuracy Bench';
  el('mode-badge').textContent=mode;
  const ts=archive[activeRun]?.ts||window.__REPORT_TS__||'';
  el('run-ts').textContent=ts.replace(/^(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)\d\d$/,'$1-$2-$3 $4:$5');
  const head=ev.execution?.lm_head;
  const facts=[arch.model_type||ev.ref?.model_type,mode==='BOUNDARY'?(o.boundary_issue_mode==='intermittent'?'现场回放':'生成定界'):scopeLabel(o,head),
    mode==='BOUNDARY'?lmHeadStatus(head):null,
    input.token_count?fmtCount(input.token_count)+' tokens':null,ev.execution?.dtype,o.device_mode,
    ev.execution?.prefill_parallel?'Prefill '+ev.execution.prefill_parallel.toUpperCase():null];
  el('run-context').innerHTML=facts.filter(Boolean).map(v=>'<span>'+esc(v)+'</span>').join('');
  const headOnly=head?.probe&&!sampling&&!R.logits?.token_positions?.length;
  const names={overview:'诊断概览',architecture:'模型架构',compare:'跨运行对照',l1:'L1 逐层',l2:'L2 子图',logits:sampling?'采样链路':headOnly?'LM Head':'Logits',badcase:'生成对比',evidence:'运行证据'};
  const navicons=['target','graph','split','layers','bars','chart','run','file'];
  Object.keys(names).forEach((k,i)=>document.querySelector('[data-target="'+k+'-section"]').innerHTML=icon(navicons[i],15)+names[k]);
  const log=el('logits-section');
  log.querySelector('h2').textContent=sampling?'生成分数与采样链路':headOnly?'LM Head 输出层诊断':'Logits 分布与候选词';
  log.querySelector('.sec-desc').textContent=sampling?'按真实生成步骤核对 LM Head、模型返回、温度与采样过滤。':headOnly?'':'比较同一位置的预测分布。高余弦仍可能伴随排名变化。';
  showModule('l1',R.l1_layers?.length);showModule('l2',R.l2_results?.length);
  showModule('logits',sampling||R.logits?.token_positions?.length||o.logits_error||headOnly);
  showModule('badcase',R.inference_compare);
  showModule('compare',false);
}
function jumpLayer(idx,site){
  const root=el('layer-flow'),picker=root.querySelector('[data-layer]'),probe=root.querySelector('[data-site]');
  const i=(R.l1_layers||[]).filter(l=>l.layer_idx>=0).findIndex(l=>l.layer_idx===idx);
  if(picker&&i>=0){
    picker.value=String(i);picker.onchange();
    if(site&&probe&&[...probe.options].some(o=>o.value===site)){probe.value=site;probe.onchange();}
    goto('layer-flow');
  }else if(!el('l2-section').hidden)goto('l2-section');
}
function focusLogit(p){
  if(p==null||!R.logits?.token_positions?.length){goto('logits-section');return;}
  logitsRankFilter=0;logitsRangeStart=null;logitsRangeEnd=null;
  const ps=allLogitsPositions();
  if(!ps.includes(p)){goto('logits-section');return;}
  logitsRangeStart=ps[0];logitsRangeEnd=ps[ps.length-1];logitsSelectedPosition=p;
  renderVirtualPositions(false);selectLogicalPosition(p);scrollVirtualToPosition(p);goto('logits_topk');
}
function visitEvidence(a){
  if(a.target==='l1'&&a.layer!=null)return jumpLayer(a.layer);
  if(a.target==='l2'&&a.layer!=null)return window.__selectL2(a.layer);
  if(a.target==='logits'&&a.position!=null)return focusLogit(a.position);
  const id=a.target+'-section';goto(el(id)&&!el(id).hidden?id:'evidence-section');
}
function diagnosticMetrics(){
  const ins=R.insights||{},l=ins.layers||{},g=ins.logits||{},p=ins.patch||{},t=ins.trace||{},o=R.overview||{};
  const out=[],add=(label,value,sub,target,accent='')=>out.push({label,value,sub,target,accent});
  if(l.count){
    add('最大相邻降幅',layerName(l.drop_layer),'Δcos  '+fix(l.delta_cos,5),{target:'l1',layer:l.drop_layer},'amber');
    add('峰值相对 L2',pct(l.peak_l2,2),'最后观测 '+layerName(l.last_layer)+'  ·  '+pct(l.last_l2,2),{target:'l1',layer:l.peak_layer});
  }
  if(p.layer!=null&&!l.count){
    add('输入恢复率',pct(p.input_recovery),'L'+p.layer+' · 替换本层输入',{target:'l2',layer:p.layer});
    add('子图恢复率',pct(p.recovery),p.name||'未记录',{target:'l2',layer:p.layer});
    if(p.experts_flip!=null)add('专家翻转率',pct(p.experts_flip),'在当前输入下',{target:'l2',layer:p.layer});
    add('基线相对 L2',pct(R.l2_results.find(r=>r.layer_idx===p.layer)?.base_l2,2),'L'+p.layer+' · 替换前',{target:'l2',layer:p.layer});
  }
  if(g.count){
    if(!l.count)add('对比位置',fmtCount(g.count),'有效 Top-1 '+fmtCount(g.compared),{target:'logits'});
    if(g.compared)add('Top-1 一致率',pct(1-g.flips/g.compared,1),g.flips+' / '+g.compared+' 处翻转',{target:'logits',position:g.first_flip},'teal');
    if(g.max_kl!=null)add('最大 KL',fix(g.max_kl,4),'P'+g.max_kl_position+'  ·  '+g.kl_direction,{target:'logits',position:g.max_kl_position},'indigo');
    if(!l.count&&g.focus_position!=null)add('优先复核','P'+g.focus_position,'Top-K 重合 '+pct(g.focus_overlap),{target:'logits',position:g.focus_position},'amber');
  }
  const probe=R.model_evidence?.execution?.lm_head?.probe;
  if(Number.isFinite(probe?.patch_recovery)){
    add('LM Head 替换恢复率',pct(probe.patch_recovery),
        'Logits 相对 L2 '+pct(probe.baseline_rel_l2,2)+' → '+pct(probe.patch_rel_l2,2),
        {target:'logits'},probe.patch_recovery<0?'amber':'teal');
  }
  if(t.runs){
    add('内嵌运行',String(t.runs),'已记录 '+(R.sampling_trace_count||t.runs)+' 次',{target:'logits'});
    add('可比步骤',String(t.compared),'LM Head → 采样处理',{target:'logits'});
    add('模型输出变化',fmtCount(t.model_changes),'投影 → 模型返回',{target:'logits'});
    add('处理器变化',fmtCount(t.processor_changes),'模型返回 → 温度前',{target:'logits'});
  }
  if(!out.length&&o.boundary_result){
    const x=R.model_evidence?.execution||{};
    for(const [side,run] of [['Quant',x.quant_runs],['Ref',x.ref_runs]]){
      if(run?.completed_runs)add(side+' 复测',run.completed_runs+' 次','命中 '+fmtCount(run.badcase_runs)+' 次 · 未定 '+fmtCount(run.inconclusive_runs),{target:'badcase'});
    }
    if(R.inference_compare?.first_divergence_pos!=null)add('首个输出差异','P'+R.inference_compare.first_divergence_pos,'生成 token 位置',{target:'badcase'});
  }
  return out;
}
function diagnosisText(){
  const i=R.insights||{},input=R.model_evidence?.input||{};
  const lines=['## '+modeOf(R)+' · '+(R.overview?.model_name||'精度诊断'),i.headline,i.summary,
    ...diagnosticMetrics().map(m=>'- '+m.label+'  '+m.value+'  '+m.sub),
    ...i.actions.map(a=>'- '+a.label+'  '+a.detail),...i.limits];
  if(input.sha256)lines.push('输入 SHA-256  '+input.sha256);
  if(R.model_evidence?.execution?.kv_cache_quant_verified===false)lines.push('未验证部署侧 KV 缓存量化。');
  return lines.filter(Boolean).join('\n');
}
function renderOverview(){
  const i=R.insights,metrics=diagnosticMetrics(),root=el('overview');
  const parts=metrics.map((m,n)=>`<button class="kpi ${m.accent}" data-metric="${n}"><span>${esc(m.label)}${icon('arrow',14)}</span><strong>${esc(m.value)}</strong><small>${esc(m.sub)}</small></button>`);
  const first=i.actions[0];
  root.innerHTML=`<div class="finding ${esc(i.tone)}">
    <div class="mark">${icon(i.tone==='invalid'?'info':'chart',21)}</div><div class="reading"><h2>${esc(i.headline)}</h2><p>${esc(i.summary)}</p></div>
    <button class="btn" id="open-evidence">${esc(first?.label||'核对证据')} ${icon('arrow',14)}</button></div>
    ${parts.length?'<div class="metrics">'+parts.join('')+'</div>':''}`;
  root.querySelectorAll('[data-metric]').forEach(b=>b.onclick=()=>visitEvidence(metrics[+b.dataset.metric].target));
  el('open-evidence').onclick=()=>first?visitEvidence(first):goto('evidence-section');
  if(first)el('open-evidence').title=first.detail;
}
function prepareActions(){
  const root=el('next-actions'),i=R.insights;
  root.innerHTML=(i.actions.length?'<h3>建议验证</h3>':'')+i.actions.map((a,n)=>`<button class="step"><b>0${n+1}</b><span><strong>${esc(a.label)}</strong>${esc(a.detail)}</span>${icon('arrow')}</button>`).join('')+
    i.limits.map(s=>'<div class="limit">'+icon('info')+esc(s)+'</div>').join('');
  root.querySelectorAll('.step').forEach((e,n)=>e.onclick=()=>visitEvidence(i.actions[n]));
}


function lmHeadProbeCard(head,cached){
  const p=head?.probe;
  if(!p)return '';
  const rows=[
    ['权重误差','Ref 头 → 反量化 Quant 头',p.weights],
    ['激活增量','Quant 头输入量化前 → 量化后',p.activation],
    ['输出头合计','Ref 头 → 实际 Quant 头',p.combined]
  ].filter(([, ,v])=>v&&[v.rel_l2,v.cosine,v.top1_flips].some(Number.isFinite));
  if(!rows.length&&!p.skipped_reason)return '';
  const pos=i=>Number.isInteger(i)?'P'+i:'—';
  const info=[cached?'来自 L1 缓存':null,head.weight_type,lmHeadStatus(head),
    p.positions?fmtCount(p.positions)+' 个位置':null,
    Number.isInteger(p.first_position)&&Number.isInteger(p.last_position)
      ?pos(p.first_position)+' – '+pos(p.last_position):null].filter(Boolean);
  const table=rows.length?`<div class="table-scroll"><table class="grid-tbl">
      <thead><tr><th>固定 Quant 末端输入</th><th>对照 → 测试</th><th>相对 L2</th><th>余弦相似度</th><th>Top-1 翻转数</th><th>首次翻转</th></tr></thead>
      <tbody>${rows.map(([label,pair,v])=>`<tr><td>${label}</td><td>${pair}</td><td>${pct(v.rel_l2,3)}</td>
      <td>${fix(v.cosine,7)}</td><td>${fmtCount(v.top1_flips)}</td>
      <td>${pos(v.first_flip_position??(v===p.combined?p.first_flip_position:null))}</td></tr>`).join('')}</tbody>
    </table></div>`:'';
  const recovery=Number.isFinite(p.patch_recovery)?`<div class="limit">${icon('split')}<div>
    <b>换回 Ref 输出头 · 恢复 ${pct(p.patch_recovery)}</b>　保留 Quant 上游计算，移除输出头输入量化并换用 Ref 权重。
    与完整 Ref logits 的相对 L2 从 ${pct(p.baseline_rel_l2,3)} 变为 ${pct(p.patch_rel_l2,3)}。${p.patch_recovery<0?'负值表示替换后总误差反而增大。':''}</div></div>`:'';
  return `<div class="scope-banner" id="lm-head-probe">
    <h3>LM Head · 同输入对照</h3><small>${esc(info.join(' · '))}</small>
    ${table?'<p class="sec-desc">固定 Quant 侧送入输出头的 hidden state，逐项比较词表 logits。各行的相对 L2 以左侧为基准，不能相加。</p>'+table:''}
    ${recovery}${p.skipped_reason?'<div class="scope-note">'+esc(p.skipped_reason)+'</div>':''}</div>`;
}
function fieldList(rows){
  return '<dl class="facts">'+rows.filter(([k,v])=>v!==undefined&&v!==null&&v!=='').map(([k,v])=>
    '<dt>'+esc(k)+'</dt><dd>'+esc(typeof v==='boolean'?(v?'是':'否'):typeof v==='object'?JSON.stringify(v):v)+'</dd>').join('')+'</dl>';
}
function renderEvidence(){
  const o=R.overview||{},ev=R.model_evidence||{},x=ev.execution||{},q=ev.quant||{},input=ev.input||{},cap=o.captured_replay||{};
  const architecture=(side,label)=>{
    if(!side||!Object.keys(side).length)return '';
    return '<div><h3>'+label+'</h3>'+fieldList([
      ['来源',side.source],['模型类型',side.model_type],['文本类型',side.text_model_type],['层数',side.num_hidden_layers],['隐藏维度',side.hidden_size],
      ['词表',side.vocab_size],['注意力头',side.num_attention_heads],['KV 头',side.num_key_value_heads],
      ['专家',side.num_experts],['每 token 激活',side.num_experts_per_tok],['窗口',side.sliding_window],
      ['PLE 层',side.ple_layers],['PLE 词表声明',side.ple_table_formats?.join(' / ')],
      ['Engram 层',side.engram_layer_ids],['KV 来源层',side.kv_source_layer_ids],['索引来源层',side.index_source_layer_ids],
      ['候选来源层',side.candidate_source_layer_id],['AttnRes 分块',side.attn_res_block_size],['mHC 路数',side.hc_mult],
      ['索引 Top-K',side.index_topk],['权重格式',side.weight_format],
      ['Attention 依据',side.attention_source],['FFN 依据',side.ffn_source],['soft cap',side.final_logit_softcapping],
      ['配置 dtype',side.config_dtype],['专家 dtype',side.expert_dtype],['权重量化声明',side.quant_method],
      ['描述符格式',side.quant_formats?.join(' / ')],['格式来源',side.quant_formats_source]
    ])+'</div>';
  };
  const boundary=modeOf(R)==='BOUNDARY';
  const sw=R.insights.coverage||{},window=sw.window;
  const coverage=window&&input.token_count!=null?
    `输入 ${fmtCount(input.token_count)} tokens，${input.token_count>window?'已超过':'未超过'}窗口 ${fmtCount(window)}。这里只核对前缀长度，未验证后续解码和真实缓存淘汰。`:'';
  const partition=sw.before&&sw.after?`<div class="table-scroll"><table class="grid-tbl"><thead><tr><th>滑窗覆盖 · 按预测位置分段</th><th>采集位置数</th><th>Top-1 翻转数 / 有效位置数</th><th>平均 KL</th></tr></thead><tbody>
    ${[sw.before,sw.after].map((s,j)=>`<tr><td>${j?'P ≥ ':'P &lt; '}${fmtCount(window)}</td><td>${fmtCount(s.count)}</td><td>${s.compared?s.flips+' / '+s.compared:'—'}</td>
    <td>${fix(s.mean_kl,5)}${s.kl_count?' ('+s.kl_count+' 个位置)':''}</td></tr>`).join('')}</tbody></table></div>
    <small>按固定输入的绝对位置统计。窗口前后内容不同，差值不能直接归因于缓存量化。</small>`:'';
  const rows=[
    ['归档状态',R.run_status],['定界结果',o.boundary_result],['L0 检查',x.l0_status],['L0 摘要',x.l0_summary],
    ['Ref',o.ref_model_path],['Quant',o.quant_model_path],['设备',o.device_mode],['计算类型',x.dtype],
    ['对比模式',x.compare_mode],['Prefill',x.prefill_parallel],['框架',x.framework_name],
    ['权重执行',o.quant_method||x.quant_method],['量化标记',o.quant_format],['旋转参数',x.rotation_requested],
    ['LM Head 权重',x.lm_head?.weight_type],['LM Head 激活请求',x.lm_head?.mode],
    ['LM Head 实测 QDQ',x.lm_head?.activation_applied],['LM Head 激活类型',x.lm_head?.activation_type],
    ['LM Head 权重键',x.lm_head?.weight_key],['头输入 QDQ 调用次数',x.lm_head?.calls],
    ['头输入 QDQ 设备',x.lm_head?.qdq_device],['头输入 QDQ 精度',x.lm_head?.qdq_dtype],
    ['头输入 scale',x.lm_head?.input_scale],['头输入 offset',x.lm_head?.input_offset],
    ['LM Head 说明',x.lm_head?.reason],
    ['激活 QDQ 请求',x.activation_quant_requested],['激活类型',o.activation_quant_type],['后端请求',o.activation_quant_backend],
    ['分组大小',o.activation_quant_group_size],['L2 缓存有 ID',x.l2_tokens_verified],['L2 激活回放',x.l2_activation_replay],
    ['模型结构差异',ev.disagreements?.join(' / ')],['框架对比',cap.verdict],
    ['现场完整词表',cap.has_full_logits],['首次偏差',cap.first_mismatch_position],['缺失指标',cap.missing_metrics],['错误',x.error],
    ['诊断候选',o.first_divergence_layer==null?undefined:layerName(o.first_divergence_layer)],
    ['阈值首穿',o.first_threshold_crossing_layer==null?undefined:layerName(o.first_threshold_crossing_layer)],
    ['干预边界',o.best_repair_point],['候选算子',o.source_candidate],['命中注入点',o.ground_truth_hit]
  ];
  const batchInfo=b=>b ? `Prefill ${b.prefill_tokens} tokens · Decode ${b.decode_steps} 步`
    +(b.decode_steps ? ` · ${b.cached_steps} 步传入缓存 · 每步最多 ${b.max_decode_tokens} tokens` : '') : undefined;
  const coverageHint=`<div class="limit">${icon('info')}<div><b>KV Cache · 未验证部署侧量化</b>　${esc(coverage)}
    固定 Q/K/V 与位置，再分别对照 C16、C8。核对缓存字节、Q/K 分组、QFA 的 P 量化与 scale_alg、V scale。滑窗和全局层需分开测，保留窗口前后各一段输入。</div></div>`;
  const soft=R.sampling_traces?.flatMap(r=>r.trace?.steps||[]).map(s=>s.softcap).filter(Boolean)||[];
  const known=soft.filter(s=>s.status==='consistent').length,suspect=soft.filter(s=>['mismatch','unchanged'].includes(s.status)).length;
  el('evidence').innerHTML=`${boundary?'':renderScopeBanner(o)}
    <div id="next-actions"></div>${coverageHint}${partition}
    ${boundary?`<div class="limit">${icon('info')}<div><b>采样前处理</b>　${soft.length?'模型返回与 soft cap 公式相符 '+known+' 步，需复核 '+suspect+' 步，证据不足 '+(soft.length-known-suspect)+' 步。':'没有可核对的 soft cap 逐步观测。'}固定首个分歧前缀，对照部署侧 LM Head 与模型返回值，再检查重复惩罚、温度和候选过滤。</div></div>`:''}
    ${(x.limitations||[]).map(s=>'<div class="limit">'+icon('info')+esc(s)+'</div>').join('')}
    <div class="fact-grid"><div><h3>本次运行</h3>${fieldList(rows)}</div>
    <div><h3>输入与复现</h3>${fieldList([['输入类型',input.source||o.input_mode],['模板设置',input.chat_template_mode],['套用模板',input.template_applied],
      ['长度',input.token_count??cap.input_token_count],['ID 哈希格式',input.hash_format],['SHA-256',input.sha256||'未记录，无法据此确认同一前缀'],
      ['多份 ID 冲突',input.mismatch],['最大生成长度',x.max_new_tokens],['每批并发',x.concurrency],['计划次数',x.num_runs],
      ['Quant 运行',x.quant_runs],['Ref 运行',x.ref_runs],['Quant 首批',batchInfo(x.quant_first_batch)],['Ref 首批',batchInfo(x.ref_first_batch)],
      ['Quant 生成参数',x.quant_generation_kwargs],['Ref 生成参数',x.ref_generation_kwargs]])}
      ${o.prompt?`<h3>归档输入</h3><pre class="input-preview">${esc(o.prompt)}</pre>`:''}</div>
      ${architecture(ev.ref,'Ref · 模型配置')+architecture(ev.quant,'Quant · 模型配置')}</div>
    ${R.sampling_traces?.length?'<details><summary>按运行查看分数变化</summary><div id="trace-evidence"></div></details>':''}`;
  if(el('trace-evidence'))renderTraceOverview(el('trace-evidence'),o,R.sampling_traces);
  prepareActions();
}
function renderWorkspace(){
  const probe=lmHeadProbeCard(R.model_evidence?.execution?.lm_head,modeOf(R)==='L2');
  if(probe){
    const root=el('logits');
    if(!R.sampling_traces?.length&&!R.logits?.token_positions?.length&&!R.overview?.logits_error)root.replaceChildren();
    root.insertAdjacentHTML('afterbegin',probe);
  }
  renderOverview();renderArchitecture();renderComparisons();renderEvidence();
}
