"""Inline, dependency-free playback panels for recorded L1 and generation runs."""

FLOW_CSS = """
.flow {margin:16px 0; padding:18px; border-radius:14px; border:1px solid var(--border);
       background:#fff; color:var(--navy); font-size:13px; font-variant-numeric:tabular-nums;}
.flow .row {display:flex; align-items:center; flex-wrap:wrap; gap:8px;}
.flow .heading {font-size:16px; font-weight:750; margin-right:auto;}
.flow button,.flow select {font:inherit; cursor:pointer; padding:4px 10px; color:var(--navy);
  border:1px solid var(--border); border-radius:7px; background:#fff; max-width:100%;}
.flow button:hover,.flow select:hover {background:var(--accent-soft); border-color:var(--ref);}
.flow button.play {background:var(--navy); color:white; min-width:64px;}
.flow button:disabled {opacity:.45; cursor:default;}
.flow .hint,.flow small {font-size:12px; color:var(--muted);}
.flow .note {padding:10px 14px; background:#F1F7F5; border-left:3px solid var(--ref);
             margin-top:12px; border-radius:4px 8px 8px 4px; overflow-wrap:anywhere;}
.flow .note.warn {background:#fff6e7; border-color:var(--warn);}
.flow .track {display:flex; gap:2px; height:72px; margin:14px 0 4px; padding:2px 0;
              align-items:end; overflow-x:auto; scrollbar-width:thin;}
.flow .track button {flex:1; min-width:4px; height:100%; padding:0; border:0; border-radius:2px;
                     background:#F3F4F4; display:flex; align-items:end;}
.flow .track i {display:block; width:100%; border-radius:2px;}
.flow .track button[aria-current=true] {outline:2px solid var(--navy); outline-offset:-1px;}
.flow .axis-labels {display:flex; justify-content:space-between; color:var(--muted); font-size:11px;}
.flow .stats {display:grid; grid-template-columns:repeat(auto-fit,minmax(105px,1fr)); gap:8px; margin:12px 0;}
.flow .stats div {border-left:2px solid #dfe9e8; padding-left:10px; min-width:0;}
.flow .stats b {display:block; font:700 17px/1.6 var(--mono); overflow-wrap:anywhere;}
.flow .probe {padding:14px 0 0; border-top:1px solid #E5E9E7; margin-top:12px;}
.flow .map-grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr)); gap:16px;}
.flow .map {margin-top:10px; min-width:0; overflow-wrap:anywhere;}
.flow canvas {display:block; width:100%; height:135px; margin:5px 0; cursor:crosshair; border-radius:5px;}
.flow .ramp {display:inline-block; width:76px; height:8px; border-radius:3px; margin:0 5px;
             background:linear-gradient(to right,#f1f4ef,#81c9b2,#176b55,#112b3a,#ed9948);}
.flow .leaders {display:flex; flex-wrap:wrap; gap:5px; margin-top:6px;}
.flow .leaders span {padding:2px 6px; border-radius:5px; background:#eef3f2; font:11px/1.7 var(--mono);}
.flow .stages {display:grid; margin-top:12px; gap:6px; grid-template-columns:repeat(auto-fit,minmax(min(132px,100%),1fr));}
.flow .stage {background:#f6f7f6; border:1px solid #e3e8e6; border-radius:9px; padding:9px; min-width:0;}
.flow .stage:last-child {background:#eff7f3; border-color:#cde6dc;}
.flow .stage strong {display:block; font-size:12px; margin-bottom:8px;}
.flow .candidate {position:relative; display:flex; justify-content:space-between; gap:4px;
   overflow:hidden; margin:3px 0; padding:3px 4px; border-radius:3px; font:12px/1.55 var(--mono);}
.flow .candidate i {position:absolute; inset:0; background:#cae4da;}
.flow .candidate.picked {outline:1px solid var(--ref); outline-offset:-1px;}
.flow .candidate span {z-index:1; white-space:pre; text-overflow:ellipsis; overflow:hidden;}
.flow .candidate span:last-child {flex-shrink:0;}
.flow .picked-token {font:700 15px/1.8 var(--mono); padding:3px 8px; color:var(--ref); background:var(--accent-soft);
   border-radius:6px; white-space:pre-wrap; overflow-wrap:anywhere;}
.flow .trace-tokens {display:flex; flex-wrap:wrap; gap:4px; max-height:118px; overflow:auto; margin:12px 0; padding:2px;}
.flow .trace-tokens button {font:12px/1.5 var(--mono); padding:3px 7px; overflow-wrap:anywhere; white-space:pre-wrap;}
.flow .trace-tokens button[aria-current=true] {outline:2px solid var(--navy); outline-offset:-1px; font-weight:800;}
.flow .trace-tokens button[data-changed=yes] {background:#fff0d2; border-color:#f0ca7e;}
.flow .trace-tokens button[data-changed=no] {background:#dff4e9; border-color:#b2dec9;}
.flow .trace-tokens button[data-changed=na] {background:#eee;}
.flow details {margin-top:10px; color:var(--muted); font-size:12px; overflow-wrap:anywhere;}
.flow summary {cursor:pointer; color:var(--ref); font-weight:650;}
.flow [hidden] {display:none;}
@media (max-width:600px){.flow{padding:10px;}.flow .heading{width:100%;}.flow .track{gap:1px;}}
"""

FLOW_JS = r"""
// Each panel owns a single cursor. Stop timers before switching history entries.
const flowTimers = new Set();
function stopFlows(){
  flowTimers.forEach(stop=>stop());
  flowTimers.clear();
}
function flowControls(){
  return '<button type="button" data-prev aria-label="上一步">‹</button>'+
         '<button type="button" class="play">播放</button>'+
         '<button type="button" data-next aria-label="下一步">›</button>';
}
function flowPlayer(root,items,start,draw){
  const prev=root.querySelector('[data-prev]'),next=root.querySelector('[data-next]'),play=root.querySelector('.play');
  const buttons=root.querySelectorAll('[data-jump]');
  let cursor=0,timer=null;
  function stop(){
    clearInterval(timer);timer=null;play.textContent='播放';flowTimers.delete(stop);
  }
  function show(index){
    buttons[cursor].removeAttribute('aria-current');
    cursor=clamp(index,0,items.length-1);
    const b=buttons[cursor],p=b.parentElement;
    b.setAttribute('aria-current','true');
    const r=b.getBoundingClientRect(),box=p.getBoundingClientRect();
    if(r.bottom>box.bottom || r.top<box.top)p.scrollTop+=r.top-box.top-box.height/2;
    if(r.right>box.right || r.left<box.left)p.scrollLeft+=r.left-box.left-box.width/2;
    prev.disabled=cursor===0;next.disabled=cursor===items.length-1;play.disabled=items.length<2;
    draw(items[cursor],cursor);
    if(next.disabled)stop();
  }
  function seek(i){stop();show(i);}
  buttons.forEach((b,i)=>{b.onclick=()=>seek(i);});
  prev.onclick=()=>seek(cursor-1);next.onclick=()=>seek(cursor+1);
  play.onclick=()=>{
    if(timer){stop();return;}
    if(next.disabled)show(0);
    play.textContent='暂停';flowTimers.add(stop);
    timer=setInterval(()=>{if(document.hidden||!root.isConnected)stop();else show(cursor+1);},850);
  };
  show(start);
  return {seek,stop,redraw:()=>draw(items[cursor],cursor)};
}
function flowStat(label,value){
  return `<div><small>${esc(label)}</small><b>${esc(value)}</b></div>`;
}
const probeLabels={attention_input:'注意力投影输入',ffn_input:'FFN / MoE 输入',block_output:'Block 输出'};
function renderLayerFlow(){
  const root=el('layer-flow'), layers=(R.l1_layers||[]).filter(l=>l.layer_idx>=0);
  root.innerHTML='';
  if(!layers.length)return;
  const sites=Object.keys(probeLabels).filter(key=>layers.some(l=>l.activation_profile?.[key]));
  const maxErr=Math.max(1e-8,...layers.map(l=>num(l.rel_l2)||0));
  const worst=layers.reduce((a,b)=>(num(a.rel_l2)??-1)>=(num(b.rel_l2)??-1)?a:b);
  let start=layers.findIndex(l=>l.is_first_divergence);
  if(start<0)start=layers.indexOf(worst);
  if(sites.length&&(!layers[start].activation_profile?.[sites[0]]?.ref||!layers[start].activation_profile?.[sites[0]]?.quant)){
    const pair=layers.findIndex(l=>l.activation_profile?.[sites[0]]?.ref&&l.activation_profile?.[sites[0]]?.quant);
    start=pair>=0?pair:layers.findIndex(l=>l.activation_profile?.[sites[0]]);
  }
  const bars=layers.map((l,i)=>{
    const h=l.rel_l2==null?3:Math.max(7,100*l.rel_l2/maxErr);
    const title='L'+l.layer_idx+' · cos '+fix(l.cos_sim,6)+' · 相对 L2 '+pct(l.rel_l2,2);
    return `<button type="button" data-jump title="${esc(title)}" aria-label="${esc(title)}"><i style="height:${h}%;background:${cosTier(l.cos_sim)}"></i></button>`;
  }).join('');
  const options=sites.map(k=>`<option value="${k}">${probeLabels[k]}</option>`).join('');
  root.innerHTML=`<div class="flow">
    <div class="row"><span class="heading">层间误差回放</span>
      <select aria-label="选择模型层" data-layer>${layers.map((l,i)=>`<option value="${i}">Layer ${esc(l.layer_idx)}</option>`).join('')}</select>
      ${flowControls()}</div>
    <div class="track">${bars}</div>
    <div class="axis-labels"><span>L${esc(layers[0].layer_idx)}</span><span>高度为累计相对 L2 · 颜色为余弦相似度</span><span>L${esc(layers[layers.length-1].layer_idx)}</span></div>
    <div class="stats"></div>
    <div class="row"><button data-worst>最大相对误差 · L${esc(worst.layer_idx)}</button>
      <button data-l2 hidden>查看本层 L2 子图</button><button data-logits hidden>查看最终 Logits →</button></div>
    ${sites.length?`<div class="probe"><div class="row"><b class="heading">激活分布</b>
      <select data-site aria-label="激活采集位置">${options}</select>
      <select data-scale aria-label="热图色标"><option value="all">跨层统一色标</option><option value="layer">当前层统一色标</option></select></div>
      <div class="row" data-highlights style="margin:10px 0"></div>
      <div data-maps></div></div>`:'<div class="note">这份报告没有激活统计。下次运行 L1 或 full 时开启 <code>--activation_profile</code> 可同时查看激活热图。</div>'}
    </div>`;
  const picker=root.querySelector('[data-layer]'),site=root.querySelector('[data-site]');
  const scale=root.querySelector('[data-scale]'),l2=root.querySelector('[data-l2]'),logits=root.querySelector('[data-logits]');
  if(R.logits?.token_positions?.length){logits.hidden=false;logits.onclick=()=>goto('logits-section');}
  const player=flowPlayer(root,layers,start,(l,i)=>{
    picker.value=String(i);
    const before=layers[i-1],adjacent=before&&l.layer_idx===before.layer_idx+1;
    const delta=adjacent&&num(before.cos_sim)!==null&&num(l.cos_sim)!==null?l.cos_sim-before.cos_sim:null;
    root.querySelector('.stats').innerHTML=flowStat('层输出 · cos',fix(l.cos_sim,6))+
      flowStat('较上一层 Δcos',delta===null?'—':(delta>0?'+':'')+fix(delta,6))+
      flowStat('相对 L2',pct(l.rel_l2,2))+flowStat('信噪比 dB',fix(l.snr,2));
    l2.hidden=!(R.l2_results||[]).some(x=>x.layer_idx===l.layer_idx);
    l2.onclick=()=>window.__selectL2(l.layer_idx);
    if(site)renderActivationMaps(root.querySelector('[data-maps]'),layers,l,site.value,scale.value==='all');
  });
  picker.onchange=()=>player.seek(Number(picker.value));
  root.querySelector('[data-worst]').onclick=()=>player.seek(layers.indexOf(worst));
  function highlights(){
    const target=root.querySelector('[data-highlights]');
    const rows=layers.map((l,i)=>({i,s:l.activation_profile?.[site.value]})).filter(x=>x.s);
    target.innerHTML=`<span class="hint">已记录 ${rows.length}/${layers.length} 层 · 定位高频通道</span>`;
    for(const side of ['ref','quant']){
      const ranked=rows.map(x=>({i:x.i,c:x.s[side]?.top_channels?.[0]})).filter(x=>x.c?.hits>=2)
        .sort((a,b)=>b.c.rate-a.c.rate);
      if(!ranked.length)continue;
      const select=document.createElement('select');
      select.setAttribute('aria-label',side+' 高频通道排序');
      select.add(new Option((side==='ref'?'Ref':'Quant')+' · 按命中率跳转',''));
      ranked.forEach(({i,c})=>select.add(new Option(`L${layers[i].layer_idx} · #${c.channel} · ${pct(c.rate)}`,i)));
      select.onchange=()=>{if(select.value!=='')player.seek(Number(select.value));select.value='';};
      target.appendChild(select);
    }
  }
  if(site){highlights();site.onchange=()=>{highlights();player.redraw();};scale.onchange=player.redraw;}
}
"""

FLOW_JS += r"""
function drawActivation(canvas,s,limit){
  const cells=s.heatmap,ny=cells.length,nx=cells[0].length;
  const stops=[[241,244,239],[129,201,178],[23,107,85],[17,43,58],[237,153,72]];
  canvas.width=nx*20;canvas.height=ny*16;
  const ctx=canvas.getContext('2d');
  cells.forEach((row,y)=>row.forEach((v,x)=>{
    const a=clamp(v/(limit||1),0,1)*4,i=Math.min(3,Math.floor(a));
    const rgb=stops[i].map((c,j)=>Math.round(c+(stops[i+1][j]-c)*(a-i)));
    ctx.fillStyle='rgb('+rgb.join(',')+')';ctx.fillRect(20*x,16*y,20,16);
  }));
  if(s.peak_abs>0){
    const x=Math.floor(s.peak_channel/s.channel_bin_size),y=Math.floor(s.peak_token/s.token_bin_size);
    ctx.lineWidth=2;ctx.strokeStyle='#fff';ctx.strokeRect(x*20+1,y*16+1,18,14);
    ctx.strokeStyle='#17202b';ctx.strokeRect(x*20+3,y*16+3,14,10);
  }
  const label=canvas.nextElementSibling,defaultLabel=label.textContent;
  canvas.onpointermove=e=>{
    const box=canvas.getBoundingClientRect();
    const y=clamp(Math.floor((e.clientY-box.top)*ny/box.height),0,ny-1);
    const x=clamp(Math.floor((e.clientX-box.left)*nx/box.width),0,nx-1);
    const range=(i,n,size)=>(i*n)+'–'+(Math.min((i+1)*n,size)-1);
    label.textContent='token '+range(y,s.token_bin_size,s.shape.length===2?s.shape[0]:s.shape[1])+
      ' · 通道 '+range(x,s.channel_bin_size,s.channels)+' · |x| 最大值 '+fix(cells[y][x],4);
  };
  canvas.onpointerleave=()=>{label.textContent=defaultLabel;};
}
function activationSide(s,side){
  const spaces={ref_native:'参考原生坐标',quant_native:'量化原生坐标',quant_rotated:'量化旋转坐标'};
  const title=`<b style="color:${C[side]}">${side==='ref'?'Ref':'Quant'}</b>`;
  if(!s||s.error)return `<div class="map">${title} · ${esc(s?.error||'未捕获该测点')}</div>`;
  const leaders=(s.top_channels||[]).map(c=>`<span title="最大绝对值 ${fix(c.peak_abs)}">#${esc(c.channel)} · ${esc(c.hits)}/${esc(s.tokens)}</span>`).join('');
  return `<div class="map">${title} · ${esc(spaces[s.space]||'坐标未记录')}
    <div class="hint">${esc(s.module)} · [${esc(s.shape.join(' × '))}] ${esc((s.dtype||'').replace('torch.',''))}</div>
    <canvas data-side="${side}" role="img" aria-label="${side} 激活热图，纵轴 token、横轴通道"></canvas>
    <div class="hint">纵轴 token ↓　横轴通道 →　方框标记峰值</div>
    <div class="stats">${flowStat('峰值（含符号）',fix(s.peak_value,4))}${flowStat('全局 RMS',fix(s.rms,4))}${flowStat('峰值 / RMS',fix(s.peak_over_rms,2)+'×')}</div>
    <div>峰值在 ${s.shape.length>2&&s.shape[0]>1?'batch '+esc(s.peak_batch)+' · ':''}token <b>${esc(s.peak_token)}</b> · 通道 <b>${esc(s.peak_channel)}</b>${s.peak_channel_coordinates?.length>1?' · 多轴坐标 ['+esc(s.peak_channel_coordinates.join(', '))+']':''} · 该通道超阈值 ${esc(s.peak_channel_hits)}/${esc(s.tokens)} 次</div>
    <div>共 ${esc(s.outlier_tokens)}/${esc(s.tokens)} 个 token、${esc(s.outlier_channels)}/${esc(s.channels)} 个通道超阈值</div>
    ${leaders?'<div class="hint">按命中频次排列的通道</div><div class="leaders">'+leaders+'</div>':''}</div>`;
}
function activationAdvice(layers,l,site,sides){
  const valid=Object.entries(sides).filter(([,s])=>s&&!s.error);
  if(!valid.length)return '缺少有效激活，先检查测点是否执行以及是否含有非有限值。';
  const mentions=valid.map(([k,s])=>[k,s.top_channels?.[0]]).filter(([,c])=>c&&c.hits>=2&&c.rate>=.2);
  const notes=[];
  if(mentions.length)notes.push(mentions.map(([k,c])=>(k==='ref'?'Ref':'Quant')+' 通道 '+esc(c.channel)+' 命中 '+pct(c.rate)).join('，')+'。');
  if(sides.ref?.outlier_tokens>0&&sides.quant?.outlier_tokens===0){
    notes.push('Quant 在自己的坐标下没有超阈值的 token。先对照同输入下的输出误差和最终 logits，确认尖峰减小是否带来了精度收益。');
  }else if(site==='attention_input'&&mentions.length){
    notes.push('用多条输入核对同一通道。若持续出现，优先在实际投影分支试 SmoothQuant，用同输入比较 Q/K/V 输出误差。保留共享残差输入。');
  }else if(site==='block_output'){
    const adjacent=[l.layer_idx-1,l.layer_idx+1].filter(n=>layers.some(a=>a.layer_idx===n&&
      valid.some(([side,s])=>s.outlier_tokens>0&&a.activation_profile?.block_output?.[side]?.outlier_tokens>0)));
    if(adjacent.length)notes.push('相邻层 '+adjacent.map(i=>'L'+i).join('、')+' 的同侧层输出也出现尖峰。先查归一化后的投影输入；若多层残差峰值持续影响量化，可在支持等价旋转的模型上对照 QuaRot，并验证反旋后误差。');
    else notes.push('Block 输出包含残差和上游误差。切到下一层的投影输入，核对尖峰在归一化后是否仍存在。');
  }else if(site==='ffn_input'){
    if(mentions.length)notes.push('核对专家实际接收的输入。若固定通道在多条样本中反复超阈值，可先测 FFN 输入 SmoothQuant。');
    notes.push('要评估 AWQ / SSZ，先固定输入，MoE 还需固定专家和路由权重，再关闭激活伪量化。若权重误差仍明显，可做 AWQ 式缩放搜索，再按格式核对 SSZ 支持范围。');
  }else if(valid.some(([,s])=>s.outlier_tokens)){
    notes.push('暂未看到高频固定通道。先定位峰值 token，在相同输入上开关激活伪量化，检查投影误差是否随之变化。');
  }else notes.push('当前测点没有超过筛查阈值的激活。若层间误差突增，优先用 L2 固定输入检查算子和路由。');
  return notes.join(' ');
}
function renderActivationMaps(root,layers,l,site,global){
  const sides=l.activation_profile?.[site]||{};
  if(!Object.keys(sides).length){
    root.innerHTML='<div class="note">L'+esc(l.layer_idx)+' 未采集这个测点。可切换测点或选择其他层。</div>';return;
  }
  const max=Math.max(0,...(global?layers:[l]).flatMap(x=>Object.values(x.activation_profile?.[site]||{}).map(s=>s.peak_abs||0)));
  const stat=Object.values(sides).find(s=>s.threshold);
  root.innerHTML=`<div class="row hint">分块最大 |x| · 0 <span class="ramp"></span> ${fix(max,3)}
      ${stat?' · 离群条件为 |x| &gt; '+esc(stat.threshold)+' × 该 token 的 RMS':''}</div>
    <div class="map-grid">${activationSide(sides.ref,'ref')}${activationSide(sides.quant,'quant')}</div>
    <div class="note"><b>建议验证　</b>${activationAdvice(layers,l,site,sides)}</div>
    <details><summary>怎么看采集位置和离群值</summary>
    注意力记录实际命中的查询投影或融合投影输入，观察点在激活伪量化 hook 之前。FFN 记录模块入口，无法代表每个专家的中间激活。
    各图在各自原生坐标中统计，旋转前后不能按相同通道号直接比较。峰值比使用全局 RMS，超阈值按每个 token 独立计算。
    多批次时每格取跨批次的最大绝对值，多路隐藏维按顺序展平。高频提示要求同一通道至少命中 2 次且占比 ≥20%。
    这些阈值只用于筛查。单条输入不能证明量化损失来源，也不能判断 C8 是否有问题。</details>`;
  root.querySelectorAll('canvas').forEach(c=>drawActivation(c,sides[c.dataset.side],max));
}
"""

FLOW_JS += r"""
function renderTraceOverview(root,o,traces){
  const rows=traces.map(run=>{
    const steps=run.trace.steps||[],observed=steps.filter(s=>s.lm_head_vs_pre_temperature);
    const changed=observed.filter(s=>!s.lm_head_vs_pre_temperature.equal);
    return `<tr><td>${run.model_kind==='ref'?'Ref':'Quant'} · ${esc(run.run_index)}</td>
      <td>${run.trace.do_sample==null?'—':run.trace.do_sample?'采样':'贪心'}</td>
      <td>${observed.length} / ${steps.length}</td><td>${observed.length?changed.length:'—'}</td>
      <td>${esc(changed[0]?.step??'—')}</td></tr>`;
  }).join('');
  root.innerHTML=`<div class="scope-banner weight"><div class="scope-kicker">BOUNDARY · TRANSFORMERS</div>
    <div class="scope-title">${esc(o.boundary_result||'未定界')}</div>
    <div class="scope-copy">以下只统计已内嵌的运行。温度缩放前的分数变化可能来自模型处理或重复惩罚，不能据此判断框架或量化权重有误。</div>
    <a href="#logits-section">逐步查看实际选词 →</a></div>
    <div class="grid cols-2"><div class="card"><h3>LM Head 与温度缩放前分数对比</h3>
      <div class="table-scroll"><table class="grid-tbl"><thead><tr><th>运行</th><th>策略</th><th>可比 / 记录</th><th>变化步数</th><th>首次变化</th></tr></thead>
      <tbody>${rows}</tbody></table></div><div class="sub">没有温度算子时取首个采样过滤器前的分数。无过滤器时取最终分数。</div></div>
      <div class="card"><h3>模型与输入</h3><div class="kv"><span class="k">模型</span><span class="v">${esc(o.model_name)}</span>
      <span class="k">设备</span><span class="v">${esc(o.device_mode)}</span>
      <span class="k">Quant</span><span class="v">${esc(o.quant_model_path)}</span>
      ${o.ref_model_path?'<span class="k">Ref</span><span class="v">'+esc(o.ref_model_path)+'</span>':''}
      <span class="k">输入</span><span class="v input-preview">${esc(o.prompt)}</span></div></div></div>`;
}
function scoreDifference(d){
  if(!d)return '未能比较';
  if(d.equal)return '全词表一致';
  const changes=d.changed_count+' 项变化';
  const diff=d.max_abs_diff==null?'':'，最大绝对差 '+Number(d.max_abs_diff).toPrecision(5);
  return esc(changes+diff+(d.masked_count?'，含 '+d.masked_count+' 项掩码变化':''));
}
function traceToken(item){
  return item.token?.trim()?item.token:JSON.stringify(item.token||'')+' #'+item.token_id;
}
function renderSamplingStage(name,s,step){
  if(!s)return `<div class="stage"><strong>${name}</strong>未观测</div>`;
  const candidates=s.top.map(t=>{
    const label=t.token?.trim()?t.token:'ID '+t.id;
    const tip=t.token+' · ID '+t.id+' · 分数 '+fix(t.logit,6)+' · p '+pct(t.prob,4);
    return `<div class="candidate ${t.id===step.token_id?'picked':''}" title="${esc(tip)}">
      <i style="width:${pct(t.prob)}"></i><span>${esc(label)}</span><span>${pct(t.prob)}</span></div>`;
  }).join('');
  return `<div class="stage"><strong>${name}</strong>
    <small>所选分数 ${fix(s.selected_logit,4)}</small>
    <div>所选概率 <b>${pct(s.selected_prob,2)}</b></div>
    <small>${esc(s.finite_count)} 个有限值</small>
    ${candidates||'<div>概率不可用</div>'}</div>`;
}
function capCheck(cap){
  if(!cap)return '';
  const labels={consistent:'与配置公式相符',unchanged:'投影分数未变化，需核对实现',mismatch:'与单独施加 soft cap 的结果不同',indeterminate:'分数变化过小或观测不足'};
  const warn=['unchanged','mismatch'].includes(cap.status);
  return `<details class="note ${warn?'warn':''}" ${warn?'open':''}>
    <summary>Logits soft cap · s = ${esc(cap.cap)}　${esc(labels[cap.status]||'未知')}</summary>
    在重复惩罚和温度处理前，用 s × tanh(LM Head / s) 对照模型返回的全词表分数。
    预期最大改变量 ${fix(cap.expected_change,6)}，实测与公式最大差值 ${fix(cap.max_abs_diff,6)}。
    逐项容差为 1e-6 + ${fix(cap.rtol,7)} × |期望值|。
    其他输出缩放也会改变结果。部署侧需另取同一前缀的原始分数和采样前分数验证。</details>`;
}
function renderSamplingFlow(root,traces){
  const count=R.sampling_trace_count||traces.length;
  root.innerHTML=`<div class="flow"><div class="row"><span class="heading">采样链路回放 · Transformers</span>
    <select aria-label="选择采样记录">${traces.map((r,i)=>`<option value="${i}">${r.model_kind==='ref'?'Ref':'Quant'} · Run ${esc(r.run_index)}${r.badcase===true?' · 检测命中':''}</option>`).join('')}</select>
    </div><div data-trace></div>
    ${count>traces.length?`<div class="hint">内嵌 ${traces.length} / ${esc(count)} 条，优先显示检测命中的运行。全部记录见 boundary_runs.jsonl。</div>`:''}</div>`;
  let player;
  const target=root.querySelector('[data-trace]'),picker=root.querySelector('select');
  function switchRun(){
    if(player)player.stop();
    const run=traces[Number(picker.value)],trace=run.trace,steps=trace.steps||[];
    const warning=trace.warning?'<div class="note warn">'+esc(trace.warning)+'</div>':'';
    if(!steps.length){target.innerHTML=warning||'<div class="note">本次没有可对齐的生成步骤。</div>';return;}
    const before=trace.temperature_applied?'温度缩放前':((trace.processors||[]).some(p=>p.endsWith('LogitsWarper'))?'采样过滤前':'处理链末端');
    const diffs=steps.filter(s=>s.lm_head_vs_pre_temperature?.equal===false);
    const unknown=steps.filter(s=>!s.lm_head_vs_pre_temperature).length;
    const mode=trace.do_sample?'随机采样':'贪心生成';
    const temperature=trace.temperature_applied?'T = '+esc(trace.temperature):'未执行温度缩放';
    const parameters=[['top_k','Top-K'],['top_p','Top-P'],['repetition_penalty','重复惩罚']]
      .filter(([k])=>trace[k]!=null).map(([k,name])=>' · '+name+' '+esc(trace[k])).join('');
    const tokens=steps.map(s=>{
      const d=s.lm_head_vs_pre_temperature;
      return `<button data-jump data-changed="${!d?'na':d.equal?'no':'yes'}"
        title="第 ${esc(s.step)} 步 · ID ${esc(s.token_id)} · ${scoreDifference(d)}">${esc(traceToken(s))}</button>`;
    }).join('');
    target.innerHTML=`<div class="hint">${mode} · ${temperature}${parameters} · 已跟踪前 ${steps.length} 步（上限 ${esc(trace.requested_steps)}）</div>
      ${warning}<div class="row" style="margin-top:10px"><b>LM Head → ${before}</b>
      <span class="pill ok">一致 ${steps.length-diffs.length-unknown}</span><span class="pill warn">变化 ${diffs.length}</span>
      ${unknown?`<span class="pill muted">未观测 ${unknown}</span>`:''}
      ${diffs.length?'<button data-first>首个变化</button>':''}</div>
      <div class="trace-tokens">${tokens}</div>
      <div class="row">${flowControls()}<span data-current></span></div>
      <div data-step></div>
      <div class="hint">处理顺序　${esc((trace.processors||[]).join(' → ')||'没有额外分数处理器')}</div>
      <details><summary>为什么 LM Head 和采样前的分数可能不同</summary>
        LM Head 投影后，模型可能先缩放或裁剪分数。生成处理器还可能应用重复惩罚或禁用部分 token。
        ${trace.temperature_applied?'温度缩放会将分数除以 T，之后还可能执行 Top-K、Top-P 过滤。':'本次没有温度算子，对比点取首个 warper 前；若没有 warper，则取处理链的最终分数。'}
        一致性按各阶段实际记录的全词表 FP32 分数逐项判断。图中概率使用 CPU 对每个阶段的分数单独做 softmax，仅展示前五名和所选 token。贪心策略直接选最大分数。
        位置从 0 开始，指生成 token 在完整序列中的下标。此处只追踪 Transformers，分数变化本身不代表量化异常。</details>`;
    player=flowPlayer(target,steps,0,s=>{
      const d=s.lm_head_vs_pre_temperature,st=s.stages,example=d?.example;
      target.querySelector('[data-current]').innerHTML=`第 <b>${esc(s.step)}</b> 步　位置 ${esc(s.position)}　实际选中
        <span class="picked-token">${esc(traceToken(s))}</span> ID ${esc(s.token_id)}`;
      const stages=[['lm_head','LM Head'],['model_logits','模型返回'],['pre_temperature',before]];
      if(trace.temperature_applied)stages.push(['post_temperature','温度缩放后']);
      stages.push(['final','最终分数']);
      target.querySelector('[data-step]').innerHTML=`<div class="note ${d&&!d.equal?'warn':''}">
        <b>LM Head → ${before}　${scoreDifference(d)}</b>
        ${example?`<div>${d.masked_count?'掩码变化示例':'最大差值对应'}　${esc(example.token)}（ID ${esc(example.id)}）　${fix(example.before,6)} → ${fix(example.after,6)}</div>`:''}
        <div>投影 → 模型返回　${scoreDifference(s.lm_head_vs_model_logits)}　·　模型返回 → ${before}　${scoreDifference(s.model_logits_vs_pre_temperature)}</div></div>
        ${capCheck(s.softcap)}
        <div class="stages">${stages.map(([key,title],i)=>renderSamplingStage((i+1)+' · '+title,st[key],s)).join('')}</div>
        <div class="hint">绿色描边为所选 token。悬停查看 token ID、分数和概率。${st.final?.top?.length?(st.final.top[0].id===s.token_id?'本步选中最终 Top‑1。':'本步选中其他候选。'):''}</div>`;
    });
    if(diffs.length)target.querySelector('[data-first]').onclick=()=>player.seek(steps.indexOf(diffs[0]));
  }
  picker.onchange=switchRun;
  switchRun();
}
"""
