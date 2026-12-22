"use strict";
const $=id=>document.getElementById(id);
const controls=[
  ["ia","A 侧输入",1.8], ["ib","B 侧输入",1.8], ["beta","互抑强度 β",1.5],
  ["g","神经适应 g",.9], ["gamma","资源消耗 γ",1.2],
  ["sigma","噪声强度 σ",.25], ["gap","撤去 B（秒）",2]
];
const params={};
let result, seed=42, frame, current=6000;
const canvas=document.querySelector('canvas'), ctx=canvas.getContext("2d");
const colors=["#295ed5","#db622d"];
const left=36, span=()=>canvas.clientWidth-left-9;
const X=t=>left+t*span()/18000;

function draw(){
  if(!result || !canvas.clientWidth) return;
  const w=canvas.clientWidth,h=canvas.clientHeight,r=window.devicePixelRatio||1;
  canvas.width=w*r; canvas.height=h*r;
  ctx.scale(r,r);
  ctx.font="12px Segoe UI, sans-serif";
  const {trace,start,end,events}=result;
  const slow=+$("var").value;
  for(const [col,top,bottom] of [[0,14,h*.40],[slow,h*.69,h-30]]){
    const Y=v=>bottom-v*(bottom-top);
    ctx.textAlign="right"; ctx.textBaseline="middle"; ctx.lineWidth=1;
    for(const tick of [0,.5,1]){
      ctx.fillStyle="#617389"; ctx.fillText(tick.toFixed(1),left-9,Y(tick));
      ctx.fillStyle="#e3eaf3";ctx.fillRect(left,Y(tick),span(),1);
    }
    if(start!==null){
      ctx.fillStyle="#fce5b3a6";
      ctx.fillRect(X(start),top,X(Math.min(end,18000))-X(start),bottom-top);
    }
    for(let i=0;i<=18;i+=3){
      ctx.fillStyle="#ecf0f6";ctx.fillRect(X(i*1000),top,1,bottom-top);
    }
    for(let j=0;j<2;j++){
      ctx.beginPath();ctx.strokeStyle=colors[j];ctx.lineWidth=2.2;ctx.lineJoin="round";
      for(let i=0;i<=18000;i+=4) ctx.lineTo(X(i),Y(trace[i][col+j]));
      ctx.stroke();
    }
  }
  ctx.textAlign="center";
  for(let i=0;i<=18;i+=3){
    ctx.fillStyle="#617389";ctx.fillText(i===18?"18 s":String(i),X(i*1000),h-12);
  }
  const top=Math.round(h*.495);
  const points=[0,...events,18000];
  for(let i=0;i<points.length-1;i++){
    const a=points[i],b=points[i+1],width=X(b)-X(a);
    const name=trace[a][6]===1?"A":"B";
    ctx.fillStyle=colors[name==="A"?0:1];
    ctx.fillRect(X(a),top,Math.max(1,width-1),17);
    ctx.fillStyle="#ccd5df";
    for(let k=a;k<b;k++) if(Math.abs(trace[k][0]-trace[k][1])<=.02) ctx.fillRect(X(k),top,1,17);
    if(width>20 && Math.abs(trace[(a+b)>>1][0]-trace[(a+b)>>1][1])>.02){
      ctx.fillStyle="white";ctx.fillText(name,(X(a)+X(b))/2,top+8);
    }
  }
  seek(current);
}

function seek(ms){
  current=Math.round(Math.max(0,Math.min(18000,ms)));
  $("cursor").style.left=X(current)+"px";
  $("time").value=current;$("clock").textContent=(current/1000).toFixed(2)+" s";
  const row=result.trace[current];
  const view=j=>"A "+row[j].toFixed(3)+"　 B "+row[j+1].toFixed(3);
  $("values").textContent=view(0); $("slowValues").textContent=view(+$("var").value);
}
function pause(){
  cancelAnimationFrame(frame);frame=null;$("play").textContent="▶ 播放";
}
$("play").onclick=()=>{
  if(frame) return pause();
  if(current>=18000) seek(0);
  let prev=performance.now(),time=current;
  $("play").textContent="Ⅱ 暂停";
  function play(now){
    time+=Math.max(0,now-prev)*parseFloat($("speed").value);prev=now;
    seek(time);
    if(current===18000) pause(); else frame=requestAnimationFrame(play);
  }
  frame=requestAnimationFrame(play);
};
$("time").oninput=()=>{pause();seek(+$("time").value)};
$("var").onchange=draw;
function scrub(e){pause();seek(18000*(e.clientX-canvas.getBoundingClientRect().left-left)/span())}
canvas.onpointerdown=scrub;
canvas.onpointermove=e=>{if(e.buttons===1)scrub(e)};
new ResizeObserver(draw).observe(canvas);

function update(){
  pause();
  result=simulate(params,seed);
  const {events,status,share,period,start,end}=result;
  $("status").textContent=status; $("count").textContent=events.length;
  $("period").textContent=period?period.toFixed(2)+" s":"—";
  $("share").textContent=(100*share).toFixed(1)+"%";
  $("seed").textContent="随机种子 "+seed;
  $("shuffle").disabled=!params.sigma;
  for(const button of document.querySelectorAll("[data-case]")){
    const item={...presets.normal,...presets[button.dataset.case]};
    button.classList.toggle("on",Object.keys(params).every(k=>params[k]===item[k]));
    button.setAttribute("aria-pressed",button.classList.contains("on"));
  }
  let tip="点击曲线或播放，观察适应量如何跟随活动变化。灰色区段表示两侧活动差不超过 0.02。";
  if(!period) tip="窗口中没有足够的交接来测量完整周期。灰色表示两侧接近，试试改变适应强度。";
  else if(params.sigma) tip="切换间隔随噪声波动。更换随机种子可检查同一参数下的另一条轨迹。";
  else if(params.ia!==params.ib) tip="比较蓝、橙主导段的宽度，观察输入差异如何改变两侧的占优时间。";
  else if(params.gamma) tip="观察活跃侧的资源消耗。试着只把 γ 或 g 调至零，看交替能否维持。";
  if(params.gap){
    tip=start===null?"第 4.5 秒后未观察到 A 接手，未触发撤去。":
      "阴影为撤去 B 恒定输入的时段，从 "+(start/1000).toFixed(3)+" s 到 "+(end/1000).toFixed(3)+" s。噪声和慢变量继续演化。";
  }
  $("tip").textContent=tip;draw();
}
for(const [key,name,max] of controls){
  const label=document.createElement("label");
  label.innerHTML='<span class="line">'+name+'<output></output></span><input type="range" min="0" step="0.01" max="'+max+'" id="'+key+'" aria-label="'+name+'">';
  $("sliders").append(label);
  $(key).oninput=()=>{params[key]=+$(key).value;label.querySelector("output").value=params[key].toFixed(2);update()};
}
function preset(name){
  Object.assign(params,presets.normal,presets[name]);
  for(const [k] of controls){
    $(k).value=params[k]; $(k).parentElement.querySelector("output").value=params[k].toFixed(2);
  }
  $("var").value=params.gamma?"4":"2";
  seed=42; current=6000;update();
}
$("reset").onclick=()=>preset("normal");
$("shuffle").onclick=()=>{seed++;update()};
for(const button of document.querySelectorAll("[data-case]")) button.onclick=()=>preset(button.dataset.case);
$("png").onclick=()=>{
  const sheet=document.createElement("canvas"), pen=sheet.getContext("2d");
  const w=canvas.clientWidth,h=canvas.clientHeight;
  sheet.width=2*(Math.max(w,540)+48);sheet.height=2*(h+166);pen.scale(2,2);
  const offset=(sheet.width/2-w)/2;
  pen.fillStyle="white";pen.fillRect(0,0,sheet.width,sheet.height);
  pen.drawImage(canvas,offset,101,w,h);
  pen.fillStyle="#172a45";pen.font="bold 18px sans-serif";
  pen.fillText("双眼竞争模拟   /   "+result.status,24,31);
  pen.font="14px sans-serif";
  pen.fillText("完整周期均值 "+$("period").textContent+"    切换 "+result.events.length+" 次    A 明显领先 "+$("share").textContent,24,58);
  pen.fillText("神经活动 u",offset,93);
  pen.fillText("主导段",offset,101+h*.47);
  pen.fillText($("var").selectedOptions[0].text,offset,101+h*.62);
  pen.fillText("输入 A "+params.ia+"   B "+params.ib+"    β "+params.beta+"    g "+params.g+"    γ "+params.gamma+"    σ "+params.sigma+"    种子 "+seed,24,h+122);
  pen.fillText(params.gap?$("tip").textContent:"灰色表示活动差不超过 0.02。横轴单位为秒。",24,h+148,sheet.width/2-48);
  colors.forEach((color,i)=>{
    pen.fillStyle=color;pen.fillText(["■ 群体 A","■ 群体 B"][i],offset+w-150+i*78,93);
  });
  const a=document.createElement("a");a.download="rivalry-"+seed+".png";
  a.href=sheet.toDataURL();a.click();
};
$("save").onclick=()=>{
  const rows=["time_s,uA,uB,aA,aB,dA,dB,last_side,inputA,inputB,noiseA,noiseB,seed,"+Object.keys(params).join(",")];
  const suffix=[seed,...Object.values(params)].join(",");
  result.trace.forEach((row,i)=>rows.push([i/1000,...row,suffix].join(",")));
  const a=document.createElement("a");a.download="rivalry-"+seed+".csv";
  a.href=URL.createObjectURL(new Blob([rows.join("\n")],{type:"text/csv"}));
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
};
preset("normal");

const atlas=[
  ["M8　双反馈","m8_mixed_feedback","两种慢反馈一起作用，能否在相同输入下产生交替？",["controls","landscape","contrast","withdrawal"],["四组轨迹","参数扫描","输入偏置","等时撤去"]],
  ["M1　模型复现","m1_model_reproduction","互抑强度如何改变竞争状态？",["主导活动与神经适应","five_trajectories","figure5b_reproduction"],["主导与适应","五种轨迹","周期曲线"]],
  ["M2　切换机制","m2_switching_mechanisms","主导方先减弱，还是受抑方先恢复？",["switch_mechanisms","state_map"],["释放与逃逸","状态图"]],
  ["M3　随机噪声","m3_noise_and_adaptation","加入噪声后每一段还能一样长吗？",["noise_examples","dominance_distributions"],["示例","时长分布"]],
  ["M4　模型对比","m4_model_comparison","周期匹配后，哪种模型对输入差异更敏感？",["models_equal_drive","matched_period_bias","matched_period_relative_bias","relative_period_sensitivity"],["等强输入","绝对偏置","相对偏置","周期敏感性"]],
  ["M5　Levelt 法则","m5_levelt_laws","共同增强两侧刺激会加快切换吗？",["levelt_iv_switch_rates"],["切换率"]],
  ["M6　相邻时长","m6_serial_correlation","上一段较长时，下一段会怎样变化？",["adjacent_pairs","lag_profile","lag1_heatmap","time_scales"],["相邻配对","滞后相关","热图","时间尺度"]],
  ["M6.1　分离干预","m6_1_adaptation_components","适应总量和差值分别起什么作用？",["paired_correlations","equal_probes","quartile_durations"],["配对相关","等值探针","分组时长"]],
  ["M6.2　交接预测","m6_2_switch_prediction","知道交接状态后，过去的时长还提供多少信息？",["test_errors","history_gain","duration_spread"],["测试误差","历史增益","时长分布"]],
  ["M6.3　反向干预","m6_3_adaptation_scaling","改变一次交接会怎样影响下一段？",["dose_response","example_traces","quartile_reversal"],["剂量响应","示例轨迹","分组反转"]],
  ["M6.4　连续干预","m6_4_closed_loop","每次交接都干预，负相关还能保持吗？",["closed_loop","sequences"],["五档相关","连续序列"]],
  ["M6.5　长时稳定性","m6_5_persistence","运行 20 分钟后，关联还在吗？",["windows","lags"],["四个时间窗","滞后相关"]],
  ["M6.6　参考值偏移","m6_6_center_sensitivity","参考差值偏高或偏低会改变结论吗？",["center_shift"],["中心敏感性"]],
  ["M7　含噪声撤去","m7_noisy_withdrawal","噪声能否缩小长撤去后的预测偏差？",["calibration","withdrawal","variability","fixed_gaps"],["噪声标定","剩余时长","变异系数","等时对照"]],
  ["人体实验对照","human_data_comparison","模型和人体实验图上的组均值有多接近？",["撤去时长与剩余主导","stimulus_withdrawal","unilateral_contrast","readout_comparison","restoration_speed"],["流程","刺激撤去","单侧对比度","计时方式","恢复速度"]],
];
function choose(container,items,render){
  const box=$(container);
  box.replaceChildren();
  items.forEach((name,i)=>{
    const button=document.createElement("button");
    button.textContent=name;
    button.onclick=()=>{
      for(const child of box.children) child.classList.toggle("on",child===button);
      render(i);
    };
    box.append(button);
  });
  box.firstChild.click();
}
choose("list",atlas.map(r=>r[0]),i=>{
  const [title,dir,question,files,labels]=atlas[i];
  $("caption").textContent=title;$("question").textContent=question;
  choose("views",labels,j=>{
    $("figure").alt=title+" · "+labels[j];
    $("full").href=$("figure").src="../results/"+dir+"/figures/"+files[j]+".png";
  });
});
for(const tab of document.querySelectorAll("nav button")){
  tab.onclick=()=>{
    pause();
    for(const b of document.querySelectorAll("nav button")){
      b.classList.toggle("on",b===tab);
      $(b.dataset.page).hidden=b!==tab;
    }
    if(tab.dataset.page==="lab") draw();
  };
}
