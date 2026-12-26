"use strict";
if(!new URLSearchParams(location.search).has("render")){
  try{startPlayer()}catch(error){
    document.getElementById("failure").hidden=false;
    console.error(error);
  }
}

function startPlayer(){
  const $=id=>document.getElementById(id);
  const el=$("screen"),render=display(el), keys=["film","live","phase"];
  const view={phase:false,resources:false};
  const model={params:{...presets.normal},seed:42};
  const options=[
    ["ia","A 侧输入",1.8],["ib","B 侧输入",1.8],["beta","互抑 β",1.5],
    ["g","适应 g",.9],["gamma","资源消耗 γ",1.2],["sigma","噪声 σ",.25],["gap","撤去 B（秒）",2]
  ];
  const labels={normal:"等强刺激",off:"关闭适应",bias:"输入偏置",noise:"随机噪声",gap:"撤去 B",mixed:"M8 双反馈"};
  let mode="live", t=0, frame=null, previous=0, drag=null, timer;
  const limit=()=>mode==="film"?60:18;
  const time=x=>Math.floor(x/60)+":"+String(Math.floor(x%60)).padStart(2,"0");
  function home(){Object.assign(view,{angle:0,pitch:0,x:0,y:0,zoom:1})}
  function paint(){
    const f=frameAt(t,mode==="film"?null:model);
    render(f,view);
    $("time").textContent=time(t)+" / "+time(limit());
    $("seek").value=t;
    if(mode==="film"){
      [...$("chapters").children].forEach((b,i)=>b.classList.toggle("on",i===f.index));
    }
  }
  function resize(){
    const w=Math.min(1920,Math.max(960,Math.round(el.clientWidth*devicePixelRatio/16)*16));
    if(el.width!==w){el.width=w;el.height=w*9/16}
    paint();
  }
  function pause(){
    if(frame!==null)cancelAnimationFrame(frame);
    frame=null;$("play").textContent="▶ 播放";
  }
  function tick(now){
    t=clamp(t+Math.max(0,now-previous)*parseFloat($("speed").value)/1000,0,limit());
    previous=now;paint();
    if(t===limit()){pause();wake()}
    else frame=requestAnimationFrame(tick);
  }
  function play(){
    if(frame!==null)return;
    if(t===limit())t=0;
    previous=performance.now();frame=requestAnimationFrame(tick);
    $("play").textContent="Ⅱ 暂停";wake();
  }
  function toggle(){if(frame===null)play();else pause()}
  function change(next,auto=true){
    const sameTrace=next!=="film"&&mode!=="film";
    pause();mode=next;home();view.phase=next==="phase";
    view.resources=next!=="film"&&model.params.gamma>0;
    $("speed").value="1×";
    if(!sameTrace)t=0;
    $("seek").max=limit();
    $("tuning").hidden=mode==="film";$("chapters").hidden=mode!=="film";
    document.querySelector("main").classList.toggle("manual",mode!=="film");
    for(const key of keys){
      $(key).classList.toggle("on",mode===key);
      $(key).setAttribute("aria-pressed",mode===key);
    }
    update();resize();if(auto)play();
  }
  function update(){
    const p=model.params;
    for(const [id] of options){
      $(id).value=p[id];$(id).previousElementSibling.querySelector("output").value=p[id].toFixed(2);
    }
    for(const button of $("cases").children){
      const config={...presets.normal,...presets[button.dataset.name]};
      const match=options.every(([k])=>config[k]===p[k]);
      button.classList.toggle("on",match);button.setAttribute("aria-pressed",match);
    }
    $("slow").textContent=view.resources?"显示神经适应":"显示突触资源";
    $("seed").disabled=p.sigma===0;
    $("seed").title=p.sigma?"重算一条独立的噪声轨迹":"先调高噪声强度";
    const run=runFor(p,model.seed);
    $("info").textContent="种子 "+model.seed+" · "+(p.gap?
      (run.start===null?"未触发撤去":("第 "+(run.start/1000).toFixed(3)+" 秒撤去 B，图中阴影为撤去时段")):
      (view.phase?"轨迹显示完整窗口，当前状态用亮点标出。":"上下拖动可俯仰，左右拖动可环视。"));
    paint();
  }
  for(const [key,label] of Object.entries(labels)){
    const b=document.createElement("button");b.dataset.name=key;b.textContent=label;
    b.onclick=()=>{
      model.params={...presets.normal,...presets[key]};model.seed=42;
      view.resources=!!model.params.gamma;t=0;home();update();play();
    };
    $("cases").append(b);
  }
  for(const [id,name,max] of options){
    const label=document.createElement("label");
    label.innerHTML='<span>'+name+'<output></output></span><input id="'+id+'" aria-label="'+name+'" type="range" min="0" max="'+max+'" step=".01">';
    $("sliders").append(label);
    $(id).oninput=()=>{model.params[id]=+$(id).value;update()};
  }
  chapters.forEach(([start,,label],i)=>{
    const b=document.createElement("button");
    b.innerHTML="<b>0"+(i+1)+"</b>"+label;
    b.onclick=()=>{t=start;home();paint();play()};
    $("chapters").append(b);
  });
  for(const key of keys)$(key).onclick=()=>change(key);
  $("seed").onclick=()=>{model.seed++;update()};
  $("slow").onclick=()=>{view.resources=!view.resources;update()};
  $("play").onclick=toggle;
  $("seek").oninput=()=>{pause();t=+$("seek").value;paint()};
  $("home").onclick=()=>{home();paint()};
  $("restart").onclick=()=>{t=0;home();paint();play()};
  $("fullscreen").onclick=async()=>{
    if(document.fullscreenElement)await document.exitFullscreen();
    else await $("player").requestFullscreen();
  };
  function wake(){
    clearTimeout(timer);
    $("player").classList.remove("hide");
    if(frame!==null&&document.fullscreenElement)timer=setTimeout(()=>$("player").classList.add("hide"),2000);
  }
  $("player").onpointermove=wake;
  document.addEventListener("fullscreenchange",()=>{
    $("fullscreen").textContent=document.fullscreenElement?"退出全屏":"全屏";
    wake();resize();
  });
  document.addEventListener("visibilitychange",()=>{if(document.hidden)pause()});
  window.addEventListener("keydown",e=>{
    if(["INPUT","SELECT"].includes(e.target.tagName)||e.ctrlKey||e.altKey||e.metaKey)return;
    if(e.code==="Space"){e.preventDefault();toggle();wake()}
    if(e.code==="KeyF")$("fullscreen").click();
  });
  el.onpointerdown=e=>{el.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]};
  el.onlostpointercapture=()=>{drag=null};
  el.onpointermove=e=>{
    if(!drag)return;
    const dx=(e.clientX-drag[0])/el.clientWidth,dy=(e.clientY-drag[1])/el.clientWidth;
    drag=[e.clientX,e.clientY];
    if(e.shiftKey||e.buttons===2){
      view.x=clamp(view.x+dx*16/view.zoom,-6,6);view.y=clamp(view.y-dy*16/view.zoom,-3,3);
    }else{
      view.angle+=dx*4;view.pitch=clamp(view.pitch+dy*4,-1.4,1.4);
    }
    paint();
  };
  el.oncontextmenu=e=>e.preventDefault();
  el.onwheel=e=>{e.preventDefault();view.zoom=clamp(view.zoom*Math.exp(-e.deltaY*.001),.55,2.1);paint()};
  const talk=location.hash==="#talk";
  change(talk||location.hash==="#film"?"film":"live",false);
  if(talk)$("speed").value="1.5×";
  new ResizeObserver(resize).observe(el);
}
