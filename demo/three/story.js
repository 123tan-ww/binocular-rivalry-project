"use strict";
// 影片时间是解说节奏。仿真时刻按各段给定的起止值插值，单位为毫秒。
const chapters = [
  [0,8,"冲突的刺激",0,0,"左眼看到竖条纹，右眼看到横条纹。两幅图一直不变，知觉却可能交替。"],
  [8,15,"两组神经元",0,130,"用两组神经元代表两种竞争的知觉。亮度表示群体活动的强弱。"],
  [15,25,"相互抑制",130,560,"A 的活动更强，发往 B 的抑制也更强。此时 A 占据主导。"],
  [25,35,"适应逐渐积累",560,1080,"A 持续活跃，适应量逐渐升高。B 在受抑制期间逐渐恢复。"],
  [35,43,"主导权交换",1080,1500,"B 的活动超过 A，又反过来抑制 A。两侧的输入始终没有改变。"],
  [43,51,"关闭适应反馈",0,6000,"换到对照组。把适应强度 g 调为零，A 持续领先，交替停止。"],
  [51,60,"恢复适应反馈",0,5560,"回到原参数，两侧再次交替主导。恒定的输入也能产生变化的知觉。"]
];
const runs = new Map();
function runFor(params,seed=42) {
  const key=JSON.stringify([params,seed]);
  if(!runs.has(key)){
    if(runs.size>=5) runs.delete(runs.keys().next().value);
    runs.set(key,simulate(params,seed));
  }
  return runs.get(key);
}
const clamp=(v,min=0,max=1)=>Math.min(max,Math.max(min,v));
function ease(x){x=clamp(x);return x*x*(3-2*x)}
function frameAt(t,custom) {
  t=clamp(t,0,custom?18:60);
  const index=chapters.findLastIndex(c=>t>=c[0]);
  const [start,stop,title,from,to,caption]=chapters[index];
  const f=(t-start)/(stop-start);
  const params=custom?custom.params:{...presets.normal,...(index===5?presets.off:{})};
  const ms=custom?Math.round(t*1000):Math.round(from+(to-from)*f);
  const run=runFor(params,custom?.seed);
  const row=run.trace[ms];
  return {t,index,ms,params,run,row,title,caption,manual:!!custom,
          opening:custom?0:1-ease((t-6.8)/1.2),
          angle:custom?0:.12*Math.sin(t*.21),pitch:custom?0:.085*Math.cos(t*.25),
          zoom:custom?1:.76+.24*ease((t-7.5)/5)+.10*ease((t-13)/9)-.10*ease((t-30)/8),
          reveal:custom?1:ease((t-7.65)/1.15)};
}
if(typeof module!=="undefined") module.exports={chapters,frameAt};
