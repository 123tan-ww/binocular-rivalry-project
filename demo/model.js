"use strict";
// 与 Python 模型相同的单位和同步更新。每模型时间单位 10 ms，每步 1 ms。
const presets = {
  normal: {ia:1.06, ib:1.06, beta:.9, g:.5, gamma:0, sigma:0, gap:0},
  off: {g:0},
  bias: {ib:1.01},
  noise: {sigma:.08},
  gap: {gap:.9},
  mixed: {ia:.56, ib:.56, beta:.6, g:.1, gamma:.15}
};

function randomNormals(seed) {
  let x = seed >>> 0;
  function uniform() {
    x = (Math.imul(1664525, x) + 1013904223) >>> 0;
    return (x + .5) / 4294967296;
  }
  return () => Math.sqrt(-2*Math.log(uniform())) * Math.cos(2*Math.PI*uniform());
}

function step(s, ia, ib, p) {
  const [u,v,a,b,d,e] = s;
  const sigmoid = x => 1/(1+Math.exp((.2-x)/.1));
  const f = sigmoid(ia-p.beta*v*e-p.g*a);
  const q = sigmoid(ib-p.beta*u*d-p.g*b);
  return [u+.1*(f-u), v+.1*(q-v), a+.001*(u-a), b+.001*(v-b),
          d+(1-d-p.gamma*u*d)/1500, e+(1-e-p.gamma*v*e)/1500];
}

function simulate(p, seed=42) {
  const normal=randomNormals(seed), rho=Math.exp(-.01);
  const z=p.sigma*Math.sqrt(1-rho*rho);
  let x=p.sigma*normal(), y=p.sigma*normal(), s=[.6,.4,.5,.5,1,1], side=1;
  const trace=[], events=[], periods=[];
  let start=null, end=null, initial;
  for(let i=-15000;i<=18000;i++){
    const diff=s[0]-s[1];
    if(side*diff < -.02){
      side=-side;
      if(i>0){
        if(events.length>1) periods.push(i-events.at(-2));
        events.push(i);
        if(p.gap && side===1 && i>=4500 && start===null){
          start=i;
          end=i+Math.round(1000*p.gap);
        }
      }
    }
    if(i===0) initial=side;
    const active=start!==null && i<end;
    const ib=active?0:p.ib;
    if(i>=0) trace.push([...s, side, p.ia, ib, x, y]);
    s=step(s,p.ia+x,ib+y,p);
    x=rho*x+z*normal();
    y=rho*y+z*normal();
  }
  let a=0, b=0;
  for(const row of trace.slice(0,-1)){
    if(row[0]-row[1]>.02) a++;
    if(row[1]-row[0]>.02) b++;
  }
  const period=periods.length ? periods.reduce((u,v)=>u+v)/periods.length/1000 : null;
  const status=period?'交替主导':events.length?'交接不足':a===18000?'A 持续主导':b===18000?'B 持续主导':'未确认交替';
  return {trace, initial, events, start, end, period, status, share:a/18000};
}
if(typeof module!=="undefined") module.exports={step,simulate,presets};
