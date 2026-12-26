"use strict";
function display(canvas){
  const ctx=canvas.getContext("2d",{alpha:false});
  const stage=neuralStage();
  const blue="#66cdff",orange="#ffa469",white="#f0f7ff",grey="#9db1c8";
  const gradient=(x,y,r,c)=>{const g=ctx.createRadialGradient(x,y,0,x,y,r);
    g.addColorStop(0,c);g.addColorStop(1,c.slice(0,7)+"00");ctx.fillStyle=g;ctx.fillRect(x-r,y-r,2*r,2*r)};
  function text(str,x,y,size=24,color=white,align="left",weight=500){
    ctx.fillStyle=color;ctx.textAlign=align;ctx.textBaseline="middle";
    ctx.font=weight+" "+size+'px "Segoe UI","Microsoft YaHei",sans-serif';
    ctx.fillText(str,x,y);
  }
  function line(x,y,X,Y,c,w=1){
    ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(X,Y);ctx.lineWidth=w;ctx.strokeStyle=c;ctx.stroke();
  }
  function circle(x,y,r,c,width=1,start=0,end=2*Math.PI){
    ctx.beginPath();ctx.arc(x,y,r,start,end);ctx.strokeStyle=c;ctx.lineWidth=width;ctx.stroke();
  }
  function grating(x,y,r,side,amp,frame){
    const color=side===1?blue:orange;
    ctx.save();ctx.translate(x,y);
    gradient(0,0,r*1.55,color+"24");
    circle(0,0,r*1.12,color+"75",1.5);
    circle(0,0,r+1,color,2);
    ctx.beginPath();ctx.arc(0,0,r,0,Math.PI*2);ctx.clip();
    ctx.fillStyle=side===1?"#07294e":"#43251f";ctx.fillRect(-r,-r,2*r,2*r);
    if(side===2)ctx.rotate(Math.PI/2);
    ctx.fillStyle=color;ctx.globalAlpha*=clamp(amp);
    for(let j=-4;j<=4;j++)ctx.fillRect((j-.25)*r/4,-r,r/8,2*r);
    ctx.restore();
    if(frame){
      for(let j=0;j<64;j++){
        const t=j*Math.PI/32;
        const a=Math.cos(t),b=Math.sin(t),v=j%8?1.22:1.28;
        line(x+r*1.18*a,y+r*1.18*b,x+r*v*a,y+r*v*b,color+"86",2);
      }
    }
  }
  function background(f){
    ctx.fillStyle="#060f1f";ctx.fillRect(0,0,1920,1080);
    gradient(960,450,900,"#122a4985");
    for(let i=0;i<2;i++){
      const c=i?"#ff6238":"#167fff";
      gradient(535+850*i,440,550,c+(f.opening>.98?"1f":"17"));
    }
    for(let i=0;i<14;i++) for(let j=0;j<7;j++){
      const x=90+i*134,y=120+j*116;
      line(x-3,y,x+3,y,"#b7d5ff1c");line(x,y-3,x,y+3,"#b7d5ff1c");
    }
  }
  function intro(f){
    const t=f.t;
    ctx.save();ctx.globalAlpha=f.opening;
    text("双眼竞争",960,179,76,white,"center",700);
    text("B I N O C U L A R     R I V A L R Y",960,260,25,grey,"center",600);
    for(let j=0;j<2;j++){
      const x=j?1510:410, color=j?orange:blue;
      const d=ease((t-.1-j*.34)/1.15);
      grating(x,510,146+10*d,j+1,d,true);
      text(j?"右眼  ·  横条纹":"左眼  ·  竖条纹",x,770,35,color,"center",600);
      for(let k=0;k<15;k++){
        const a=(k/15+t*.21)%1,b=(j?-1:1);
        const xx=x+b*(216+212*a);
        for(let v=-1;v<=1;v++)gradient(xx,510+v*28*Math.sin(Math.PI*a),7,color+"bf");
      }
    }
    ctx.globalAlpha*=ease((t-2.3)/1.1);
    grating(960,510,95,1,1,true);
    text("此刻的主导知觉示意",960,683,29,white,"center",600);
    text("相同的输入，为什么会产生交替的知觉？",960,880,38,white,"center",600);
    ctx.restore();
  }
  function chart(f,left,first,label,entry){
    const {run,row,ms}=f;
    const lo=entry?0:clamp(Math.floor(ms/1000)-3,0,12)*1000;
    const range=6000,top=818,bottom=921,width=804;
    const X=i=>left+(i-lo)/range*width;
    text(label,left,781,25,white,"left",600);
    for(let j=0;j<2;j++)text((j?"B  ":"A  ")+row[first+j].toFixed(3),left+width-146*(1-j),781,24,j?orange:blue,"right",600);
    if(run.start!==null){
      const a=clamp(X(run.start),left,left+width),b=clamp(X(run.end),left,left+width);
      ctx.fillStyle="#ffa4691f";ctx.fillRect(a,top,b-a,bottom-top);
    }
    for(let i=0;i<=6;i++){
      const x=X(lo+i*1000);line(x,top,x,bottom,"#2b3e54");
      text((lo/1000+i)+(i===6?" s":""),x,941,19,grey,"center");
    }
    for(let j=0;j<3;j++){
      const y=top+(bottom-top)*.5*j;
      line(left,y,left+width,y,"#293c52");
      text(String(1-j/2),left-13,y,18,grey,"right");
    }
    for(let v=0;v<2;v++){
      const color=v?orange:blue;
      ctx.strokeStyle=color;ctx.lineWidth=3.5;ctx.lineJoin="round";
      const Y=i=>bottom-run.trace[i][first+v]*(bottom-top);
      ctx.beginPath();
      for(let i=lo;i<=lo+range;i+=4)ctx.lineTo(X(i),Y(i));
      ctx.stroke();
    }
    ctx.fillStyle="#07122291";ctx.fillRect(X(ms),top-2,left+width-X(ms),bottom-top+4);
    line(X(ms),top-5,X(ms),bottom+5,"#e8f2ff",2);
    for(let v=0;v<2;v++){
      ctx.beginPath();ctx.arc(X(ms),bottom-row[first+v]*(bottom-top),6,0,Math.PI*2);
      ctx.fillStyle=v?orange:blue;ctx.fill();ctx.strokeStyle="white";ctx.lineWidth=1.6;ctx.stroke();
    }
  }
  function panel(f,view){
    const {row:r,params:p}=f;
    const side=r[6]===1?1:2, uncertain=Math.abs(r[0]-r[1])<=.02;
    const winner=uncertain?"两侧接近":(side===1?"A 主导":"B 主导");
    const color=uncertain?grey:side===1?blue:orange;
    ctx.save();ctx.globalAlpha=f.reveal;
    for(let i=0;i<2;i++){
      const x=i?1370:550,c=i?orange:blue;
      grating(x-83,141,34,i+1,r[i+7],false);
      text((i?"右眼  B":"左眼  A"),x-20,122,24,c,"left",600);
      text("输入  "+r[i+7].toFixed(2),x-20,158,22,grey);
      if(!view.phase){
        const [x0,y0]=stage.anchor(i?3.65:-3.65,0,.2);
        gradient(x0,y0,100+100*r[i],(i?"#ff7229":"#329dff")+(r[i]>.55?"25":"0a"));
      }
    }
    if(!uncertain)grating(875,141,40,side,1,false);
    else circle(875,141,40,grey,2);
    text("知觉示意",946,121,22,grey);
    text(winner,946,160,30,color,"left",700);
    if(!view.phase){
      for(let j=0;j<2;j++){
        const s=j?-1:1;
        const [x,y]=stage.anchor(0,s*.91,.7);
        if(x>20&&x<1900&&y>234&&y<691)
          text(j?"B 抑制 A":"A 抑制 B",x,y-s*47,23,j?orange:blue,"center",600);
      }
    }else{
      for(const [a,b,c,title,color] of [[2.7,-2.3,-2,"A 活动",blue],[-2.7,2.3,-2,"适应差 A − B",grey],[-2.7,-2.3,2,"B 活动",orange]]){
        const [x,y]=stage.anchor(a,b,c,true);
        if(x>70&&x<1850&&y>120&&y<800)
          text(title,x,clamp(y-21,218,628),26,color,"center",600);
      }
    }
    const shade=ctx.createLinearGradient(0,627,0,757);
    shade.addColorStop(0,"#06112200");shade.addColorStop(.66,"#061122de");shade.addColorStop(1,"#061122");
    ctx.fillStyle=shade;ctx.fillRect(0,627,1920,130);
    ctx.fillStyle="#061122";ctx.fillRect(0,757,1920,323);
    text(view.phase?"三维投影  ·  亮点为当前状态":"外环刻度表示适应量    /    亮度表示群体活动",79,711,22,grey);
    text("g  "+p.g.toFixed(2)+"      γ  "+p.gamma.toFixed(2)+"      β  "+p.beta.toFixed(2)+"      σ  "+p.sigma.toFixed(2),1841,711,23,grey,"right",600);
    line(78,744,1842,744,"#38516a");
    chart(f,122,0,"神经活动  u",!f.manual);
    chart(f,1032,view.resources?4:2,view.resources?"突触资源  d":"神经适应  a",!f.manual);
    ctx.restore();
  }
  function render(f,view){
    const w=canvas.width;
    ctx.setTransform(w/1920,0,0,w/1920,0,0);
    background(f);
    if(f.opening>0)intro(f);
    if(f.reveal>0){
      const space=stage.draw(f,view,w);
      ctx.globalAlpha=f.reveal;
      ctx.drawImage(space,0,-75,1920,1080);
      const top=ctx.createLinearGradient(0,145,0,230);
      top.addColorStop(0,"#071325");top.addColorStop(1,"#07132500");
      ctx.fillStyle=top;ctx.fillRect(0,0,1920,230);
      ctx.globalAlpha=1;
      panel(f,view);
    }
    const label=f.manual?(view.phase?"三维相空间":"自由探索"):f.title;
    text(f.manual?"LIVE":("0"+(1+f.index)+" / 07"),78,57,24,blue,"left",700);
    line(187,42,187,73,"#435878",2);
    text(label,213,57,32,white,"left",600);
    text(f.opening>.5?"神经科学导论     /     计算模拟":"模型时间    "+(f.ms/1000).toFixed(3)+" s",1842,57,25,white,"right",500);
    ctx.fillStyle="#0d2037";ctx.fillRect(0,969,1920,111);
    const note=view.phase?"横向与纵深为两组活动，竖向为适应差。旋转观察状态轨迹，亮点标出当前时刻。":
        f.run.status+"    ·    "+(f.run.period?"平均完整周期 "+f.run.period.toFixed(2)+" 秒":"未测得完整周期")+"    ·    18 秒窗口内共切换 "+f.run.events.length+" 次";
    text(f.manual?note:f.caption,960,1021,33,white,"center",600);
    line(0,1077,1920*f.t/(f.manual?18:60),1077,blue,6);
  }
  return render;
}
