"use strict";
// 三维群体仅示意群体速率，不推算单细胞的脉冲。
function neuralStage(){
  const T=THREE, V=(x,y,z)=>new T.Vector3(x,y,z);
  const gl=new T.WebGLRenderer({alpha:true, antialias:true, powerPreference:"high-performance"});
  const scene=new T.Scene(), camera=new T.PerspectiveCamera(32,16/9,.1,80);
  const root=new T.Group(), network=new T.Group(), phase=new T.Group();
  root.add(network,phase); scene.add(root);
  const cyan=V(.07,.56,1), amber=V(1,.32,.064);
  let seed=164;
  function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}
  const spread=n=>(rand()-.5)*n;
  const randomVec=n=>V(spread(n),spread(n),spread(n));
  function attr(array,size){return new T.Float32BufferAttribute(array,size)}
  const uniforms=rgb=>({rgb:{value:rgb},time:{value:0},activity:{value:1},scale:{value:1}});
  const sharedVertex=`
    varying vec3 N; varying vec3 P; varying vec3 L;
    attribute float phase;
    varying float offset;
    void main(){
      vec4 p=modelViewMatrix*vec4(position,1.);
      N=normalMatrix*normal; P=position; L=normalize(-p.xyz);
      offset=phase; gl_Position=projectionMatrix*p;
    }`;
  function organic(group,rgb){
    const u=uniforms(rgb), pos=[], normals=[], phases=[], indices=[], dots=[], sizes=[], delays=[];
    function vertex(p,n,delay){
      pos.push(p.x,p.y,p.z); normals.push(n.x,n.y,n.z); phases.push(delay);
    }
    function spark(p,size){
      dots.push(...p.toArray());sizes.push(size);delays.push(rand()*6.28);
    }
    // 细胞体由有机变形的经纬网格构成，树突由沿中心线递减的截面构成。
    function soma(center,radius,id){
      const base=phases.length,segments=id?14:40,rings=id?10:28;
      for(let j=0;j<=rings;j++) for(let i=0;i<=segments;i++){
        const a=i/segments*2*Math.PI,b=j/rings*Math.PI;
        const n=V(Math.cos(a)*Math.sin(b),Math.cos(b),Math.sin(a)*Math.sin(b));
        const r=radius*(1+.15*Math.sin(a*5+b*3)*Math.sin(b)+.085*Math.sin(8*b+3*a)*Math.sin(b));
        vertex(center.clone().addScaledVector(n,r),n,id*1.37);
        if(j&&i){
          const k=base+j*(segments+1)+i;
          indices.push(k-segments-2,k-1,k,k-segments-2,k,k-segments-1);
        }
      }
      spark(center.clone().add(V(0,0,radius*.94)),radius*380);
      for(let j=0;j<20;j++) spark(center.clone().addScaledVector(randomVec(1).normalize(),radius*1.1),rand()*7+2);
    }
    function dendrite(start,dir,len,w,level,delay){
      let p=start.clone(), tangent=dir.clone(), count=level===2?10:6;
      const axis=V(0,1,0), base=phases.length, sides=level===2?6:4;
      for(let i=0;i<=count;i++){
        const f=i/count;
        if(i){
          tangent.add(randomVec(.42)).addScaledVector(dir,.16).normalize();
          p.addScaledVector(tangent,len/count);
        }
        let normal=tangent.clone().cross(axis).normalize();
        const binormal=tangent.clone().cross(normal).normalize();
        const r=w*(.13+.87*Math.pow(1-f,1.65));
        for(let j=0;j<sides;j++){
          const a=j*2*Math.PI/sides;
          let n=normal.clone().multiplyScalar(Math.cos(a)).addScaledVector(binormal,Math.sin(a));
          vertex(p.clone().addScaledVector(n,r),n,delay+f*2);
          if(i){
            const k=base+i*sides+j,k2=base+i*sides+(j+1)%sides;
            indices.push(k-sides,k2-sides,k,k,k2-sides,k2);
          }
        }
        if(rand()<.18) spark(p,rand()*8+3);
      }
      if(!level){spark(p,rand()*12+4);return}
      for(let j=0;j<(level===2?3:2);j++){
        const next=tangent.clone().add(randomVec(1.6)).normalize();
        dendrite(p,next,len*(.5+rand()*.46),w*.38,level-1,delay+2);
      }
    }
    function cell(p,r,id){
      soma(p,r,id);
      const n=id?7:15;
      for(let j=0;j<n;j++){
        const a=(j+rand()*.65)/n*2*Math.PI;
        const v=V(Math.cos(a),Math.sin(a),spread(1.5)).normalize();
        dendrite(p.clone().addScaledVector(v,.52*r),v,(2+rand()*1.6)*r,.32*r,id?1:2,id*1.37);
      }
    }
    cell(V(0,0,.32),.33,0);
    for(let k=1;k<=24;k++){
      const angle=k*2.4, r=.63+Math.sqrt(k/24)*1.34;
      cell(V(Math.cos(angle)*r,Math.sin(angle)*r*.85,spread(2.65)-.35),.075+rand()*.10,k);
    }
    const geo=new T.BufferGeometry();
    geo.setAttribute("position",attr(pos,3));geo.setAttribute("normal",attr(normals,3));
    geo.setAttribute("phase",attr(phases,1));geo.setIndex(indices);
    const body=new T.Mesh(geo,new T.ShaderMaterial({
      uniforms:u, vertexShader:sharedVertex, side:T.DoubleSide,fragmentShader:`
      varying vec3 N; varying vec3 P; varying vec3 L; varying float offset;
      uniform vec3 rgb; uniform float time; uniform float activity;
      void main(){
        vec3 n=normalize(N);
        float rim=pow(1.-abs(dot(n,L)),2.);
        float light=abs(dot(n,normalize(vec3(.45,.8,.35))));
        float grain=.5+.5*sin(38.*P.x+4.*sin(20.*P.y)+21.*P.z);
        float pulse=pow(.5+.5*cos(2.8*time-offset-2.*length(P)),9.)*activity;
        vec3 col=rgb*(.26+.56*light+rim*.92+grain*.15+pulse*.65)+vec3(pow(light,12.)*.28+rim*.23);
        gl_FragColor=vec4(col*(.44+.76*activity),1.);
      }`}));
    group.add(body);
    const dust=new T.BufferGeometry();
    dust.setAttribute("position",attr(dots,3));dust.setAttribute("size",attr(sizes,1));dust.setAttribute("delay",attr(delays,1));
    group.add(new T.Points(dust,new T.ShaderMaterial({
      uniforms:u,transparent:true,depthWrite:false,blending:T.AdditiveBlending,
      vertexShader:`attribute float size,delay; uniform float scale,time,activity; varying float power;
      void main(){
        vec4 p=modelViewMatrix*vec4(position,1.);
        float flash=pow(.5+.5*cos(time*3.5+delay),4.);
        power=(.16+activity*.95)*(.48+.68*flash);
        gl_PointSize=size*scale*17./(-p.z)*(.7+.5*flash);
        gl_Position=projectionMatrix*p;
      }`,
      fragmentShader:`uniform vec3 rgb; varying float power;
      void main(){
        float r=length(gl_PointCoord-.5)*2.;
        float glow=pow(max(0.,1.-r),3.);
        gl_FragColor=vec4(rgb+vec3(.66*exp(-r*r*65.)),glow*power);
      }`
    })));
    return u;
  }
  function population(s,rgb){
    const group=new T.Group();group.position.x=s*3.65;network.add(group);
    const tissue=new T.Group();group.add(tissue);
    const u=organic(tissue,rgb);
    const marks=[], ticks=[];
    for(let i=0;i<160;i++){
      const a=(.5-i/80)*Math.PI;
      for(const r of [2.2,2.2+(i%10?.055:.135)]) marks.push(Math.cos(a)*r,Math.sin(a)*r,0);
    }
    const tint=s<0?0x51c9ff:0xff9758;
    function dial(alpha){
      const g=new T.BufferGeometry();g.setAttribute('position',attr(marks,3));
      const m=new T.LineSegments(g,new T.LineBasicMaterial({color:tint,transparent:true,opacity:alpha,depthWrite:false}));
      group.add(m);return g;
    }
    dial(.23);
    const ring=dial(.98);
    for(let i=0;i<=128;i++){
      const a=i/64*Math.PI;
      ticks.push(V(2.09*Math.cos(a),2.09*Math.sin(a),0));
    }
    group.add(new T.Line(new T.BufferGeometry().setFromPoints(ticks),new T.LineBasicMaterial({color:tint,transparent:true,opacity:.2})));
    return (time,activity,adaptation,res)=>{
      u.time.value=time;u.activity.value=activity;u.scale.value=res;
      tissue.rotation.y=s*.17*Math.sin(time*.29);tissue.rotation.z=.06*Math.cos(time*.19);
      ring.setDrawRange(0,Math.round(adaptation*160)*2);
    };
  }
  const A=population(-1,cyan), B=population(1,amber);
  // 两个方向各用一束轴突，T 形末端表示抑制。传递强度取 β·u·d。
  function bridge(sign,rgb){
    const pos=[], ts=[], alpha=[], u=uniforms(rgb);
    function path(t,i){
      const w=Math.sin(t*Math.PI),phi=i*2.4+t*6;
      const r=.028+w*.15;
      return V(sign*(t*4.93-2.84),sign*(.31+.55*w)+r*Math.sin(phi),.7+.18*Math.cos(i*2)*w+r*Math.cos(phi));
    }
    function segment(a,b,t0,t1,str){
      pos.push(...a.toArray(),...b.toArray());ts.push(t0,t1);alpha.push(str,str);
    }
    for(let i=0;i<18;i++){
      for(let j=0;j<96;j++)segment(path(j/96,i),path((j+1)/96,i),j/96,(j+1)/96,.15);
    }
    for(let i=-3;i<=3;i++){
      let p=V(sign*2.09+i*.008,sign*.31,.7);
      segment(p.clone().add(V(0,-.135,0)),p.clone().add(V(0,.135,0)),1,1,.8);
    }
    const geo=new T.BufferGeometry();
    geo.setAttribute("position",attr(pos,3));geo.setAttribute("t",attr(ts,1));geo.setAttribute("strength",attr(alpha,1));
    network.add(new T.LineSegments(geo,new T.ShaderMaterial({uniforms:u,transparent:true,depthWrite:false,blending:T.AdditiveBlending,
      vertexShader:`attribute float t,strength; varying float f,a;
        void main(){f=t;a=strength;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader:`uniform float time,activity; uniform vec3 rgb; varying float f,a;
        void main(){float p=pow(.5+.5*cos(f*19.-time*6.),16.);
          gl_FragColor=vec4(rgb+vec3(.45*p*activity),a*(.36+activity*(1.3+5.*p)));}`
    })));
    return (t,x)=>{u.time.value=t;u.activity.value=x};
  }
  const ab=bridge(1,cyan),ba=bridge(-1,amber);
  const fog=[];
  for(let i=0;i<1750;i++)fog.push(spread(24),spread(12),spread(11)-4);
  const fogGeo=new T.BufferGeometry();fogGeo.setAttribute("position",attr(fog,3));
  const stars=new T.Points(fogGeo,new T.PointsMaterial({color:0x82add9,transparent:true,opacity:.3,size:.017,depthWrite:false}));
  scene.add(stars);

  const curve=new T.BufferGeometry(), track=new T.Line(curve,new T.LineBasicMaterial({vertexColors:true,transparent:true,opacity:.85}));
  const marker=new T.Mesh(new T.SphereGeometry(.11,20,16),new T.MeshBasicMaterial({color:0xfff2be}));
  phase.scale.set(.89,.72,.85);
  const samples=new T.Points(curve,new T.PointsMaterial({
    vertexColors:true,size:.026,transparent:true,opacity:.55,depthWrite:false
  }));
  const coords=r=>V((r[0]-.5)*5.4,(r[2]-r[3])*2.3,(r[1]-.5)*4);
  const axes=new T.Group(); phase.add(axes,track,marker,samples);
  let last;
  const corners=[V(-2.7,-2.3,-2),V(2.7,-2.3,-2),V(-2.7,2.3,-2),V(-2.7,-2.3,2)];
  for(let j=1;j<4;j++){
    axes.add(new T.Line(new T.BufferGeometry().setFromPoints([corners[0],corners[j]]),
      new T.LineBasicMaterial({color:[0,0x68caff,0x91a6cc,0xffa26c][j]})));
  }
  const grid=new T.GridHelper(5.4,8,0x223853,0x223853);grid.position.y=-2.3;grid.scale.z=4/5.4;
  phase.add(grid);
  function draw(f,view,width){
    if(gl.domElement.width!==width)gl.setSize(width,width*9/16,false);
    const {t,row,params:p}=f;
    A(t,row[0],row[2],width/1920);B(t,row[1],row[3],width/1920);
    ab(t,p.beta*row[0]*row[4]);ba(t,p.beta*row[1]*row[5]);
    stars.rotation.z=t*.002;
    network.visible=!view.phase;phase.visible=!!view.phase;
    if(view.phase){
      if(f.run!==last){
        last=f.run;
        const data=[],colors=[];
        for(let i=0;i<last.trace.length;i+=3){
          const r=last.trace[i];
          data.push(...coords(r).toArray());
          colors.push(...(r[6]===1?cyan:amber).toArray());
        }
        track.geometry.dispose();
        track.geometry=new T.BufferGeometry();
        samples.geometry=track.geometry;
        track.geometry.setAttribute("position",attr(data,3));
        track.geometry.setAttribute("color",attr(colors,3));
      }
      marker.position.copy(coords(row));
      phase.rotation.set(.29,-.5,0);
    }
    root.rotation.set(view.pitch+f.pitch,view.angle+f.angle,0,'YXZ');
    root.position.set(view.x,view.y,0);
    camera.position.z=17.438/(f.zoom*view.zoom);
    gl.render(scene,camera);
    return gl.domElement;
  }
  function anchor(x,y,z,phaseView=false){
    const q=phaseView?phase.localToWorld(V(x,y,z)):network.localToWorld(V(x,y,z));
    q.project(camera);
    return [960+q.x*960,465-q.y*540];
  }
  return {draw,anchor};
}
