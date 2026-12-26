// 可选的离线逐帧导出。Node.js、Playwright、Chromium 和 FFmpeg 只在重新导出时需要。
const {chromium}=require('playwright');
const {spawn}=require('node:child_process');
const {once}=require('node:events');
const {resolve}=require('node:path');
const {pathToFileURL}=require('node:url');
const fs=require('node:fs');

async function render(){
  const output=resolve(process.argv[2]||'binocular-rivalry.mp4');
  if(fs.existsSync(output))throw Error("请选择尚不存在的输出文件");
  const channel=process.argv[3];
  const browser=await chromium.launch({channel,headless:true});
  let encoder;
  try{
    const page=await browser.newPage({viewport:{width:1920,height:1080}});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('console',e=>{if(e.type()==='error')errors.push(e.text())});
    await page.goto(pathToFileURL(resolve(__dirname,'index.html')).href+'?render');
    await page.evaluate(async()=>{
      await document.fonts.ready;
      const el=document.getElementById("screen");
      el.width=1920;el.height=1080;
      const draw=display(el);
      window.capture=t=>{
        draw(frameAt(t),{angle:0,pitch:0,x:0,y:0,zoom:1,phase:false,resources:false});
        return el.toDataURL("image/jpeg",.97).split(",")[1];
      };
    });
    const fps=30;
    encoder=spawn('ffmpeg',['-loglevel','error','-n','-f','image2pipe','-framerate',String(fps),
      '-vcodec','mjpeg','-i','pipe:0','-vf','scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p',
      '-c:v','libx264','-crf','16','-preset','fast','-colorspace','bt709','-color_primaries','bt709',
      '-color_trc','bt709','-movflags','+faststart',output],{stdio:['pipe','ignore','inherit'],windowsHide:true});
    const done=once(encoder,'close');
    encoder.stdin.on('error',e=>errors.push(e.message));
    for(let i=0;i<60*fps;i++){
      const jpeg=await page.evaluate(t=>window.capture(t),i/fps);
      if(errors.length||encoder.exitCode!==null)throw Error(errors.join('\n')||"视频编码失败");
      if(!encoder.stdin.write(Buffer.from(jpeg,'base64')))await once(encoder.stdin,'drain');
      if(i%(5*fps)===0)console.log(i/fps,"/ 60 s");
    }
    encoder.stdin.end();
    const [code]=await done;
    if(code)throw Error("FFmpeg exited with "+code);
    console.log("60 / 60 s",output);
  }finally{
    if(encoder&&!encoder.stdin.writableEnded)encoder.stdin.destroy();
    await browser.close();
  }
}
render().catch(e=>{console.error(e);process.exitCode=1});
