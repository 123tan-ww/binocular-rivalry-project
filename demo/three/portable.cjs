// 把课堂演示需要的本地依赖内嵌到单个 HTML。无需 npm 安装。
const {readFileSync,writeFileSync}=require("node:fs");
const {resolve}=require("node:path");
function read(path){return readFileSync(resolve(__dirname,path),"utf8")}
const html=read("index.html")
  .replace('<a href="../index.html">←  返回实验室</a>',"")
  .replace('<a href="../index.html">返回二维实验</a>',"")
  .replace('<link rel="stylesheet" href="screen.css">',()=>"<style>"+read("screen.css")+"</style>")
  .replace(/<script src="([^"]+)"><\/script>/g,(_,file)=>
    "<script>\n"+read(file).replace(/<\/script/gi,"<\\/script")+"\n</script>")
  .replace("</body>",()=>"<!-- Three.js\n"+read("vendor/LICENSE")+"\n-->\n</body>");
writeFileSync(process.argv[2]||"rivalry-3d.html",html,{flag:"wx"});
