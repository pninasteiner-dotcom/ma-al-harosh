// Renders animation.html frame by frame and pipes PNGs into ffmpeg with the soundtrack.
// usage: node render.js <soundtrack.wav> <out.mp4> [fps]
const {chromium}=require('playwright');const {spawn}=require('child_process');const path=require('path');
(async()=>{
  const [wav,out,fpsArg,fmtArg]=process.argv.slice(2);const fmt=fmtArg||'169';const SZ={'169':[1920,1080],'916':[1080,1920],'45':[1080,1350]}[fmt];const fps=+(fpsArg||30);
  const b=await chromium.launch();const pg=await b.newPage({viewport:{width:SZ[0],height:SZ[1]}});
  await pg.goto('file://'+path.resolve(__dirname,'animation.html')+'?capture&fmt='+fmt);await pg.evaluate(()=>window.fontsReady);
  const end=await pg.evaluate(()=>T_END);const n=Math.ceil(end*fps);
  const ff=spawn('ffmpeg',['-loglevel','error','-y','-f','image2pipe','-framerate',String(fps),'-i','-','-i',wav,
    '-c:v','libx264','-preset','slow','-crf','18','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-shortest','-movflags','+faststart',out],{stdio:['pipe','inherit','inherit']});
  const cvs=await pg.$('canvas');
  for(let i=0;i<n;i++){await pg.evaluate(t=>render(t),i/fps);const buf=await cvs.screenshot({type:'png'});
    if(!ff.stdin.write(buf))await new Promise(r=>ff.stdin.once('drain',r));if(i%300==0)console.log('frame',i,'/',n);}
  ff.stdin.end();await new Promise(r=>ff.on('close',r));await b.close();console.log('done',out);
})();
